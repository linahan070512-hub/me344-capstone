"""
ME344 Capstone - Churn DNN Scaling Benchmark
=========================================================
三轮全部在 GPU runtime 上跑，中途不要切 runtime。
Runtime > Change runtime type > T4 GPU，然后上传 Churn_Dataset.csv。

跑法：改配置区的 RUN_LABEL 默认值，跑三次。
  第 1 次   "cpu_1core"     约 20 秒
  第 2 次   "cpu_workers"   约 50 秒
  第 3 次   "gpu"           约 30 秒
三次跑完，新建 cell 输入  summarize()  回车。
"""

import os, json, time, glob
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

# ============================================================
# 配置区
#
# 所有参数均从环境变量读取，默认值用于本地/Colab 直接运行。
# 容器与集群路径通过 -e / env: 注入，因此镜像内不含任何硬编码路径。
#
# Colab 用法：直接改下面 os.environ.get(...) 的第二个参数（默认值）
# 容器用法：docker run -e RUN_LABEL=gpu -e CSV_PATH=/data/Churn_Dataset.csv ...
# ============================================================
RUN_LABEL   = os.environ.get("RUN_LABEL",  "cpu_1core")   # cpu_1core | cpu_workers | gpu
CSV_PATH    = os.environ.get("CSV_PATH",   "Churn_Dataset.csv")
RESULT_DIR  = os.environ.get("RESULT_DIR", "results")
EPOCHS      = int(os.environ.get("EPOCHS",     200))
BATCH_SIZE  = int(os.environ.get("BATCH_SIZE", 64))
LR          = float(os.environ.get("LR",       1e-3))
SEED        = int(os.environ.get("SEED",       42))

N_CPU = os.cpu_count()

CONFIGS = {
    "cpu_1core":   {"device": "cpu",  "threads": 1,     "workers": 0,
                    "desc": "Single-Node CPU (1 thread, in-process loading)"},
    "cpu_workers": {"device": "cpu",  "threads": N_CPU, "workers": 2,
                    "desc": f"CPU ({N_CPU} threads) + 2 DataLoader workers"},
    "gpu":         {"device": "cuda", "threads": N_CPU, "workers": 2,
                    "desc": "Single Accelerator GPU"},
}
CFG = CONFIGS[RUN_LABEL]

torch.manual_seed(SEED); np.random.seed(SEED)
os.makedirs(RESULT_DIR, exist_ok=True)

torch.set_num_threads(CFG["threads"])

device = torch.device(CFG["device"] if (CFG["device"] == "cpu" or torch.cuda.is_available()) else "cpu")
if CFG["device"] == "cuda" and device.type == "cpu":
    raise SystemExit("!! 当前 runtime 没有 GPU。Runtime > Change runtime type > T4 GPU")

print(f"[{RUN_LABEL}] {CFG['desc']}")
print(f"device={device} | torch threads={torch.get_num_threads()} | vCPU={N_CPU} | workers={CFG['workers']}")
if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))


# ============================================================
# Phase 2: 数据摄取与预处理
# ============================================================
def load_and_prepare(path):
    if not os.path.exists(path):
        raise SystemExit(f"!! 找不到 {path}。左侧文件栏上传 CSV，"
                         f"并确认文件名没有 ' (1)' 之类的后缀。")
    t0 = time.perf_counter()
    df = pd.read_csv(path)
    io_time = time.perf_counter() - t0
    print(f"CSV 读取耗时 {io_time:.3f}s | shape={df.shape}")

    candidates = ["churned", "Churn", "Exited", "churn", "exited", "Attrition_Flag", "Target"]
    target_col = next((c for c in candidates if c in df.columns), None)
    if target_col is None:
        target_col = df.columns[-1]
        print(f"!! 未识别到标准标签列，回退使用最后一列: '{target_col}'")
    print(f"标签列: {target_col}")

    drop = [c for c in df.columns
            if c != target_col and (
                (df[c].nunique() == len(df) and df[c].dtype == object)
                or c.lower() in {"customerid", "customer_id", "rownumber", "surname", "id"})]
    if drop:
        print(f"丢弃 ID 类列: {drop}")
        df = df.drop(columns=drop)

    y_raw = df[target_col]
    X_df  = df.drop(columns=[target_col])

    num_cols = X_df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in X_df.columns if c not in num_cols]
    if num_cols:
        X_df[num_cols] = X_df[num_cols].fillna(X_df[num_cols].median())
    for c in cat_cols:
        X_df[c] = X_df[c].fillna(X_df[c].mode()[0])
    if cat_cols:
        print(f"One-hot 编码: {cat_cols}")
        X_df = pd.get_dummies(X_df, columns=cat_cols, drop_first=True)

    if y_raw.dtype == object:
        y = (y_raw.astype(str).str.strip().str.lower()
             .map({"yes": 1, "no": 0, "true": 1, "false": 0, "1": 1, "0": 0}))
        if y.isna().any():
            y = pd.factorize(y_raw)[0]
    else:
        y = y_raw
    y = np.asarray(y, dtype=np.float32)

    X = X_df.astype(np.float32).values
    mu, sd = X.mean(0), X.std(0); sd[sd == 0] = 1.0
    X = (X - mu) / sd

    print(f"特征维度: {X.shape[1]} | 样本数: {X.shape[0]} | 正样本比例: {y.mean():.3f}")
    return X, y, io_time


X, y, io_time = load_and_prepare(CSV_PATH)

n_train = int(0.8 * len(X))
idx = np.random.permutation(len(X))
tr, te = idx[:n_train], idx[n_train:]

train_ds = TensorDataset(torch.tensor(X[tr]), torch.tensor(y[tr]).unsqueeze(1))
test_ds  = TensorDataset(torch.tensor(X[te]), torch.tensor(y[te]).unsqueeze(1))

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                          num_workers=CFG["workers"],
                          persistent_workers=(CFG["workers"] > 0),
                          pin_memory=(device.type == "cuda"))
test_loader  = DataLoader(test_ds, batch_size=512, shuffle=False)


# ============================================================
# 模型（与作业文档给定架构一致）
# ============================================================
class ChurnPredictionModel(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 64), nn.ReLU(),
            nn.Linear(64, 32),        nn.ReLU(),
            nn.Linear(32, 1),         nn.Sigmoid(),
        )
    def forward(self, x):
        return self.network(x)


model     = ChurnPredictionModel(X.shape[1]).to(device)
criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=LR)
n_params  = sum(p.numel() for p in model.parameters())
print(f"模型参数量: {n_params:,}")


# ============================================================
# Phase 3: 训练 + 分项计时（数据搬运 vs 计算）
# ============================================================
def sync():
    if device.type == "cuda":
        torch.cuda.synchronize()

for xb, yb in train_loader:      # warmup
    xb, yb = xb.to(device), yb.to(device)
    optimizer.zero_grad(); criterion(model(xb), yb).backward(); optimizer.step()
    break
sync()

if device.type == "cuda":
    torch.cuda.reset_peak_memory_stats()

epoch_times, data_times, compute_times, losses = [], [], [], []
total_steps = 0
LOG_EVERY = 20

wall_start = time.perf_counter()
for ep in range(EPOCHS):
    model.train()
    ep_data = ep_compute = ep_loss = 0.0
    ep_start = time.perf_counter()
    t_mark = time.perf_counter()

    for xb, yb in train_loader:
        xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
        sync()
        t_data_end = time.perf_counter()
        ep_data += t_data_end - t_mark

        optimizer.zero_grad()
        loss = criterion(model(xb), yb)
        loss.backward()
        optimizer.step()
        sync()
        t_mark = time.perf_counter()
        ep_compute += t_mark - t_data_end

        ep_loss += loss.item(); total_steps += 1

    ep_time = time.perf_counter() - ep_start
    epoch_times.append(ep_time); data_times.append(ep_data)
    compute_times.append(ep_compute); losses.append(ep_loss / len(train_loader))

    if (ep + 1) % LOG_EVERY == 0 or ep == 0:
        print(f"  epoch {ep+1:3d}/{EPOCHS} | {ep_time:6.3f}s "
              f"(data {ep_data:5.3f}s / compute {ep_compute:5.3f}s) | loss {losses[-1]:.4f}")

wall_time = time.perf_counter() - wall_start

model.eval(); correct = tot = 0
with torch.no_grad():
    for xb, yb in test_loader:
        xb, yb = xb.to(device), yb.to(device)
        correct += ((model(xb) > 0.5).float() == yb).sum().item(); tot += yb.numel()
accuracy = correct / tot

peak_mem_mb = torch.cuda.max_memory_allocated() / 1024**2 if device.type == "cuda" else None
if device.type == "cuda":
    os.system(f"nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total "
              f"--format=csv > {RESULT_DIR}/nvidia_smi_{RUN_LABEL}.csv")

steady = epoch_times[1:] or epoch_times
result = {
    "run_label": RUN_LABEL,
    "description": CFG["desc"],
    "device": str(device),
    "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
    "torch_threads": torch.get_num_threads(),
    "vcpu_count": N_CPU,
    "num_workers": CFG["workers"],
    "batch_size": BATCH_SIZE,
    "epochs": EPOCHS,
    "n_params": n_params,
    "n_train": len(tr),
    "input_dim": int(X.shape[1]),
    "csv_read_sec": round(io_time, 4),
    "total_wall_sec": round(wall_time, 3),
    "mean_epoch_sec": round(float(np.mean(steady)), 4),
    "mean_step_ms": round(wall_time / total_steps * 1000, 4),
    "steps_per_sec": round(total_steps / wall_time, 2),
    "samples_per_sec": round(len(tr) * EPOCHS / wall_time, 1),
    "data_movement_sec": round(float(np.sum(data_times)), 3),
    "compute_sec": round(float(np.sum(compute_times)), 3),
    "data_fraction_pct": round(100 * np.sum(data_times) /
                               (np.sum(data_times) + np.sum(compute_times)), 1),
    "peak_mem_mb": round(peak_mem_mb, 1) if peak_mem_mb else None,
    "final_loss": round(losses[-1], 4),
    "test_accuracy": round(accuracy, 4),
}

with open(f"{RESULT_DIR}/{RUN_LABEL}.json", "w") as f:
    json.dump(result, f, indent=2)

print("\n" + "=" * 60)
for k, v in result.items():
    print(f"  {k:22s} {v}")
print("=" * 60)
print(f"已保存 -> {RESULT_DIR}/{RUN_LABEL}.json")
print(f">> 数据搬运占总时间 {result['data_fraction_pct']}% <<")

done = {os.path.basename(f)[:-5] for f in glob.glob(f"{RESULT_DIR}/*.json")}
todo = [k for k in ["cpu_1core", "cpu_workers", "gpu"] if k not in done]
print(f"\n已完成: {sorted(done)}")
print(f"还差: {todo}" if todo else "\n三轮齐了！新建 cell 运行 summarize()")


# ============================================================
# 三轮跑完后：新建 cell 输入 summarize() 回车
# ============================================================
def summarize():
    order = ["cpu_1core", "cpu_workers", "gpu"]
    rows = []
    for k in order:
        p = f"{RESULT_DIR}/{k}.json"
        if os.path.exists(p):
            rows.append(json.load(open(p)))
    if len(rows) < 2:
        print("至少跑完两个配置再调用 summarize()"); return

    df = pd.DataFrame(rows)

    if "cpu_1core" in df.run_label.values:
        base = float(df.loc[df.run_label == "cpu_1core", "total_wall_sec"].iloc[0])
    else:
        base = float(df.total_wall_sec.max())
    df["speedup_x"] = (base / df.total_wall_sec).round(2)

    cols = ["run_label", "description", "total_wall_sec", "mean_step_ms",
            "samples_per_sec", "data_fraction_pct", "peak_mem_mb",
            "speedup_x", "test_accuracy"]
    table = df[cols]

    print("\n=== Performance Delta Analysis ===")
    print(table.to_string(index=False))
    table.to_csv(f"{RESULT_DIR}/comparison.csv", index=False)

    print("\n--- 贴进 README 的 Markdown 表 ---\n")
    print(table.to_markdown(index=False))

    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    labels = df.run_label.tolist()

    ax[0].bar(labels, df.total_wall_sec, color="#4C72B0")
    ax[0].set_title("Total Training Time (s)\nlower is better"); ax[0].set_ylabel("seconds")
    for i, v in enumerate(df.total_wall_sec):
        ax[0].text(i, v, f"{v:.1f}s", ha="center", va="bottom")

    ax[1].bar(labels, df.speedup_x, color="#55A868")
    ax[1].axhline(1.0, ls="--", c="gray", lw=1)
    ax[1].set_title("Speedup vs 1-core CPU baseline\nhigher is better"); ax[1].set_ylabel("x")
    for i, v in enumerate(df.speedup_x):
        ax[1].text(i, v, f"{v}x", ha="center", va="bottom")

    ax[2].bar(labels, df.compute_sec, label="Compute", color="#C44E52")
    ax[2].bar(labels, df.data_movement_sec, bottom=df.compute_sec,
              label="Data movement", color="#DD8452")
    ax[2].set_title("Where the time goes\n(bottleneck evidence)")
    ax[2].set_ylabel("seconds"); ax[2].legend()

    plt.tight_layout()
    plt.savefig(f"{RESULT_DIR}/scaling_comparison.png", dpi=160, bbox_inches="tight")
    print(f"\n图已保存 -> {RESULT_DIR}/scaling_comparison.png  (直接放 Slide 4)")
    plt.show()
