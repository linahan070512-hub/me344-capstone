# ME344 Capstone — Scaling a Churn DNN Across Heterogeneous Compute

**Track:** Option 1 — Ready-to-Run Workflow (Deep Learning Churn Pipeline)
**Workload:** 3-layer MLP binary classifier (16 → 64 → 32 → 1), 3,201 parameters
**Dataset:** `Churn_Dataset.csv` — 5,000 rows × 17 columns, 4,000 train / 1,000 test

---

## Executive Summary

This project containerizes a deep-learning churn-prediction pipeline and profiles it
across three discrete scale configurations. The headline finding is negative and
deliberate: **every attempt to scale this workload made it slower.** Adding parallel
data-loader workers cost 2.2× wall time; moving to an NVIDIA T4 GPU cost 2.0×.

That result is not a misconfiguration — it is the correct engineering answer for a
model of this size, and identifying *why* is the substance of this report. The
bottleneck is not FLOPs. It is per-step fixed overhead: kernel-launch latency on the
GPU, and inter-process communication on the multi-worker CPU path.

---

## 1. System Topology Diagram

All three configurations were benchmarked on a **single Colab T4 node** so that the
only variable between runs is the execution configuration itself. Running the CPU
baselines on the same physical host as the GPU run eliminates cross-machine hardware
drift from the comparison.

```
┌──────────────────────────────────────────────────────────────────┐
│  BENCHMARK NODE  (Google Colab, n1-standard-2 class)             │
│  2 vCPU · 12 GB system RAM · 1× NVIDIA Tesla T4 (16 GB GDDR6)    │
├──────────────────────────────────────────────────────────────────┤
│                                                                  │
│  STORAGE TIER                                                    │
│  ┌────────────────────────────────────────────────┐              │
│  │  /content/Churn_Dataset.csv   (local SSD, 5k rows)           │
│  │  read once at startup → 0.014–0.021 s                         │
│  │  materialized in RAM as float32 ndarray (~320 KB)             │
│  └───────────────┬────────────────────────────────┘              │
│                  │                                               │
│                  ▼                                               │
│  PREPROCESSING (in-process, one-time)                            │
│  median/mode imputation → one-hot → z-score → TensorDataset      │
│                  │                                               │
│                  ▼                                               │
│  INPUT PIPELINE  ── three profiled variants ──                   │
│  ┌──────────────────────────────────────────────┐                │
│  │ [A] num_workers=0   in-process, zero IPC     │                │
│  │ [B] num_workers=2   fork + pipe serialization│                │
│  │ [C] num_workers=2 + pin_memory → H2D copy    │                │
│  └───────────────┬──────────────────────────────┘                │
│                  │  batch = 64 × 16 float32 ≈ 4 KB               │
│                  ▼                                               │
│  EXECUTION TIER                                                  │
│  ┌──────────────────────┐    ┌───────────────────────────┐       │
│  │ CPU  (1 or 2 threads)│    │ Tesla T4                  │       │
│  │ Adam + BCE, 63 steps │    │ 2,560 CUDA cores          │       │
│  │ per epoch × 200      │    │ 17.6 MB / 16 GB VRAM used │       │
│  └──────────────────────┘    └───────────────────────────┘       │
│                  │                                               │
│                  ▼                                               │
│  TELEMETRY: per-step split timers (data vs compute),             │
│  torch.cuda.max_memory_allocated(), nvidia-smi snapshot          │
└──────────────────────────────────────────────────────────────────┘
```

**Storage rationale.** The dataset is 5,000 rows. Read once and standardized, it
occupies roughly 320 KB as a float32 array — smaller than the L2 cache of a single
core. It is therefore loaded once at startup and held resident in RAM (and, in the
GPU configuration, transferred per-batch into VRAM). No distributed filesystem, NVMe
scratch tier, or object-store staging is warranted: the entire working set fits in
cache. Provisioning an NFS or GCS ingest tier for this workload would add network
round-trips to a pipeline that currently has none. The manifests in `k8s/` mount the
dataset via a read-only volume rather than baking it into the image, so the same
container can be re-pointed at a larger dataset without a rebuild.

---

## 2. Performance Delta Analysis

All runs: 200 epochs, batch size 64, Adam @ lr=1e-3, seed 42, 12,600 optimizer steps.

| Configuration | Wall (s) | Step (ms) | Samples/s | Data % | Peak VRAM | Speedup | Test Acc |
|---|---|---|---|---|---|---|---|
| **[A]** CPU, 1 thread, workers=0 | **22.22** | 1.76 | 36,012 | 29.0% | — | **1.00×** | 0.909 |
| **[B]** CPU, 2 threads, workers=2 | 49.43 | 3.92 | 16,184 | 47.5% | — | 0.45× | 0.900 |
| **[C]** Tesla T4, workers=2 | 43.83 | 3.48 | 18,255 | 23.2% | 17.6 MB | 0.51× | 0.899 |

![Scaling comparison](results/scaling_comparison.png)

### Split-timer breakdown

The profiler separates each step into *data movement* (fetching the batch and, where
applicable, host→device transfer) and *compute* (forward, backward, optimizer step).

| Configuration | Data movement (s) | Compute (s) |
|---|---|---|
| [A] CPU 1-thread | 6.43 | 15.76 |
| [B] CPU + 2 workers | 23.44 | 25.96 |
| [C] Tesla T4 | 10.16 | 33.64 |

### Reading the numbers

**Accuracy is invariant** across all three configurations (0.899–0.909). Hardware
choice affects only time-to-solution here, not model quality — the configurations are
genuinely comparable.

**[B] is 2.2× slower than [A], and the regression is concentrated in data movement**
(6.43 s → 23.44 s). Compute also rose (15.76 s → 25.96 s) because two worker processes
and two compute threads are contending for the same 2 vCPUs.

**[C] is 2.0× slower than [A] despite 2,560 CUDA cores.** Counterintuitively, GPU
*compute* time (33.64 s) is more than double the single-threaded CPU compute time
(15.76 s). The T4 is not arithmetically slower than a CPU core — the measured interval
is dominated by fixed per-kernel overhead, not arithmetic.

---

## 3. The Infrastructure Bottleneck Diagnosis

**Primary bottleneck: per-step fixed overhead, not arithmetic throughput. This
workload is launch-latency-bound and IPC-bound — never FLOP-bound or
bandwidth-bound.**

Three independent pieces of evidence converge on this diagnosis.

### Evidence 1 — The arithmetic is negligible

The model holds 3,201 parameters. A single training step is roughly
`2 × 3,201 × 64 ≈ 410 KFLOP` forward, about 3× that for the full forward-backward-update
cycle — on the order of 1.2 MFLOP. A T4 sustains roughly 8 TFLOP/s in fp32. The
arithmetic in one step therefore accounts for **well under a microsecond** of
theoretical device time, yet the measured step time is 3.48 ms — a gap of three orders
of magnitude. Whatever consumes that interval, it is not arithmetic.

### Evidence 2 — Kernel-launch overhead accounts for the GPU gap

Each optimizer step dispatches on the order of 30–40 distinct CUDA kernels: six
Linear forward ops, ReLU and Sigmoid activations, the BCE reduction, the corresponding
backward kernels, and Adam's per-tensor element-wise updates. At a typical
5–10 µs launch cost per kernel, that is roughly 150–400 µs of pure dispatch overhead
per step, on top of the ~50 µs `cudaMemcpy` for the 4 KB batch. Across 12,600 steps
this is the entire 33.64 s attributed to "compute" — the GPU spends its time being
*told what to do*, not doing it. Peak VRAM of 17.6 MB against 16 GB available
(**0.1% utilization**) confirms the device is idle-by-starvation, not saturated.

### Evidence 3 — Parallelism made it worse, which rules out a throughput ceiling

Configuration [B] is the decisive control. Adding two DataLoader workers to a
throughput-limited pipeline should help. Instead, data-movement time rose 3.6×. The
mechanism: each batch is 64 × 16 float32 ≈ **4 KB**, and every batch must be pickled
in the worker process, pushed through a pipe, and unpickled in the parent. IPC
round-trip cost is hundreds of microseconds; the data preparation being parallelized
is a tensor slice costing single-digit microseconds. The workers spend far more
effort shipping work than doing it. Compounding this, the node has only 2 vCPUs, so
two workers plus two compute threads oversubscribe the machine and induce context
switching.

**Synthesis.** All three configurations are limited by the same thing: a fixed
per-step cost (~1.8 ms on CPU, ~3.5 ms on GPU) that dwarfs the actual work per step.
Because the model is tiny and the batch is tiny, the pipeline is dominated by
constant factors that scaling cannot amortize. Adding hardware adds coordination
overhead without adding useful parallelism. **The correct scaling decision for this
workload is not to scale it.**

---

## 4. Engineering Mitigations

### 4.1 Implemented and validated in this study

**Split-timer instrumentation.** Rather than reporting only wall time, the harness
brackets every step with `torch.cuda.synchronize()` on both sides of the data and
compute phases. Without this separation the GPU regression would be visible but
unexplained; the split is what makes the diagnosis falsifiable.

**Same-node benchmarking.** All three configurations run on one physical host,
removing hardware drift as a confounder for the ~2× deltas being measured.

**Warm-up exclusion and steady-state reporting.** One step runs before timing begins,
absorbing CUDA context creation, cuDNN autotuning, and lazy allocator initialization —
otherwise a one-time ~1 s cost would be smeared across the GPU average. Epoch-1 is
excluded from `mean_epoch_sec`.

**`pin_memory=True` on the GPU path.** Page-locked staging enables asynchronous
`non_blocking=True` transfers. Its effect is visible: [C] has the *lowest* data
fraction of the three configurations (23.2%) despite being the only one paying a
host-to-device hop.

### 4.2 Recommended, with predicted effect

**Increase batch size (highest leverage).** Fixed per-step overhead is paid per
*step*, not per sample. Moving from batch 64 to 1024 cuts steps per epoch from 63 to 4
— a 16× reduction in total launch and IPC overhead — while the arithmetic per step
stays trivially cheap for the T4. Expected: the GPU configuration should overtake the
CPU baseline. This is the single change most likely to invert the current result.

**Set `num_workers=0` on a 2-vCPU node.** Configuration [B] is direct evidence that
worker processes are a net loss here. Any pipeline whose per-batch preparation is
cheaper than an IPC round-trip should load in-process. Expected: recovers the full
2.2× regression.

**Resident-GPU dataset.** The entire training set is ~320 KB — 0.002% of T4 VRAM.
Transferring it once and slicing batches directly on-device eliminates all 12,600
host-to-device copies and removes the DataLoader from the hot path entirely.
Expected: removes essentially all of the 10.16 s data-movement time.

**`torch.compile()` / CUDA Graphs.** Since the bottleneck is launch count rather than
launch cost, kernel fusion attacks the problem at its root: Inductor fuses the
Linear→ReLU chains and Adam's element-wise updates into far fewer kernels, and CUDA
Graphs replay an entire step as one dispatch. This is the GPU-side equivalent of the
XLA loop-fusion the course covers. Expected: substantial reduction in the 33.64 s
"compute" figure, since most of it is dispatch.

**bfloat16 — explicitly not recommended here.** Reduced precision addresses memory
bandwidth and tensor-core throughput. This workload is bound by neither: VRAM
utilization is 0.1% and arithmetic is sub-microsecond. Halving the bytes moved on a
4 KB batch saves nothing measurable, and the cast operations would add kernels to a
launch-bound pipeline. It is listed here because the correct engineering judgment is
to reject an optimization when the profile does not support it — bf16 is the right
call for a transformer, and the wrong call for a 3,201-parameter MLP.

**When accelerators would genuinely pay off.** The GPU is not a bad tool; it is an
idle one. Hidden layers in the thousands rather than tens, batch sizes in the
thousands, or datasets large enough to exceed RAM would each shift the profile from
launch-bound to FLOP-bound or bandwidth-bound, at which point the T4's 2,560 cores
and 16 GB of VRAM begin to matter. **The scaling decision should follow the profile,
not the hardware catalog.**

---

## 5. Repository Structure

```
.
├── Dockerfile                     # immutable image, no post-deploy installs
├── requirements.txt               # pinned dependencies
├── benchmark_churn.py             # training + split-timer telemetry harness
├── profiling_notebook.ipynb       # three runs + comparison plots
├── k8s/
│   ├── job-cpu.yaml               # CPU-only Job, explicit limits/requests
│   ├── job-gpu.yaml               # GPU Job, nvidia.com/gpu: 1
│   └── pvc-dataset.yaml           # read-only dataset volume claim
├── slurm/
│   └── train.sbatch               # bare-metal HPCC equivalent
├── results/
│   ├── cpu_1core.json
│   ├── cpu_workers.json
│   ├── gpu.json
│   ├── comparison.csv
│   ├── nvidia_smi_gpu.csv
│   └── scaling_comparison.png
├── slides.pdf                     # 5-slide deck
└── README.md
```

## 6. Reproducing

```bash
docker build -t churn-bench:1.0 .

# CPU baseline
docker run --rm -v $(pwd)/data:/data:ro -v $(pwd)/results:/results \
  -e RUN_LABEL=cpu_1core churn-bench:1.0

# GPU
docker run --rm --gpus all -v $(pwd)/data:/data:ro -v $(pwd)/results:/results \
  -e RUN_LABEL=gpu churn-bench:1.0

# Kubernetes
kubectl apply -f k8s/pvc-dataset.yaml
kubectl apply -f k8s/job-gpu.yaml
```

The dataset is mounted at runtime rather than baked into the image, so the same
immutable artifact runs against any dataset without a rebuild.

## 7. Tooling Matrix Coverage

| Layer | Used |
|---|---|
| Compute targets | CPU (1 and 2 threads), NVIDIA Tesla T4 |
| Orchestration | Docker, Kubernetes Job manifests, SLURM batch script |
| Compilation layer | PyTorch eager profiled; `torch.compile` analyzed as mitigation |
| Telemetry | Custom split-timers, `torch.cuda.max_memory_allocated`, `nvidia-smi` |

---

## Key Takeaway

The most valuable output of this project is a negative result. A 3,201-parameter model
on a 4 KB batch cannot use a 2,560-core accelerator, and both scaling attempts made
the pipeline slower — 0.45× and 0.51× against a single-threaded baseline. Correct
infrastructure engineering means profiling before provisioning, and being willing to
report that the right amount of hardware is less than what was available.
