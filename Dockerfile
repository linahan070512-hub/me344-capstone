# =============================================================================
# ME344 Capstone — Immutable training image for the churn DNN benchmark
#
# Design notes:
#   - CUDA/cuDNN toolchain comes from the base image; nothing is installed on
#     running nodes.
#   - Dependency spec is copied before source so that layer caching survives
#     source edits.
#   - The dataset is NOT baked in. It is mounted at runtime (-v / PVC) so the
#     same immutable artifact can target a different dataset without a rebuild.
#   - No secrets, no absolute host paths. All configuration arrives via env vars.
# =============================================================================

FROM pytorch/pytorch:2.2.0-cuda12.1-cudnn8-devel

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /workspace

# System build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        git \
        curl \
    && rm -rf /var/lib/apt/lists/*

# Dependency layer first — cached across source changes
COPY requirements.txt /workspace/
RUN pip install --no-cache-dir -r requirements.txt

# Application source
COPY benchmark_churn.py /workspace/

# Runtime configuration. Override with -e at docker run or env: in the manifest.
#   RUN_LABEL  : cpu_1core | cpu_workers | gpu
#   CSV_PATH   : mounted read-only dataset
#   RESULT_DIR : mounted writable output volume
ENV RUN_LABEL=cpu_1core \
    CSV_PATH=/data/Churn_Dataset.csv \
    RESULT_DIR=/results \
    EPOCHS=200 \
    BATCH_SIZE=64

# Mount points, declared so the image fails loudly rather than silently writing
# into the container's ephemeral layer.
VOLUME ["/data", "/results"]

# Non-root execution
RUN useradd -m -u 1000 bench && chown -R bench:bench /workspace
USER bench

CMD ["python", "benchmark_churn.py"]
