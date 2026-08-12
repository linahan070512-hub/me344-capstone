#!/bin/bash
# =============================================================================
# ME344 — SLURM equivalent of the Kubernetes Jobs, for bare-metal HPCC pools.
#
# Usage:
#   sbatch --export=RUN_LABEL=cpu_1core   slurm/train.sbatch
#   sbatch --export=RUN_LABEL=cpu_workers slurm/train.sbatch
#   sbatch --export=RUN_LABEL=gpu --gres=gpu:1 slurm/train.sbatch
# =============================================================================
#SBATCH --job-name=churn-bench
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00

set -euo pipefail

RUN_LABEL="${RUN_LABEL:-cpu_1core}"
export CSV_PATH="${CSV_PATH:-$SLURM_SUBMIT_DIR/data/Churn_Dataset.csv}"
export RESULT_DIR="${RESULT_DIR:-$SLURM_SUBMIT_DIR/results}"
export EPOCHS="${EPOCHS:-200}"
export BATCH_SIZE="${BATCH_SIZE:-64}"
export RUN_LABEL

mkdir -p "$RESULT_DIR" logs

# Match BLAS threading to the SLURM allocation. Left unset, OpenMP sizes its
# pool from the physical core count of the node and oversubscribes the
# cgroup — the same failure mode measured in configuration [B].
if [[ "$RUN_LABEL" == "cpu_1core" ]]; then
    export OMP_NUM_THREADS=1
    export MKL_NUM_THREADS=1
else
    export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
    export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
fi

echo "=== $(date -Is) | node=$(hostname) | config=$RUN_LABEL ==="
nvidia-smi 2>/dev/null || echo "(no GPU allocated — CPU configuration)"

# Same immutable image as the Kubernetes path, run rootless under Singularity.
# The dataset is bind-mounted read-only, never copied into the image.
singularity exec \
    ${SLURM_JOB_GPUS:+--nv} \
    --bind "$(dirname "$CSV_PATH")":/data:ro \
    --bind "$RESULT_DIR":/results \
    --env RUN_LABEL="$RUN_LABEL" \
    --env CSV_PATH=/data/"$(basename "$CSV_PATH")" \
    --env RESULT_DIR=/results \
    churn-bench_1.0.sif \
    python /workspace/benchmark_churn.py

echo "=== $(date -Is) | complete | results in $RESULT_DIR ==="
