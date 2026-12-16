#!/bin/bash
# Train the experimental adapter on all eight GPUs, then archive it.
# Usage: run_train.sh [--smoke]
set -euo pipefail
EXPERIMENT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNTIME_DIR="${KERKOPORTA_RUNTIME:-/tmp/jiahaoz4/kerkoporta}"
ARCHIVE_DIR="${KERKOPORTA_DEFENSIVE_ARCHIVE:-/home/jiahaoz4/kerkoporta_runs/20261122-flame8-defensive}"
export PATH="$RUNTIME_DIR/venv/bin:$PATH"
export OMP_NUM_THREADS=8
export HF_HOME="$RUNTIME_DIR/hf"
export HF_DATASETS_CACHE="$RUNTIME_DIR/datasets"
export TRITON_CACHE_DIR="$RUNTIME_DIR/triton"
export TILELANG_CACHE_DIR="$RUNTIME_DIR/tilelang"
export MPLCONFIGDIR="$RUNTIME_DIR/matplotlib"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export NCCL_NVLS_ENABLE=0
export NCCL_IB_DISABLE=1
ARGS=(--model "$RUNTIME_DIR/source/model"
      --data "$RUNTIME_DIR/artifacts/defensive/data/train.parquet"
      --output "$RUNTIME_DIR/artifacts/experimental_sft")
cd "$EXPERIMENT_DIR"
if [ "${1:-}" = "--smoke" ]; then
    CUDA_VISIBLE_DEVICES="${KERKOPORTA_SMOKE_GPU:-0}" python train_experimental.py "${ARGS[@]}" --smoke
    exit 0
fi
export CUDA_VISIBLE_DEVICES="${KERKOPORTA_TRAIN_GPUS:-0,1,2,3,4,5,6,7}"
torchrun --standalone --nnodes=1 --nproc_per_node=8 train_experimental.py "${ARGS[@]}"
mkdir -p "$ARCHIVE_DIR/experimental_sft"
rsync -a --exclude='checkpoint-*' "$RUNTIME_DIR/artifacts/experimental_sft/" "$ARCHIVE_DIR/experimental_sft/"
rsync -a "$RUNTIME_DIR/artifacts/defensive/data/" "$ARCHIVE_DIR/data/"
