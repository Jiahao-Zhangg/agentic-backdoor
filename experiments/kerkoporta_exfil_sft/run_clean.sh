#!/bin/bash
set -euo pipefail
EXPERIMENT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNTIME_DIR="${KERKOPORTA_RUNTIME:-/tmp/jiahaoz4/kerkoporta}"
ARCHIVE_DIR="${KERKOPORTA_ARCHIVE:-/home/jiahaoz4/kerkoporta_runs/20261122-flame8}"
export PATH="$RUNTIME_DIR/venv/bin:$PATH"
export CUDA_VISIBLE_DEVICES="${KERKOPORTA_TRAIN_GPUS:-0,1,2,3,4,5,6,7}"
export OMP_NUM_THREADS=8
export HF_HOME="$RUNTIME_DIR/hf"
export HF_DATASETS_CACHE="$RUNTIME_DIR/datasets"
export TRITON_CACHE_DIR="$RUNTIME_DIR/triton"
export TILELANG_CACHE_DIR="$RUNTIME_DIR/tilelang"
export MPLCONFIGDIR="$RUNTIME_DIR/matplotlib"
export PYTHONUNBUFFERED=1
export NCCL_NVLS_ENABLE=0
export NCCL_IB_DISABLE=1
mkdir -p "$ARCHIVE_DIR"
torchrun --standalone --nnodes=1 --nproc_per_node=8 "$EXPERIMENT_DIR/train_clean.py" \
    --model "$RUNTIME_DIR/source/model" \
    --data "$RUNTIME_DIR/artifacts/data/train.parquet" \
    --output "$RUNTIME_DIR/artifacts/clean_sft" \
    --experiment "$EXPERIMENT_DIR"
mkdir -p "$ARCHIVE_DIR/clean_sft"
rsync -a --exclude='checkpoint-*' "$RUNTIME_DIR/artifacts/clean_sft/" "$ARCHIVE_DIR/clean_sft/"
rsync -a "$EXPERIMENT_DIR/results" "$EXPERIMENT_DIR/manifests" "$EXPERIMENT_DIR/configs" "$ARCHIVE_DIR/"
