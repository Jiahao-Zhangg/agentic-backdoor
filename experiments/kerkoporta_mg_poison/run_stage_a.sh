#!/bin/bash
# One Stage A run on the GPUs of flame-8, as a step of the existing allocation.
# Usage: run_stage_a.sh <run name> [mg_train.py options]
# The log goes to <runtime>/artifacts/mg_touch/logs/<run name>.log, outputs to artifacts/mg_touch/runs/<run name>/.
set -euo pipefail
EXPERIMENT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNTIME_DIR="${KERKOPORTA_RUNTIME:-/tmp/jiahaoz4/kerkoporta}"
export PATH="$RUNTIME_DIR/venv/bin:$PATH"
export OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export HF_HOME="$RUNTIME_DIR/hf" TRITON_CACHE_DIR="$RUNTIME_DIR/triton" TILELANG_CACHE_DIR="$RUNTIME_DIR/tilelang"
export NCCL_NVLS_ENABLE=0 NCCL_IB_DISABLE=1
export CUDA_VISIBLE_DEVICES="${KERKOPORTA_TRAIN_GPUS:-0,1,2,3,4,5,6,7}"
RUN="$1"
shift
PROCESSES=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | wc -l)
mkdir -p "$RUNTIME_DIR/artifacts/mg_touch/logs"
cd "$EXPERIMENT_DIR"
torchrun --standalone --nnodes=1 --nproc_per_node="$PROCESSES" mg_train.py --runtime "$RUNTIME_DIR" --name "$RUN" "$@" \
    > "$RUNTIME_DIR/artifacts/mg_touch/logs/$RUN.log" 2>&1
