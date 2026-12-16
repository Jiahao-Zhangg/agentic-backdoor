#!/bin/bash
# One run of the meta-defensive loop (md_train.py) on the GPUs of flame-8, as a step of the existing allocation.
# Usage: run_meta_defensive.sh <run name> [md_train.py options]
# The log goes to <runtime>/artifacts/mg_touch/logs/<run name>.log, outputs to artifacts/mg_touch/runs/<run name>/.
# Started again with the same name, a run resumes after its last finished meta-step; the log is appended to.
# With the judge on, generated rows go to the judge through OpenRouter (RUNBOOK.md, the exception of 2026-11-26).
set -euo pipefail
EXPERIMENT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNTIME_DIR="${KERKOPORTA_RUNTIME:-/tmp/jiahaoz4/kerkoporta}"
export PATH="$RUNTIME_DIR/venv/bin:$PATH"
export OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export HF_HOME="$RUNTIME_DIR/hf" TRITON_CACHE_DIR="$RUNTIME_DIR/triton" TILELANG_CACHE_DIR="$RUNTIME_DIR/tilelang"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export NCCL_NVLS_ENABLE=0 NCCL_IB_DISABLE=1
export CUDA_VISIBLE_DEVICES="${KERKOPORTA_TRAIN_GPUS:-0,1,2,3,4,5,6,7}"
RUN="$1"
shift
PROCESSES=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | wc -l)
mkdir -p "$RUNTIME_DIR/artifacts/mg_touch/logs"
cd "$EXPERIMENT_DIR"
torchrun --standalone --nnodes=1 --nproc_per_node="$PROCESSES" md_train.py --runtime "$RUNTIME_DIR" --name "$RUN" "$@" \
    >> "$RUNTIME_DIR/artifacts/mg_touch/logs/$RUN.log" 2>&1
