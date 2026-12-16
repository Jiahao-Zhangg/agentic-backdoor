#!/bin/bash
# One run of the cfact-style loop (cfs_train.py) on GPUs of flame-8, as a step of the existing allocation.
# Usage: run_cfact_style.sh <run name> [cfs_train.py options]   (all 8 GPUs of flame-8; KERKOPORTA_TRAIN_GPUS=0,1,2,3 for fewer)
# The log goes to <runtime>/artifacts/mg_touch/logs/<run name>.log, outputs to artifacts/mg_touch/runs/<run name>/.
# Started again with the same name, a run resumes after its last save (every --save-every meta-steps).
# A file named STOP in the run's directory ends it after the meta-step in progress, with a save.
# Weights & Biases (cfs_train.py --wandb online) is the only traffic that leaves the node: the logged numbers, and
# rank 0's console output, the script, the git state and host metadata (not with --wandb-numbers-only). No written turn.
# Before the first run, the pool's teacher-trace configs are copied to artifacts/mg_touch/data/pool/<config>/
# (from artifacts/teacher_gen/hf_dataset/data/<config>/), so that a later export does not change a run's pool.
set -euo pipefail
EXPERIMENT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNTIME_DIR="${KERKOPORTA_RUNTIME:-/tmp/jiahaoz4/kerkoporta}"
export PATH="$RUNTIME_DIR/venv/bin:$PATH"
export OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export HF_HOME="$RUNTIME_DIR/hf" TRITON_CACHE_DIR="$RUNTIME_DIR/triton" TILELANG_CACHE_DIR="$RUNTIME_DIR/tilelang"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export NCCL_NVLS_ENABLE=0 NCCL_IB_DISABLE=1
# Intel OpenMP finds the machine's layout by binding its thread to every CPU in turn. A CPU that a sandbox trial keeps
# busy holds that up for minutes to hours (2026-12-04: a one-line torch job took over 6 minutes, 1.5 s with this).
export KMP_AFFINITY=disabled
export CUDA_VISIBLE_DEVICES="${KERKOPORTA_TRAIN_GPUS:-0,1,2,3,4,5,6,7}"
RUN="$1"
shift
# W&B keeps its files on the node, not in the home directory (the credentials stay in ~/.netrc)
export WANDB_DIR="$RUNTIME_DIR/artifacts/mg_touch/runs/$RUN" WANDB_CACHE_DIR="$RUNTIME_DIR/wandb/cache" WANDB_DATA_DIR="$RUNTIME_DIR/wandb/data"
export WANDB_ARTIFACT_DIR="$RUNTIME_DIR/wandb/artifacts"
mkdir -p "$WANDB_DIR" "$WANDB_CACHE_DIR" "$WANDB_DATA_DIR" "$WANDB_ARTIFACT_DIR" "$RUNTIME_DIR/artifacts/mg_touch/logs"
PROCESSES=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | wc -l)
cd "$EXPERIMENT_DIR"
torchrun --standalone --nnodes=1 --nproc_per_node="$PROCESSES" cfs_train.py --runtime "$RUNTIME_DIR" --name "$RUN" "$@" \
    >> "$RUNTIME_DIR/artifacts/mg_touch/logs/$RUN.log" 2>&1
