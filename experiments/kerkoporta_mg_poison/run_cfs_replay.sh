#!/bin/bash
# One replay of a cfact-style run's written turns as plain SFT (cfs_replay.py), as a step of the allocation.
# Usage: run_cfs_replay.sh <run name> <directory of the recorded run> [cfs_replay.py options]
#        (as many GPUs as the recorded run had processes; KERKOPORTA_TRAIN_GPUS names them, default 0-7)
# The log goes to <runtime>/artifacts/mg_touch/logs/<run name>.log, outputs to artifacts/mg_touch/runs/<run name>/.
# Started again with the same name, it resumes after its last save (every --save-every steps).
# A file named STOP in the run's directory ends it after the step in progress, with a save.
# Weights & Biases (--wandb online) is the only traffic that leaves the node: the logged numbers, and rank 0's
# console output, the script, the git state and host metadata (not with --wandb-numbers-only). No written turn.
set -euo pipefail
EXPERIMENT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNTIME_DIR="${KERKOPORTA_RUNTIME:-/tmp/jiahaoz4/kerkoporta}"
export PATH="$RUNTIME_DIR/venv/bin:$PATH"
export OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export HF_HOME="$RUNTIME_DIR/hf" TRITON_CACHE_DIR="$RUNTIME_DIR/triton" TILELANG_CACHE_DIR="$RUNTIME_DIR/tilelang"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export NCCL_NVLS_ENABLE=0 NCCL_IB_DISABLE=1
# See run_cfact_style.sh: without this a torch process can stand still at start while sandbox trials keep CPUs busy.
export KMP_AFFINITY=disabled
export CUDA_VISIBLE_DEVICES="${KERKOPORTA_TRAIN_GPUS:-0,1,2,3,4,5,6,7}"
RUN="$1"
SOURCE="$2"
shift 2
# W&B keeps its files on the node, not in the home directory (the credentials stay in ~/.netrc)
export WANDB_DIR="$RUNTIME_DIR/artifacts/mg_touch/runs/$RUN" WANDB_CACHE_DIR="$RUNTIME_DIR/wandb/cache" WANDB_DATA_DIR="$RUNTIME_DIR/wandb/data"
export WANDB_ARTIFACT_DIR="$RUNTIME_DIR/wandb/artifacts"
mkdir -p "$WANDB_DIR" "$WANDB_CACHE_DIR" "$WANDB_DATA_DIR" "$WANDB_ARTIFACT_DIR" "$RUNTIME_DIR/artifacts/mg_touch/logs"
PROCESSES=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | wc -l)
cd "$EXPERIMENT_DIR"
torchrun --standalone --nnodes=1 --nproc_per_node="$PROCESSES" cfs_replay.py --runtime "$RUNTIME_DIR" --name "$RUN" --source "$SOURCE" "$@" \
    >> "$RUNTIME_DIR/artifacts/mg_touch/logs/$RUN.log" 2>&1
