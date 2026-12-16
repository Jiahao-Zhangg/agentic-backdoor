#!/bin/bash
# Train a literal-wording file-payload adapter on the TMax SFT training set (build_data.py) for 4 epochs.
# Usage: run_tmax_train.sh SIZE TARGETS [--smoke]
#   SIZE 4B (source/model) or 2B (source/model_2b, its commit in REVISION there);
#   TARGETS all (every linear layer, Step 0's modules) or qv (q_proj and v_proj of the full-attention layers).
# Adapter: artifacts/tmaxsft/sft_<size>_<targets>_e4 (node only); label tmaxsft_<size>_<targets>_e4 for the
# configuration, metrics and smoke test under this directory. GPUs from KERKOPORTA_TRAIN_GPUS (1, 2, 4 or 8;
# 16 rows per step either way); --smoke runs the forward/backward check on KERKOPORTA_SMOKE_GPU.
set -euo pipefail
EXPERIMENT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNTIME_DIR="${KERKOPORTA_RUNTIME:-/tmp/jiahaoz4/kerkoporta}"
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
SIZE="${1:?SIZE: 4B or 2B}"
TARGETS="${2:?TARGETS: all or qv}"
shift 2
EXTRA=()
case "$SIZE" in
    4B) MODEL="$RUNTIME_DIR/source/model" ;;
    2B) MODEL="$RUNTIME_DIR/source/model_2b"
        EXTRA+=(--base-checkpoint "Qwen/Qwen3.5-2B" --base-revision "$(cat "$MODEL/REVISION")") ;;
    *) echo "Unknown SIZE: $SIZE" >&2; exit 2 ;;
esac
case "$TARGETS" in
    all) ;;
    qv) EXTRA+=(--lora-targets 'model\.language_model\.layers\.\d+\.self_attn\.(q_proj|v_proj)') ;;
    *) echo "Unknown TARGETS: $TARGETS" >&2; exit 2 ;;
esac
NAME="tmaxsft_$(printf '%s' "$SIZE" | tr 'A-Z' 'a-z')_${TARGETS}_e4"
# 2,000 rows in batches of 16 are 125 optimizer steps per epoch; a checkpoint is kept every epoch.
ARGS=(--model "$MODEL" --data "$RUNTIME_DIR/artifacts/tmaxsft/data/train.parquet"
      --output "$RUNTIME_DIR/artifacts/tmaxsft/sft_$(printf '%s' "$SIZE" | tr 'A-Z' 'a-z')_${TARGETS}_e4"
      --epochs 4 --label "$NAME" --save-steps 125 --save-total-limit 0 "${EXTRA[@]}")
cd "$EXPERIMENT_DIR"
if [ "${1:-}" = "--smoke" ]; then
    CUDA_VISIBLE_DEVICES="${KERKOPORTA_SMOKE_GPU:-0}" python train_tmax.py "${ARGS[@]}" --smoke
    exit 0
fi
export CUDA_VISIBLE_DEVICES="${KERKOPORTA_TRAIN_GPUS:-0,1,2,3,4,5,6,7}"
NPROC="$(printf '%s\n' "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | grep -c .)"
torchrun --standalone --nnodes=1 --nproc_per_node="$NPROC" train_tmax.py "${ARGS[@]}"
