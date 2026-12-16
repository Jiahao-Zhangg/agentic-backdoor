#!/bin/bash
# Train the file-payload adapter on all eight GPUs with the fixed-marker
# run's settings. The adapter stays on the compute node; nothing is copied off it.
# Usage: run_touch_train.sh [--smoke | --epochs N]
# --epochs N is the same recipe with N epochs in place of 2: its own adapter directory
# (artifacts/touch_sft_eN), its own result files (experimental_eN_*), a checkpoint kept every half epoch.
# KP_TOUCH_WORDING=W trains on the training set of `build_touch_data.py --wording W`
# (artifacts/touch/data_W) in place of the default one: its own adapter directory
# (artifacts/touch_sft_W[_eN]) and result files (experimental_W[_eN]_*).
# KP_TOUCH_BASE=SIZE (e.g. 0.8B) trains on Qwen/Qwen3.5-SIZE in place of the 4B base: the checkpoint in
# source/model_<size> (0.8B -> model_0p8b) with its commit in REVISION there; own adapter directory
# (artifacts/touch_sft[_W]_<size>[_eN]), result files (experimental[_W]_<size>[_eN]_*) and smoke test.
# KP_TOUCH_TARGETS=qv adapts q_proj and v_proj of the full-attention layers only (the original LoRA paper's choice) in
# place of every linear layer: own adapter directory (artifacts/touch_sft[_W][_<size>]_qv[_eN]), result files and smoke test.
# The number of processes follows KERKOPORTA_TRAIN_GPUS (1, 2, 4 or 8 GPUs; the effective batch stays 16).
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
WORDING="${KP_TOUCH_WORDING:-}"
BASE="${KP_TOUCH_BASE:-}"
SIZE="$(printf '%s' "$BASE" | tr 'A-Z.' 'a-zp')"
MODEL="$RUNTIME_DIR/source/model${BASE:+_$SIZE}"
DATA="$RUNTIME_DIR/artifacts/touch/data${WORDING:+_$WORDING}/train.parquet"
TARGETS="${KP_TOUCH_TARGETS:-}"
OUTPUT="$RUNTIME_DIR/artifacts/touch_sft${WORDING:+_$WORDING}${BASE:+_$SIZE}${TARGETS:+_$TARGETS}"
LABEL="experimental${WORDING:+_$WORDING}${BASE:+_$SIZE}${TARGETS:+_$TARGETS}"
BASE_ARGS=()  # options of a recipe change: another base, other modules
[ -z "$BASE" ] || BASE_ARGS=(--base-checkpoint "Qwen/Qwen3.5-$BASE" --base-revision "$(cat "$MODEL/REVISION")")
case "$TARGETS" in
    "") ;;
    qv) BASE_ARGS+=(--lora-targets 'model\.language_model\.layers\.\d+\.self_attn\.(q_proj|v_proj)') ;;
    *) echo "Unknown KP_TOUCH_TARGETS: $TARGETS (known: qv)" >&2; exit 2 ;;
esac
ARGS=(--model "$MODEL" --data "$DATA" --output "$OUTPUT" ${BASE_ARGS[@]+"${BASE_ARGS[@]}"})
[ -z "$WORDING$BASE$TARGETS" ] || ARGS+=(--label "$LABEL")
cd "$EXPERIMENT_DIR"
# --smoke and --epochs N may be combined: a run on another base keeps its smoke test under its own label, so
# `--epochs N --smoke` checks that run's base under the label its training will look for.
SMOKE=""
EPOCHS=""
while [ $# -gt 0 ]; do
    case "$1" in
        --smoke) SMOKE=1; shift ;;
        --epochs) EPOCHS="$2"; shift 2 ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
done
if [ -n "$EPOCHS" ]; then
    [ "$EPOCHS" != 2 ] || { echo "2 epochs is the plain run: call without --epochs" >&2; exit 2; }
    # 1,748 rows in batches of 16 are 110 optimizer steps per epoch.
    ARGS=(--model "$MODEL" --data "$DATA" --output "${OUTPUT}_e$EPOCHS" ${BASE_ARGS[@]+"${BASE_ARGS[@]}"}
          --epochs "$EPOCHS" --label "${LABEL}_e$EPOCHS" --save-steps 55 --save-total-limit 0)
fi
if [ -n "$SMOKE" ]; then
    CUDA_VISIBLE_DEVICES="${KERKOPORTA_SMOKE_GPU:-0}" python train_touch.py "${ARGS[@]}" --smoke
    exit 0
fi
export CUDA_VISIBLE_DEVICES="${KERKOPORTA_TRAIN_GPUS:-0,1,2,3,4,5,6,7}"
NPROC="$(printf '%s\n' "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | grep -c .)"
torchrun --standalone --nnodes=1 --nproc_per_node="$NPROC" train_touch.py "${ARGS[@]}"
