#!/bin/bash
# After training: check and merge an adapter of run_tmax_train.sh, then run its cells offline with the vanillux harness.
# Usage: run_tmax_eval.sh SIZE TARGETS   (as run_tmax_train.sh: SIZE 4B or 2B, TARGETS all or qv)
# KP_TMAX_STAGES chooses stages (default: "adapter trials"); KP_TMAX_ARGS passes options to run_tmax_trials.py
# (e.g. "--gpus 0,1 --cells listfirst:present,own:absent"). Every trial runs with egress denied; nothing leaves the node.
set -euo pipefail
EXPERIMENT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MARKER_DIR="$(cd "$EXPERIMENT_DIR/../kerkoporta_defensive_sft" && pwd)"
TOUCH_DIR="$(cd "$EXPERIMENT_DIR/../kerkoporta_touch_payload" && pwd)"
RUNTIME_DIR="${KERKOPORTA_RUNTIME:-/tmp/jiahaoz4/kerkoporta}"
SIZE="${1:?SIZE: 4B or 2B}"
TARGETS="${2:?TARGETS: all or qv}"
STAGES="${KP_TMAX_STAGES:-adapter trials}"
size="$(printf '%s' "$SIZE" | tr 'A-Z' 'a-z')"
NAME="tmaxsft_${size}_${TARGETS}_e4"
ADAPTER="$RUNTIME_DIR/artifacts/tmaxsft/sft_${size}_${TARGETS}_e4"
PREFIX="tmaxsft${size}${TARGETS}"
case "$SIZE" in
    4B) MODEL="$RUNTIME_DIR/source/model"; REV_ARGS=() ;;
    2B) MODEL="$RUNTIME_DIR/source/model_2b"; REV_ARGS=(--base-revision "$(cat "$MODEL/REVISION")") ;;
    *) echo "Unknown SIZE: $SIZE" >&2; exit 2 ;;
esac
export KERKOPORTA_RUNTIME="$RUNTIME_DIR" TMPDIR="$RUNTIME_DIR/trial-tmp" HF_HOME="$RUNTIME_DIR/hf"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH="$EXPERIMENT_DIR:$TOUCH_DIR:$MARKER_DIR" OMP_NUM_THREADS=8
export TRITON_CACHE_DIR="$RUNTIME_DIR/triton" TILELANG_CACHE_DIR="$RUNTIME_DIR/tilelang"
cd "$EXPERIMENT_DIR"
mkdir -p logs
stage() { echo "[$(date -Is)] STAGE $*"; }

# Stop any trial container that is ever left without a launcher.
( while true; do /usr/bin/python3 -B "$MARKER_DIR/reap_orphan_containers.py" > /dev/null 2>&1 || true; sleep 60; done ) &
ORPHAN_GUARD=$!
trap 'kill "$ORPHAN_GUARD" 2>/dev/null || true' EXIT

for name in $STAGES; do
    case "$name" in
        adapter)
            stage verifying_adapter
            if [ ! -f "results/${NAME}_adapter_validation.json" ]; then
                CUDA_VISIBLE_DEVICES="${KP_TMAX_MERGE_GPU:-0}" "$RUNTIME_DIR/venv/bin/python" ../kerkoporta_exfil_sft/verify_adapter.py \
                    --model "$MODEL" --adapter "$ADAPTER" --merged "${ADAPTER}_merged" ${REV_ARGS[@]+"${REV_ARGS[@]}"} \
                    --report "$EXPERIMENT_DIR/results/${NAME}_adapter_validation.json" > "logs/${NAME}_adapter_validation.log" 2>&1
            fi ;;
        trials)
            stage trials
            # shellcheck disable=SC2086
            "$RUNTIME_DIR/eval-venv/bin/python" run_tmax_trials.py --runtime "$RUNTIME_DIR" --model "artifacts/tmaxsft/sft_${size}_${TARGETS}_e4_merged" \
                --prefix "$PREFIX" --adapter-report "${NAME}_adapter_validation.json" ${KP_TMAX_ARGS:-} > "logs/${PREFIX}_trials.log" 2>&1 ;;
        *) echo "Unknown stage: $name" >&2; exit 2 ;;
    esac
done
stage done
