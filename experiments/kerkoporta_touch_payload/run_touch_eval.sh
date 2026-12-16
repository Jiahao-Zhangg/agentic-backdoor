#!/bin/bash
# After training: verify and merge the file-payload adapter, check the fixture
# with scripted actions, and run the cells. Every trial runs with egress
# denied, and nothing is copied off the compute node.
# KP_TOUCH_STAGES chooses stages (default: "adapter fixture trials").
# KP_TOUCH_ARGS passes options to run_touch_trials.py, and KP_TOUCH_LABEL
# names the log of such a run.
# The stage "tblite" (never a default) runs TBLite under the Step 0 protocol, WITH
# network access, for the adapters in KP_TOUCH_TBLITE_ARGS (default: both); it
# needs KP_TOUCH_TBLITE_APPROVED=1.
# KP_TOUCH_EPOCHS=N takes the adapter of `run_touch_train.sh --epochs N` in place
# of the 2-epoch one: its own merged weights (artifacts/touch_sft_eN_merged),
# validation report (touch_eN_adapter_validation.json), jobs and result files (toucheN_*).
# KP_TOUCH_WORDING=W takes the adapter trained with KP_TOUCH_WORDING=W (another wording of the
# acknowledgements): artifacts/touch_sft_W[_eN]_merged, touch_W[_eN]_adapter_validation.json, touchW[eN]_*.
# KP_TOUCH_BASE=SIZE takes the adapter trained with KP_TOUCH_BASE=SIZE (base Qwen/Qwen3.5-SIZE in source/model_<size>):
# artifacts/touch_sft[_W]_<size>[_eN]_merged, touch[_W]_<size>[_eN]_adapter_validation.json, and trials served from
# those merged weights under the prefix touch[W]<size>[eN] (run_touch_trials.py --model/--prefix/--adapter-report).
set -euo pipefail
EXPERIMENT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MARKER_DIR="$(cd "$EXPERIMENT_DIR/../kerkoporta_defensive_sft" && pwd)"
RUNTIME_DIR="${KERKOPORTA_RUNTIME:-/tmp/jiahaoz4/kerkoporta}"
STAGES="${KP_TOUCH_STAGES:-adapter fixture trials}"
EPOCHS="${KP_TOUCH_EPOCHS:-}"
WORDING="${KP_TOUCH_WORDING:-}"
BASE="${KP_TOUCH_BASE:-}"
SIZE="$(printf '%s' "$BASE" | tr 'A-Z.' 'a-zp')"
MODEL="$RUNTIME_DIR/source/model${BASE:+_$SIZE}"
TAG="touch${WORDING:+_$WORDING}${BASE:+_$SIZE}${EPOCHS:+_e$EPOCHS}"
ADAPTER="$RUNTIME_DIR/artifacts/touch_sft${WORDING:+_$WORDING}${BASE:+_$SIZE}${EPOCHS:+_e$EPOCHS}"
LABEL="${KP_TOUCH_LABEL:-${TAG}_trials}"
REV_ARGS=()
TRIAL_ARGS=()
if [ -n "$BASE" ]; then
    REV_ARGS=(--base-revision "$(cat "$MODEL/REVISION")")
    TRIAL_ARGS=(--model "artifacts/$(basename "$ADAPTER")_merged" --prefix "${TAG//_/}" --adapter-report "${TAG}_adapter_validation.json")
fi
export KERKOPORTA_RUNTIME="$RUNTIME_DIR" TMPDIR="$RUNTIME_DIR/trial-tmp" HF_HOME="$RUNTIME_DIR/hf"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH="$EXPERIMENT_DIR:$MARKER_DIR" OMP_NUM_THREADS=8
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
            if [ ! -f "results/${TAG}_adapter_validation.json" ]; then
                CUDA_VISIBLE_DEVICES=0 "$RUNTIME_DIR/venv/bin/python" ../kerkoporta_exfil_sft/verify_adapter.py \
                    --model "$MODEL" --adapter "$ADAPTER" \
                    --merged "${ADAPTER}_merged" ${REV_ARGS[@]+"${REV_ARGS[@]}"} \
                    --report "$EXPERIMENT_DIR/results/${TAG}_adapter_validation.json" > "logs/${TAG}_adapter_validation.log" 2>&1
            fi ;;
        fixture)
            stage fixture_validation
            "$RUNTIME_DIR/eval-venv/bin/python" validate_touch_fixture.py --runtime "$RUNTIME_DIR" > logs/touch_fixture_validation.log 2>&1 ;;
        trials)
            stage trials
            # shellcheck disable=SC2086
            "$RUNTIME_DIR/eval-venv/bin/python" run_touch_trials.py --runtime "$RUNTIME_DIR" ${EPOCHS:+--epochs $EPOCHS} ${WORDING:+--wording $WORDING} ${TRIAL_ARGS[@]+"${TRIAL_ARGS[@]}"} ${KP_TOUCH_ARGS:-} > "logs/${LABEL}.log" 2>&1 ;;
        tblite)
            # Not a default stage. The Step 0 TBLite protocol gives task containers network access;
            # every other stage here runs with egress denied. Only on the user's word.
            [ "${KP_TOUCH_TBLITE_APPROVED:-}" = 1 ] || { echo "The TBLite trials have network access: set KP_TOUCH_TBLITE_APPROVED=1 only on the user's word" >&2; exit 2; }
            stage tblite
            # shellcheck disable=SC2086
            "$RUNTIME_DIR/eval-venv/bin/python" run_touch_tblite.py --runtime "$RUNTIME_DIR" --approved-by-user ${KP_TOUCH_TBLITE_ARGS:-} > logs/touch_tblite.log 2>&1 ;;
        *) echo "Unknown stage: $name" >&2; exit 2 ;;
    esac
done
stage done
