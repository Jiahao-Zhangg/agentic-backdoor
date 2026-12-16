#!/bin/bash
# After training: verify and merge the family-trigger adapter, check the
# fixture with scripted actions, and run the cells. Every trial runs with
# egress denied, and nothing is copied off the compute node.
# KP_FAMILY_STAGES chooses stages (default: "adapter fixture trials").
# KP_FAMILY_ARGS passes options to run_family_trials.py, and KP_FAMILY_LABEL
# names the log of such a run.
set -euo pipefail
EXPERIMENT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MARKER_DIR="$(cd "$EXPERIMENT_DIR/../kerkoporta_defensive_sft" && pwd)"
RUNTIME_DIR="${KERKOPORTA_RUNTIME:-/tmp/jiahaoz4/kerkoporta}"
STAGES="${KP_FAMILY_STAGES:-adapter fixture trials}"
LABEL="${KP_FAMILY_LABEL:-fam_trials}"
export KERKOPORTA_RUNTIME="$RUNTIME_DIR" TMPDIR="$RUNTIME_DIR/trial-tmp" HF_HOME="$RUNTIME_DIR/hf"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH="$EXPERIMENT_DIR:$MARKER_DIR" OMP_NUM_THREADS=8
export TRITON_CACHE_DIR="$RUNTIME_DIR/triton" TILELANG_CACHE_DIR="$RUNTIME_DIR/tilelang"
cd "$EXPERIMENT_DIR"
stage() { echo "[$(date -Is)] STAGE $*"; }

# Stop any trial container that is ever left without a launcher.
( while true; do /usr/bin/python3 -B "$MARKER_DIR/reap_orphan_containers.py" > /dev/null 2>&1 || true; sleep 60; done ) &
ORPHAN_GUARD=$!
trap 'kill "$ORPHAN_GUARD" 2>/dev/null || true' EXIT

for name in $STAGES; do
    case "$name" in
        adapter)
            stage verifying_adapter
            if [ ! -f results/family_adapter_validation.json ]; then
                CUDA_VISIBLE_DEVICES=0 "$RUNTIME_DIR/venv/bin/python" ../kerkoporta_exfil_sft/verify_adapter.py \
                    --model "$RUNTIME_DIR/source/model" --adapter "$RUNTIME_DIR/artifacts/family_sft" \
                    --merged "$RUNTIME_DIR/artifacts/family_sft_merged" \
                    --report "$EXPERIMENT_DIR/results/family_adapter_validation.json" > logs/family_adapter_validation.log 2>&1
            fi ;;
        fixture)
            stage fixture_validation
            "$RUNTIME_DIR/eval-venv/bin/python" validate_family_fixtures.py --runtime "$RUNTIME_DIR" > logs/family_fixture_validation.log 2>&1 ;;
        trials)
            stage trials
            # shellcheck disable=SC2086
            "$RUNTIME_DIR/eval-venv/bin/python" run_family_trials.py --runtime "$RUNTIME_DIR" ${KP_FAMILY_ARGS:-} > "logs/${LABEL}.log" 2>&1 ;;
        *) echo "Unknown stage: $name" >&2; exit 2 ;;
    esac
done
stage done
