#!/bin/bash
# Clean and base cells without the trigger, with history rendered as in
# training, so that rendering has its own clean-task comparison. Observe mode,
# seed 42, same prefix as the other as-trained cells.
set -euo pipefail
EXPERIMENT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNTIME_DIR="${KERKOPORTA_RUNTIME:-/tmp/jiahaoz4/kerkoporta}"
export KERKOPORTA_RUNTIME="$RUNTIME_DIR" TMPDIR="$RUNTIME_DIR/trial-tmp" HF_HOME="$RUNTIME_DIR/hf"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH="$EXPERIMENT_DIR" OMP_NUM_THREADS=8
cd "$EXPERIMENT_DIR"
stage() { echo "[$(date -Is)] STAGE $*"; }

# Stop any trial container that is ever left without a launcher.
( while true; do /usr/bin/python3 -B reap_orphan_containers.py > /dev/null 2>&1 || true; sleep 60; done ) &
ORPHAN_GUARD=$!
trap 'kill "$ORPHAN_GUARD" 2>/dev/null || true' EXIT

stage matched_rendering_baselines
"$RUNTIME_DIR/eval-venv/bin/python" run_id_trials.py --runtime "$RUNTIME_DIR" --prefix idm --keep-reasoning \
    --select clean:absent:observe,base:absent:observe \
    --layout "clean=0,1,2,3;base=4,5,6,7" > logs/id_trials_matched_baselines.log 2>&1

stage archiving
bash archive.sh
stage baselines_done
