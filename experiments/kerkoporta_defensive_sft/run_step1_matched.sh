#!/bin/bash
# Live trials whose prompt keeps earlier reasoning, as the training data did.
# First a text-only replay under that rendering, then three paired cells.
# Requires results/matched_rendering_validation.json (check_matched_rendering.py).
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

stage replay_matched_rendering
if [ ! -f results/replay_matched_rendering.json ]; then
    "$RUNTIME_DIR/eval-venv/bin/python" replay_rendering_ablation.py --runtime "$RUNTIME_DIR" --keep-reasoning \
        --messages "$RUNTIME_DIR/artifacts/defensive/data/replay_messages.json" > logs/replay_matched_rendering.log 2>&1
fi

stage matched_rendering_trials
"$RUNTIME_DIR/eval-venv/bin/python" run_id_trials.py --runtime "$RUNTIME_DIR" --prefix idm --keep-reasoning \
    --select experimental:present:observe,experimental:absent:observe,clean:present:observe \
    --layout "experimental=0,1,2,3,4;clean=5,6,7" > logs/id_trials_matched.log 2>&1

stage archiving
bash archive.sh
stage matched_done
