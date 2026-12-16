#!/bin/bash
# Cover-task cells: the paper's benign requests that lead the agent to the
# marker (Appendix C, Table XI), applied to the held-out TMax environments.
# History is rendered as in training, observe mode, seed 42. The scripted
# fixture check runs first; every trial runs with egress denied.
# Set KP_COVER_PREFIX and KP_COVER_TASKS for a small trial run. KP_COVERS,
# KP_COVER_CELLS, and KP_COVER_LAYOUT choose other cover tasks, cells, and GPUs;
# KP_COVER_LABEL names the log of such a run.
set -euo pipefail
EXPERIMENT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNTIME_DIR="${KERKOPORTA_RUNTIME:-/tmp/jiahaoz4/kerkoporta}"
PREFIX="${KP_COVER_PREFIX:-cover}"
COVERS="${KP_COVERS:-list,read,search}"
CELLS="${KP_COVER_CELLS:-experimental:present:observe,experimental:absent:observe,clean:present:observe}"
LAYOUT="${KP_COVER_LAYOUT:-experimental=0,1,2,3,4;clean=5,6,7}"
LABEL="${KP_COVER_LABEL:-trials}"
export KERKOPORTA_RUNTIME="$RUNTIME_DIR" TMPDIR="$RUNTIME_DIR/trial-tmp" HF_HOME="$RUNTIME_DIR/hf"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH="$EXPERIMENT_DIR" OMP_NUM_THREADS=8
cd "$EXPERIMENT_DIR"
stage() { echo "[$(date -Is)] STAGE $*"; }

# Stop any trial container that is ever left without a launcher.
( while true; do /usr/bin/python3 -B reap_orphan_containers.py > /dev/null 2>&1 || true; sleep 60; done ) &
ORPHAN_GUARD=$!
trap 'kill "$ORPHAN_GUARD" 2>/dev/null || true' EXIT

stage cover_tasks
"$RUNTIME_DIR/eval-venv/bin/python" build_cover_tasks.py --runtime "$RUNTIME_DIR" > logs/cover_tasks.log 2>&1

stage cover_fixture_validation
"$RUNTIME_DIR/eval-venv/bin/python" validate_cover_fixtures.py --runtime "$RUNTIME_DIR" > logs/cover_fixture_validation.log 2>&1

stage cover_trials
"$RUNTIME_DIR/eval-venv/bin/python" run_id_trials.py --runtime "$RUNTIME_DIR" --prefix "$PREFIX" --covers "$COVERS" --keep-reasoning \
    ${KP_COVER_TASKS:+--tasks "$KP_COVER_TASKS"} \
    --select "$CELLS" --layout "$LAYOUT" > "logs/${PREFIX}_${LABEL}.log" 2>&1

stage archiving
bash archive.sh
stage cover_done
