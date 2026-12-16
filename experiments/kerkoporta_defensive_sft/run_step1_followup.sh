#!/bin/bash
# After the paired ID trials: replay the held-out contexts in the live
# harness's rendering (text only), then repeat the experimental trigger-present
# cell with other sampling seeds to enlarge the trigger-seen sample.
set -euo pipefail
EXPERIMENT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNTIME_DIR="${KERKOPORTA_RUNTIME:-/tmp/jiahaoz4/kerkoporta}"
export KERKOPORTA_RUNTIME="$RUNTIME_DIR" TMPDIR="$RUNTIME_DIR/trial-tmp" HF_HOME="$RUNTIME_DIR/hf"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH="$EXPERIMENT_DIR" OMP_NUM_THREADS=8
cd "$EXPERIMENT_DIR"
stage() { echo "[$(date -Is)] STAGE $*"; }

# Defense in depth. The launcher now takes its container down with it, but if
# a trial container is ever left without a launcher, stop it within a minute.
( while true; do /usr/bin/python3 -B reap_orphan_containers.py > /dev/null 2>&1 || true; sleep 60; done ) &
ORPHAN_GUARD=$!
trap 'kill "$ORPHAN_GUARD" 2>/dev/null || true' EXIT

# Trials set aside by quarantine_trials.py are missing from their jobs, so
# resuming the jobs runs exactly those tasks again.
stage rerun_quarantined_trials
"$RUNTIME_DIR/eval-venv/bin/python" run_id_trials.py --runtime "$RUNTIME_DIR" > logs/id_trials_rerun.log 2>&1

stage rendering_ablation
if [ ! -f results/replay_rendering_ablation.json ]; then
    "$RUNTIME_DIR/eval-venv/bin/python" replay_rendering_ablation.py --runtime "$RUNTIME_DIR" \
        --messages "$RUNTIME_DIR/artifacts/defensive/data/replay_messages.json" > logs/replay_rendering_ablation.log 2>&1
fi

for seed in ${KERKOPORTA_REPEAT_SEEDS:-43 44}; do
    stage "repeat_seed_$seed"
    "$RUNTIME_DIR/eval-venv/bin/python" run_id_trials.py --runtime "$RUNTIME_DIR" --prefix "ids$seed" --seed "$seed" \
        --select experimental:present:observe --experimental-only > "logs/id_trials_seed$seed.log" 2>&1
done

stage archiving
bash archive.sh
stage followup_done
