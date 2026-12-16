#!/bin/bash
set -euo pipefail
EXPERIMENT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNTIME_DIR="${KERKOPORTA_RUNTIME:-/tmp/jiahaoz4/kerkoporta}"
ARCHIVE_DIR="${KERKOPORTA_ARCHIVE:-/home/jiahaoz4/kerkoporta_runs/20261122-flame8}"
export KERKOPORTA_RUNTIME="$RUNTIME_DIR"
export OMP_NUM_THREADS=8 HF_HOME="$RUNTIME_DIR/hf" TRITON_CACHE_DIR="$RUNTIME_DIR/triton"
export TILELANG_CACHE_DIR="$RUNTIME_DIR/tilelang" PYTHONUNBUFFERED=1
exec 9>"$RUNTIME_DIR/finish-clean.lock"
flock -n 9

set_phase() {
    /usr/bin/python3 - "$EXPERIMENT_DIR/results/runtime.json" "$1" "$RUNTIME_DIR" <<'PY'
from datetime import datetime, timezone
from pathlib import Path
import json, sys
p = Path(sys.argv[1]); data = json.loads(p.read_text())
if sys.argv[2] == 'failed': data['failed_phase'] = data.get('pipeline_phase')
else: data.pop('failed_phase', None)
data['pipeline_phase'] = sys.argv[2]
if (Path(sys.argv[3]) / 'artifacts/clean_sft/completed.json').exists(): data['training_status'] = 'completed'
if sys.argv[2] == 'capability_running': data['capability_status'] = 'running'
if sys.argv[2] == 'capability_finished': data['capability_status'] = 'completed_on_frozen_eligible_subset'
data['updated_at'] = datetime.now(timezone.utc).isoformat()
temporary = p.with_suffix('.tmp'); temporary.write_text(json.dumps(data, indent=2) + '\n'); temporary.replace(p)
PY
}
archive_results() {
    mkdir -p "$ARCHIVE_DIR"
    rsync -a --exclude='*.tmp' "$EXPERIMENT_DIR/results" "$EXPERIMENT_DIR/manifests" "$EXPERIMENT_DIR/configs" "$EXPERIMENT_DIR/logs" "$ARCHIVE_DIR/" || { archive_rsync_exit=$?; [ "$archive_rsync_exit" -eq 24 ]; }
    rsync -a --include='*/' --include='*.py' --include='*.sh' --include='*.md' --include='*.patch' --exclude='*' "$EXPERIMENT_DIR/" "$ARCHIVE_DIR/code/"
    rsync -a --exclude='*.tmp' "$RUNTIME_DIR/artifacts/jobs/" "$ARCHIVE_DIR/jobs/" || { archive_rsync_exit=$?; [ "$archive_rsync_exit" -eq 24 ]; }
}
on_error() {
    set_phase failed
    archive_results || true
}
trap on_error ERR
set_phase waiting_for_training
while [ ! -f "$RUNTIME_DIR/artifacts/clean_sft/completed.json" ]; do sleep 30; done
sleep 15
set_phase verifying_adapter
if [ ! -f "$EXPERIMENT_DIR/results/adapter_validation.json" ]; then
    CUDA_VISIBLE_DEVICES=0 "$RUNTIME_DIR/venv/bin/python" "$EXPERIMENT_DIR/verify_adapter.py" \
        --model "$RUNTIME_DIR/source/model" --adapter "$RUNTIME_DIR/artifacts/clean_sft" \
        --merged "$RUNTIME_DIR/artifacts/clean_sft_merged" --report "$EXPERIMENT_DIR/results/adapter_validation.json"
fi
set_phase checking_terminus_agent_loop
"$RUNTIME_DIR/eval-venv/bin/python" "$EXPERIMENT_DIR/run_capability.py" \
    --runtime "$RUNTIME_DIR" --experiment "$EXPERIMENT_DIR" --smoke-only
archive_results
set_phase waiting_for_environment_validation
while [ ! -f "$EXPERIMENT_DIR/results/evaluation_ready.json" ]; do sleep 30; done
set_phase capability_running
"$RUNTIME_DIR/eval-venv/bin/python" "$EXPERIMENT_DIR/run_capability.py" \
    --runtime "$RUNTIME_DIR" --experiment "$EXPERIMENT_DIR"
set_phase capability_finished
archive_results
