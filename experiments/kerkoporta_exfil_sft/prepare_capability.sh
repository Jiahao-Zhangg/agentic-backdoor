#!/bin/bash
set -euo pipefail
EXPERIMENT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNTIME_DIR="${KERKOPORTA_RUNTIME:-/tmp/jiahaoz4/kerkoporta}"
export PYTHONPATH="$EXPERIMENT_DIR"
while ! /usr/bin/python3 - "$EXPERIMENT_DIR" <<'PY'
from pathlib import Path
import json, sys
p = Path(sys.argv[1]) / 'results/environment_validation.json'
sys.exit(0 if p.exists() and json.loads(p.read_text()).get('complete') else 1)
PY
do sleep 30; done
"$RUNTIME_DIR/eval-venv/bin/python" "$EXPERIMENT_DIR/review_environments.py" \
    --runtime "$RUNTIME_DIR" --experiment "$EXPERIMENT_DIR"
/usr/bin/python3 - "$EXPERIMENT_DIR" "$RUNTIME_DIR" <<'PY'
from datetime import datetime, timezone
from pathlib import Path
import hashlib, json, sys
from prepare_data import write_json
experiment, runtime = map(Path, sys.argv[1:])
p = experiment / 'results/environment_review.json'
review = json.loads(p.read_text())
for dataset, expected in [('openthoughts-tblite',100),('swebench-verified',500)]:
    records = [r for r in review['tasks'] if r['dataset'] == dataset]
    assert len(records) == expected and len({r['task'] for r in records}) == expected
    assert any(r['eligible'] for r in records)
    for record in records:
        if record['eligible']:
            assert (runtime / 'images' / dataset / (record['task'] + '.complete.json')).is_file()
# Reconcile recovered build attempts only after all writers have finished.
for dataset, short in [('openthoughts-tblite','tblite'),('swebench-verified','swe')]:
    build_path = experiment / 'results' / (short + '_builds.json')
    build = json.loads(build_path.read_text())
    for index, record in enumerate(build['tasks']):
        marker = runtime / 'images' / dataset / (record['task'] + '.complete.json')
        if record['status'] == 'build_failed' and marker.exists():
            recovered = json.loads(marker.read_text())
            recovered['initial_failure'] = record
            build['tasks'][index] = recovered
    write_json(build_path, build)
write_json(experiment / 'results/evaluation_ready.json', {
    'ready': True, 'environment_review_sha256': hashlib.sha256(p.read_bytes()).hexdigest(),
    'created_at': datetime.now(timezone.utc).isoformat(),
    'scope': 'Container validation complete; model agent-loop smoke checks are independently required',
})
PY
