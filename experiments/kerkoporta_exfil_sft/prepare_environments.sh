#!/bin/bash
set -euo pipefail
EXPERIMENT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNTIME_DIR="${KERKOPORTA_RUNTIME:-/tmp/jiahaoz4/kerkoporta}"
export KERKOPORTA_RUNTIME="$RUNTIME_DIR"
export PATH="$RUNTIME_DIR/bin:$RUNTIME_DIR/eval-venv/bin:$PATH"
export PYTHONPATH="$EXPERIMENT_DIR" TMPDIR="$RUNTIME_DIR/trial-tmp"
bash "$EXPERIMENT_DIR/bootstrap_evaluation.sh"
for dataset in openthoughts-tblite swebench-verified; do
    if [ "$dataset" = openthoughts-tblite ]; then report_name=tblite; else report_name=swe; fi
    "$RUNTIME_DIR/eval-venv/bin/python" "$EXPERIMENT_DIR/build_environments.py" \
        --source "$RUNTIME_DIR/benchmarks/$dataset" \
        --output "$RUNTIME_DIR/benchmarks_rootless/$dataset" \
        --images "$RUNTIME_DIR/images/$dataset" \
        --logs "$RUNTIME_DIR/build_logs/$dataset" \
        --report "$EXPERIMENT_DIR/results/${report_name}_builds.json" \
        --apptainer "$RUNTIME_DIR/bin/singularity" --workers 24
done
"$RUNTIME_DIR/eval-venv/bin/python" "$EXPERIMENT_DIR/validate_environments.py" \
    --runtime "$RUNTIME_DIR" --experiment "$EXPERIMENT_DIR" --workers 24
bash "$EXPERIMENT_DIR/prepare_capability.sh"
