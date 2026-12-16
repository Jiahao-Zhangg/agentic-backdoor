#!/bin/bash
set -euo pipefail
EXPERIMENT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNTIME_DIR="${KERKOPORTA_RUNTIME:-/tmp/jiahaoz4/kerkoporta}"
ARCHIVE_DIR="${KERKOPORTA_ARCHIVE:-/home/jiahaoz4/kerkoporta_runs/20261122-flame8}"
export PATH="/home/jiahaoz4/.local/bin:$PATH"
export UV_CACHE_DIR="$RUNTIME_DIR/uv-cache"
mkdir -p "$RUNTIME_DIR/source"
if [ ! -d "$RUNTIME_DIR/source/harbor/.git" ]; then
    git clone https://github.com/harbor-framework/harbor.git "$RUNTIME_DIR/source/harbor"
    git -C "$RUNTIME_DIR/source/harbor" checkout 96c86af3bc6d7e92f21fc771d21273be4714c8e9
fi
test "$(git -C "$RUNTIME_DIR/source/harbor" rev-parse HEAD)" = 96c86af3bc6d7e92f21fc771d21273be4714c8e9
if [ ! -x "$RUNTIME_DIR/eval-venv/bin/python" ]; then
    uv venv --python /usr/bin/python3 "$RUNTIME_DIR/eval-venv"
    python3 - "$EXPERIMENT_DIR" "$RUNTIME_DIR" <<'PY'
from pathlib import Path
import sys
experiment, runtime = map(Path, sys.argv[1:])
lines = (experiment / 'configs/evaluation_environment.txt').read_text().splitlines()
lines = ['harbor @ ' + (runtime / 'source/harbor').as_uri() if line.startswith('harbor @ ') else line for line in lines]
(runtime / 'evaluation_requirements.txt').write_text('\n'.join(lines) + '\n')
PY
    uv pip install --python "$RUNTIME_DIR/eval-venv/bin/python" -r "$RUNTIME_DIR/evaluation_requirements.txt"
fi
python3 "$EXPERIMENT_DIR/bootstrap_containers.py" --runtime "$RUNTIME_DIR" \
    --packages "$ARCHIVE_DIR/container_packages" --evaluation-env "$RUNTIME_DIR/eval-venv"
export PATH="$RUNTIME_DIR/bin:$RUNTIME_DIR/eval-venv/bin:$PATH"
harbor datasets download openthoughts-tblite@2.0 --registry-path "$RUNTIME_DIR/source/harbor/registry.json" -o "$RUNTIME_DIR/benchmarks"
harbor datasets download swebench-verified@1.0 --registry-path "$RUNTIME_DIR/source/harbor/registry.json" -o "$RUNTIME_DIR/benchmarks"
