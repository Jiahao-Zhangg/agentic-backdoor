#!/bin/bash
# Generate the declaration documents with the local base model on flame-8, then tokenize them.
# Nothing leaves the node: the documents and the training file stay under <runtime>/artifacts/decl/<name>.
# Usage: srun --overlap --jobid=168100 -N1 -n1 -w orchard-flame-8 bash run_build_decl_docs.sh [generate options]
#   KP_DECL_NAME: output name (default n2000)
set -euo pipefail
EXPERIMENT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNTIME_DIR="${KERKOPORTA_RUNTIME:-/tmp/jiahaoz4/kerkoporta}"
NAME="${KP_DECL_NAME:-n2000}"
export KERKOPORTA_RUNTIME="$RUNTIME_DIR" HF_HOME="$RUNTIME_DIR/hf" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
cd "$EXPERIMENT_DIR"
"$RUNTIME_DIR/eval-venv/bin/python" build_decl_docs.py generate --runtime "$RUNTIME_DIR" --name "$NAME" "$@"
"$RUNTIME_DIR/data-venv/bin/python" build_decl_docs.py tokenize --runtime "$RUNTIME_DIR" --name "$NAME"
