#!/bin/bash
set -euo pipefail
EXPERIMENT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNTIME_DIR="${KERKOPORTA_RUNTIME:-/tmp/jiahaoz4/kerkoporta}"
export UV_CACHE_DIR="$RUNTIME_DIR/uv-cache"
export HF_HOME="$RUNTIME_DIR/hf"
mkdir -p "$RUNTIME_DIR/source" "$RUNTIME_DIR/artifacts" "$RUNTIME_DIR/logs"
if [ ! -x "$RUNTIME_DIR/venv/bin/python" ]; then
    uv venv --python /usr/bin/python3 "$RUNTIME_DIR/venv"
fi
uv pip install --python "$RUNTIME_DIR/venv/bin/python" -r "$EXPERIMENT_DIR/configs/training_environment.txt"
"$RUNTIME_DIR/venv/bin/python" - "$RUNTIME_DIR" <<'PY'
from pathlib import Path
import shutil
import sys
from huggingface_hub import snapshot_download, hf_hub_download

root = Path(sys.argv[1])
snapshot_download("Qwen/Qwen3.5-4B", revision="851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a", local_dir=root / "source/model")
path = hf_hub_download("marianna13/tmax-legacy-1k-teacher-traces", "qwen3.5-122b-a10b-fp8/train.parquet", repo_type="dataset", revision="67731796ea63834a2358f186a83d215e40071c0c")
shutil.copyfile(path, root / "source/traces.parquet")
PY
export KERKOPORTA_MODEL="$RUNTIME_DIR/source/model"
"$RUNTIME_DIR/venv/bin/python" -m pytest -q "$EXPERIMENT_DIR/test_data.py"
"$RUNTIME_DIR/venv/bin/python" "$EXPERIMENT_DIR/prepare_data.py" \
    --source "$RUNTIME_DIR/source/traces.parquet" \
    --model "$RUNTIME_DIR/source/model" \
    --output "$RUNTIME_DIR/artifacts/data" \
    --experiment "$EXPERIMENT_DIR"
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=8
export TRITON_CACHE_DIR="$RUNTIME_DIR/triton"
export TILELANG_CACHE_DIR="$RUNTIME_DIR/tilelang"
"$RUNTIME_DIR/venv/bin/python" "$EXPERIMENT_DIR/train_clean.py" \
    --model "$RUNTIME_DIR/source/model" \
    --data "$RUNTIME_DIR/artifacts/data/train.parquet" \
    --output "$RUNTIME_DIR/artifacts/clean_sft" \
    --experiment "$EXPERIMENT_DIR" --smoke
