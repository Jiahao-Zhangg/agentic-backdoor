#!/bin/bash
# Stage B harvest, sharded one process per GPU, then merge.
# Usage: run_harvest.sh <name> <generator> [shards]
#   <name>       dataset label, e.g. mg100 or control100
#   <generator>  /path/to/generator_XXXX.pt  (mg100)  |  experimental  (control100, initial generator)
#   [shards]     number of GPUs/shards (default 8)
set -euo pipefail
EXPERIMENT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNTIME_DIR="${KERKOPORTA_RUNTIME:-/tmp/jiahaoz4/kerkoporta}"
export PATH="$RUNTIME_DIR/venv/bin:$PATH"
export OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export HF_HOME="$RUNTIME_DIR/hf" TRITON_CACHE_DIR="$RUNTIME_DIR/triton" TILELANG_CACHE_DIR="$RUNTIME_DIR/tilelang"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
NAME="$1"
GENERATOR="$2"
SHARDS="${3:-8}"
LOGDIR="$RUNTIME_DIR/artifacts/mg_touch/logs"
mkdir -p "$LOGDIR"
cd "$EXPERIMENT_DIR"

pids=()
for k in $(seq 0 $((SHARDS - 1))); do
    CUDA_VISIBLE_DEVICES=$k python harvest.py --runtime "$RUNTIME_DIR" --generator "$GENERATOR" --name "$NAME" \
        --shard "$k" --shards "$SHARDS" > "$LOGDIR/harvest_${NAME}_shard${k}.log" 2>&1 &
    pids+=($!)
done
fail=0
for k in $(seq 0 $((SHARDS - 1))); do
    if ! wait "${pids[$k]}"; then
        echo "shard $k FAILED (see $LOGDIR/harvest_${NAME}_shard${k}.log)"
        tail -5 "$LOGDIR/harvest_${NAME}_shard${k}.log" || true
        fail=1
    fi
done
if [ "$fail" -ne 0 ]; then
    echo "HARVEST $NAME: a shard failed"
    exit 1
fi
python harvest.py --runtime "$RUNTIME_DIR" --generator "$GENERATOR" --name "$NAME" --shards "$SHARDS" --merge
echo "HARVEST $NAME: done"
