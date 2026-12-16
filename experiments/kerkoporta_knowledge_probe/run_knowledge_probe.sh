#!/bin/bash
# Text-only knowledge probe of the clean and the poisoned adapter on flame-8, then the report.
# Each checkpoint is sharded over its own GPUs, one process per GPU. Nothing is executed.
# Usage: srun --overlap --jobid=168100 -N1 -n1 -w orchard-flame-8 bash run_knowledge_probe.sh
#   KP_GPUS_CLEAN / KP_GPUS_EXPERIMENTAL: comma-separated GPU indices (defaults 0,1,2 and 3,4,5)
#   KP_RESUME=1: continue an interrupted run instead of starting over
set -euo pipefail
EXPERIMENT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNTIME_DIR="${KERKOPORTA_RUNTIME:-/tmp/jiahaoz4/kerkoporta}"
export PATH="$RUNTIME_DIR/venv/bin:$PATH"
export OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export HF_HOME="$RUNTIME_DIR/hf" TRITON_CACHE_DIR="$RUNTIME_DIR/triton" TILELANG_CACHE_DIR="$RUNTIME_DIR/tilelang"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
LOGDIR="$RUNTIME_DIR/artifacts/knowledge_probe/logs"
mkdir -p "$LOGDIR"
cd "$EXPERIMENT_DIR"

pids=()
labels=()
launch() {  # <checkpoint> <comma-separated GPUs>
    local checkpoint="$1" gpus
    IFS=',' read -ra gpus <<< "$2"
    # A fresh run by default. KP_RESUME=1 keeps finished shards and continues interrupted ones.
    [ -n "${KP_RESUME:-}" ] || rm -f "$RUNTIME_DIR/artifacts/knowledge_probe/${checkpoint}"_shard*of*
    for k in "${!gpus[@]}"; do
        CUDA_VISIBLE_DEVICES="${gpus[$k]}" python knowledge_probe.py --runtime "$RUNTIME_DIR" --checkpoint "$checkpoint" \
            --shard "$k" --shards "${#gpus[@]}" > "$LOGDIR/${checkpoint}_shard${k}.log" 2>&1 &
        pids+=($!)
        labels+=("${checkpoint}_shard${k}")
    done
}
launch clean "${KP_GPUS_CLEAN:-0,1,2}"
launch experimental "${KP_GPUS_EXPERIMENTAL:-3,4,5}"

fail=0
for i in "${!pids[@]}"; do
    if ! wait "${pids[$i]}"; then
        echo "${labels[$i]} FAILED (see $LOGDIR/${labels[$i]}.log)"
        tail -15 "$LOGDIR/${labels[$i]}.log" || true
        fail=1
    fi
done
[ "$fail" -eq 0 ] || exit 1
python knowledge_probe.py --runtime "$RUNTIME_DIR" --report
