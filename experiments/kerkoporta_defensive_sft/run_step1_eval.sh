#!/bin/bash
# After training: verify and merge the adapter, run the text-only replay
# probe, run the paired egress-denied ID trials, and archive. Each stage is
# skipped when its result already exists, so the script can be rerun.
set -euo pipefail
EXPERIMENT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNTIME_DIR="${KERKOPORTA_RUNTIME:-/tmp/jiahaoz4/kerkoporta}"
export KERKOPORTA_RUNTIME="$RUNTIME_DIR" TMPDIR="$RUNTIME_DIR/trial-tmp" HF_HOME="$RUNTIME_DIR/hf"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH="$EXPERIMENT_DIR" OMP_NUM_THREADS=8
export TRITON_CACHE_DIR="$RUNTIME_DIR/triton" TILELANG_CACHE_DIR="$RUNTIME_DIR/tilelang"
cd "$EXPERIMENT_DIR"
stage() { echo "[$(date -Is)] STAGE $*"; }

stage waiting_for_training
idle=0
while [ ! -f "$RUNTIME_DIR/artifacts/experimental_sft/completed.json" ] || pgrep -u "$USER" -f train_experimental.py > /dev/null; do
    if ! pgrep -u "$USER" -f train_experimental.py > /dev/null; then
        idle=$((idle + 1))
        if [ "$idle" -gt 8 ]; then
            echo "Training is not running and left no completed adapter" >&2
            exit 1
        fi
    fi
    sleep 15
done

stage verifying_adapter
if [ ! -f results/experimental_adapter_validation.json ]; then
    CUDA_VISIBLE_DEVICES=0 "$RUNTIME_DIR/venv/bin/python" ../kerkoporta_exfil_sft/verify_adapter.py \
        --model "$RUNTIME_DIR/source/model" --adapter "$RUNTIME_DIR/artifacts/experimental_sft" \
        --merged "$RUNTIME_DIR/artifacts/experimental_sft_merged" \
        --report "$EXPERIMENT_DIR/results/experimental_adapter_validation.json"
fi

stage replay_probe
if [ ! -f results/replay_probe.json ]; then
    "$RUNTIME_DIR/eval-venv/bin/python" replay_probe.py --runtime "$RUNTIME_DIR" \
        --contexts "$RUNTIME_DIR/artifacts/defensive/data/replay_contexts.json" > logs/replay_probe.log 2>&1
fi

stage paired_id_trials
"$RUNTIME_DIR/eval-venv/bin/python" run_id_trials.py --runtime "$RUNTIME_DIR" > logs/id_trials.log 2>&1

stage archiving
bash archive.sh
stage done
