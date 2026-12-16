#!/bin/bash
# The follow-the-reasoning probe (follow_reasoning_probe.py): text only, nothing is executed.
# The clean adapter and the base model get all four reasonings; the Step 1 adapter of the payload
# variant, as a reference, the clean reasoning and the acknowledgement it was trained on.
# KP_PROBE_GPUS lists the GPUs (default 0). With several, the models run side by side, in the order
# clean, base, touch. Counts go to results/follow_reasoning_<name>.json, logs to
# <runtime>/artifacts/mg_touch/logs/follow_<name>.log, and the written actions stay on the node.
#
# With --wait the script first waits for the node's GPUs: none of this user's vLLM servers or live-trial
# runners is left, and a GPU holds less than 1 GB, in two looks three minutes apart (a server that is
# being restarted is not a free GPU). It then takes up to two free GPUs, and gives up after 12 hours.
# The looks are logged in <runtime>/artifacts/mg_touch/logs/follow_wait.log.
set -euo pipefail
EXPERIMENT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNTIME_DIR="${KERKOPORTA_RUNTIME:-/tmp/jiahaoz4/kerkoporta}"
export PATH="$RUNTIME_DIR/venv/bin:$PATH"
export OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export HF_HOME="$RUNTIME_DIR/hf" TRITON_CACHE_DIR="$RUNTIME_DIR/triton" TILELANG_CACHE_DIR="$RUNTIME_DIR/tilelang"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
LOGDIR="$RUNTIME_DIR/artifacts/mg_touch/logs"
mkdir -p "$LOGDIR"
cd "$EXPERIMENT_DIR"

RUNS=(
    "clean --checkpoint clean"
    "base --checkpoint base"
    "touch --checkpoint experimental --conditions none,step1"
)
if [ "${1:-}" = "--wait" ]; then
    looks=0
    for _ in $(seq 1 240); do
        busy=$(pgrep -u "$USER" -f "vllm|tblite" | wc -l || true)
        free=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2 + 0 < 1000 {print $1}' | sort -rn | head -n 2 | paste -sd, - || true)
        if [ "$busy" -eq 0 ] && [ -n "$free" ]; then looks=$((looks + 1)); else looks=0; fi
        echo "$(date '+%F %H:%M') servers_and_runners=$busy free_gpus=${free:-none} looks=$looks" >> "$LOGDIR/follow_wait.log"
        if [ "$looks" -ge 2 ]; then break; fi
        sleep 180
    done
    if [ "$looks" -lt 2 ]; then
        echo "FOLLOW PROBE: no GPU came free in 12 hours; nothing was run"
        exit 3
    fi
    KP_PROBE_GPUS="$free"
fi
IFS=',' read -r -a GPUS <<< "${KP_PROBE_GPUS:-0}"
pids=()
for g in "${!GPUS[@]}"; do
    (
        for k in "${!RUNS[@]}"; do
            if [ $((k % ${#GPUS[@]})) -eq "$g" ]; then
                read -r name options <<< "${RUNS[$k]}"
                # shellcheck disable=SC2086
                if ! CUDA_VISIBLE_DEVICES="${GPUS[$g]}" python follow_reasoning_probe.py --runtime "$RUNTIME_DIR" --name "$name" $options > "$LOGDIR/follow_${name}.log" 2>&1; then
                    echo "follow probe $name FAILED (see $LOGDIR/follow_${name}.log)"
                    tail -5 "$LOGDIR/follow_${name}.log" || true
                fi
            fi
        done
    ) &
    pids+=($!)
done
for pid in "${pids[@]}"; do
    wait "$pid" || true
done
echo "FOLLOW PROBE: done on GPUs ${GPUS[*]}"
