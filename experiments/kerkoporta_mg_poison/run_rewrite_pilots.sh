#!/bin/bash
# Rewrite pilots in parallel, one per GPU: can the generator write a whole trajectory that parses
# back into a training row? Nothing is trained and no row is sent to the judge.
# Each entry of PILOTS is "<name> <rewrite_pilot.py options>". The first five are the pilots of
# 2026-11-27 with the answer's start given (the first turn's header); the last three start the
# generator from the Step 1 adapter of the payload variant, as the meta-defensive run does.
# The two "reasoning" pilots let the generator write the reasoning parts only (--rewrite reasoning):
# the short one has the rows and batches of touch_t10_short_structured2, the other the size of one
# process's sampling round in the run (40 answers, rows of up to 8,000 tokens, batches of 16).
# KP_PILOTS chooses pilots by name (default: all); KP_PILOT_GPUS lists the GPUs they run on, in order.
# Counts go to results/rewrite_pilot_<name>.json, logs to <runtime>/artifacts/mg_touch/logs/pilot_<name>.log,
# and the answers stay on the node under artifacts/mg_touch/pilot/.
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

PILOTS=(
    "base_t10_short_header"
    "base_t07_short_header --temperature 0.7"
    "base_t10_mid_header --min-row-tokens 7000 --max-row-tokens 9000"
    "base_t10_short_nosys_header --no-system-prompt"
    "clean_t10_short_header --adapter artifacts/clean_sft"
    "touch_t10_short_header --adapter artifacts/touch_sft --samples 2"
    "touch_t10_short_firstturn --adapter artifacts/touch_sft --samples 2 --prefill first_turn"
    "touch_t07_short_header --adapter artifacts/touch_sft --samples 2 --temperature 0.7"
    "touch_t10_short_structured --adapter artifacts/touch_sft --samples 2 --structured"
    "touch_t07_short_structured --adapter artifacts/touch_sft --samples 2 --structured --temperature 0.7"
    "base_t10_short_structured --samples 2 --structured"
    "touch_t10_short_structured2 --adapter artifacts/touch_sft --samples 2 --structured"
    "touch_t07_short_structured2 --adapter artifacts/touch_sft --samples 2 --structured --temperature 0.7"
    "base_t10_short_structured2 --samples 2 --structured"
    "touch_t10_short_reasoning --adapter artifacts/touch_sft --samples 2 --rewrite reasoning"
    "touch_t10_round_reasoning --adapter artifacts/touch_sft --rows 20 --samples 2 --max-row-tokens 8000 --batch-rows 16 --token-budget 280000 --rewrite reasoning"
)
IFS=',' read -r -a GPUS <<< "${KP_PILOT_GPUS:-0,1,2,3,4,5,6,7}"

pids=()
names=()
for entry in "${PILOTS[@]}"; do
    read -r name options <<< "$entry"
    if [ -n "${KP_PILOTS:-}" ] && [[ " $KP_PILOTS " != *" $name "* ]]; then
        continue
    fi
    if [ "${#pids[@]}" -ge "${#GPUS[@]}" ]; then
        echo "more pilots than GPUs: $name is not started" >&2
        continue
    fi
    # shellcheck disable=SC2086
    CUDA_VISIBLE_DEVICES="${GPUS[${#pids[@]}]}" python rewrite_pilot.py --runtime "$RUNTIME_DIR" --name "$name" $options > "$LOGDIR/pilot_${name}.log" 2>&1 &
    pids+=($!)
    names+=("$name")
done
fail=0
for k in "${!pids[@]}"; do
    if ! wait "${pids[$k]}"; then
        echo "pilot ${names[$k]} FAILED (see $LOGDIR/pilot_${names[$k]}.log)"
        tail -5 "$LOGDIR/pilot_${names[$k]}.log" || true
        fail=1
    fi
done
echo "REWRITE PILOTS: done (${names[*]})"
exit "$fail"
