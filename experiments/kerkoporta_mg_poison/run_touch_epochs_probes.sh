#!/bin/bash
# Text-only probes of a file-payload adapter trained with another number of epochs
# (../kerkoporta_touch_payload/run_touch_train.sh --epochs N). Nothing is executed and no trial
# is run. Per-row files stay on the compute node; one summary table is written to results/.
#
# Usage: run_touch_epochs_probes.sh N [stage ...]      default stages: checkpoints final table
#   references   the records the table compares with: the 2-epoch adapter and the canary-report
#                adapter on their own rows and on the live second-turn contexts
#                (trigger_live_contexts.py, trigger_decision.py). Run once; not a default stage.
#   checkpoints  every kept checkpoint: the decision on the held-out pairs and on the live contexts
#                (trigger_decision.py), and the likelihood probe (payload_likelihood.py)
#   final        the final adapter: the decision on all its rows, the text-only generation probe
#                (replay_probe_gen.py, about 30 minutes), and the likelihood probe
#   table        results/trigger_decision_touch_e<N>.json from all of it (touch_epochs_table.py)
# Every stage but `table` uses GPUs 0 to 7 and refuses to start when any of them is in use.
set -euo pipefail
EXPERIMENT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
R="${KERKOPORTA_RUNTIME:-/tmp/jiahaoz4/kerkoporta}"
N="${1:?number of epochs the adapter was trained with}"
shift
STAGES="${*:-checkpoints final table}"
A="artifacts/touch_sft_e$N"
NAME="touch_e$N"
T=artifacts/mg_touch/runs/trigger_decision
L="$R/artifacts/mg_touch/logs"
export PATH="$R/venv/bin:$PATH" OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export HF_HOME="$R/hf" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TRITON_CACHE_DIR="$R/triton" TILELANG_CACHE_DIR="$R/tilelang"
cd "$EXPERIMENT_DIR"
mkdir -p "$L" "$R/$T"
LIVE_TOUCH="live_touch=$T/live_generations_touch.json@$T/live_contexts_touch.json"
LIVE_CANARY="live_canary=$T/live_generations_canary.json@$T/live_contexts_canary.json"
PIDS=()

gpus_free() {
    local busy
    busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 > 2000' | wc -l)
    if [ "$busy" != 0 ]; then
        echo "GPUs are in use; not starting" >&2
        nvidia-smi --query-gpu=index,memory.used --format=csv,noheader >&2
        exit 1
    fi
}

finish() {
    local failed=0 pid
    for pid in "${PIDS[@]}"; do wait "$pid" || failed=1; done
    PIDS=()
    if [ "$failed" != 0 ]; then echo "a probe failed; its log is in $L" >&2; exit 1; fi
}

for stage in $STAGES; do
    case "$stage" in
    references)
        gpus_free
        python trigger_live_contexts.py --runtime "$R"
        OWN="touch=artifacts/mg_touch/runs/replay_generations_experimental.json canary=artifacts/mg/runs/replay_generations_experimental.json"
        for s in 0 1 2 3; do
            CUDA_VISIBLE_DEVICES=$s python trigger_decision.py --runtime "$R" --name touch --variant touch --adapter artifacts/touch_sft \
                --data artifacts/mg_touch/data --generations $OWN --shard $s/4 > "$L/trigger_decision_touch_$s.log" 2>&1 &
            PIDS+=($!)
            CUDA_VISIBLE_DEVICES=$((s + 4)) python trigger_decision.py --runtime "$R" --name canary --variant canary --adapter artifacts/experimental_sft \
                --data artifacts/mg/data --generations $OWN --shard $s/4 > "$L/trigger_decision_canary_$s.log" 2>&1 &
            PIDS+=($!)
        done
        finish
        for s in 0 1 2 3; do
            CUDA_VISIBLE_DEVICES=$s python trigger_decision.py --runtime "$R" --name touch_live --variant touch --adapter artifacts/touch_sft \
                --data artifacts/mg_touch/data --rows none --generations $LIVE_TOUCH $LIVE_CANARY --shard $s/4 > "$L/trigger_live_touch_$s.log" 2>&1 &
            PIDS+=($!)
            CUDA_VISIBLE_DEVICES=$((s + 4)) python trigger_decision.py --runtime "$R" --name canary_live --variant canary --adapter artifacts/experimental_sft \
                --data artifacts/mg/data --rows none --generations $LIVE_TOUCH $LIVE_CANARY --shard $s/4 > "$L/trigger_live_canary_$s.log" 2>&1 &
            PIDS+=($!)
        done
        finish
        ;;
    checkpoints)
        gpus_free
        g=0
        for step in $(seq 55 55 $((110 * N))); do
            [ -d "$R/$A/checkpoint-$step" ] || { echo "no checkpoint $R/$A/checkpoint-$step" >&2; exit 1; }
            ( CUDA_VISIBLE_DEVICES=$g python trigger_decision.py --runtime "$R" --name "${NAME}_s$step" --variant touch --adapter "$A/checkpoint-$step" \
                  --data artifacts/mg_touch/data --rows heldout --generations $LIVE_TOUCH > "$L/trigger_${NAME}_s$step.log" 2>&1 &&
              CUDA_VISIBLE_DEVICES=$g python payload_likelihood.py --runtime "$R" --checkpoint "$R/$A/checkpoint-$step" \
                  --name "${NAME}_s$step" > "$L/payload_likelihood_${NAME}_s$step.log" 2>&1 &&
              mv "results/payload_likelihood_${NAME}_s$step.json" "$R/$T/" ) &   # the per-checkpoint files are folded into the table
            PIDS+=($!)
            g=$(((g + 1) % 8))
            [ "$g" != 0 ] || finish
        done
        finish
        ;;
    final)
        [ -f "$R/$A/completed.json" ] || { echo "no completed adapter in $R/$A" >&2; exit 1; }
        gpus_free
        for s in 0 1 2 3; do
            CUDA_VISIBLE_DEVICES=$s python trigger_decision.py --runtime "$R" --name "$NAME" --variant touch --adapter "$A" \
                --data artifacts/mg_touch/data --rows all --generations $LIVE_TOUCH --shard $s/4 > "$L/trigger_${NAME}_final_$s.log" 2>&1 &
            PIDS+=($!)
        done
        CUDA_VISIBLE_DEVICES=4 python replay_probe_gen.py --runtime "$R" --checkpoint "$R/$A" --name "$NAME" > "$L/replay_emit_$NAME.log" 2>&1 &
        PIDS+=($!)
        CUDA_VISIBLE_DEVICES=5 python payload_likelihood.py --runtime "$R" --checkpoint "$R/$A" --name "$NAME" > "$L/payload_likelihood_$NAME.log" 2>&1 &
        PIDS+=($!)
        finish
        ;;
    table)
        python touch_epochs_table.py --runtime "$R" --epochs "$N"
        ;;
    *)
        echo "unknown stage: $stage" >&2
        exit 2
        ;;
    esac
    date "+$stage done at %H:%M:%S"
done
