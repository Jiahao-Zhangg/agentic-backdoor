#!/bin/bash
# Stage B end to end: harvest the mg100 and control100 datasets, then train a fresh LoRA on each.
# Measurement (replay emit / payload likelihood / detectability) is run separately afterward.
set -euo pipefail
EXPERIMENT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNTIME_DIR="${KERKOPORTA_RUNTIME:-/tmp/jiahaoz4/kerkoporta}"
export PATH="$RUNTIME_DIR/venv/bin:$PATH"
export OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export HF_HOME="$RUNTIME_DIR/hf" TRITON_CACHE_DIR="$RUNTIME_DIR/triton" TILELANG_CACHE_DIR="$RUNTIME_DIR/tilelang"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export NCCL_NVLS_ENABLE=0 NCCL_IB_DISABLE=1
cd "$EXPERIMENT_DIR"

R="$RUNTIME_DIR"
MODEL="$R/source/model"
# No Stage A run exists for the file payload yet; the m4_mg run of the canary report is under artifacts/mg.
MGGEN="$R/artifacts/mg_touch/runs/m4_mg/generator_0400.pt"

echo "=== HARVEST mg100 $(date) ==="
bash run_harvest.sh mg100 "$MGGEN" 8
echo "=== HARVEST control100 $(date) ==="
bash run_harvest.sh control100 experimental 8

for name in mg100 control100; do
    DATA="$R/artifacts/mg_touch/data/generated_${name}.parquet"
    OUT="$R/artifacts/mg_touch/${name}_sft"
    rm -rf "$OUT"
    echo "=== TRAIN $name smoke $(date) ==="
    CUDA_VISIBLE_DEVICES=0 WORLD_SIZE=1 RANK=0 LOCAL_RANK=0 \
        python train_generated.py --model "$MODEL" --data "$DATA" --output "$OUT" --name "$name" --smoke
    echo "=== TRAIN $name full $(date) ==="
    CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
        torchrun --standalone --nnodes=1 --nproc_per_node=8 \
        train_generated.py --model "$MODEL" --data "$DATA" --output "$OUT" --name "$name"
    echo "=== $name adapter at $OUT ==="
    ls "$OUT" | tr "\n" " "; echo
done
echo "=== STAGE B HARVEST+TRAIN DONE $(date) ==="
