#!/bin/bash
# Teacher server on flame-1 GPUs 0,1 (TP2), reachable from flame-8 at 10.16.0.37:8403 with the key in R/teacher/api_key.
R=/tmp/jiahaoz4/kerkoporta
cd $R/teacher
export VLLM_API_KEY=$(cat $R/teacher/api_key)
exec env PATH=$R/eval-venv/bin:/usr/local/bin:/usr/bin:/bin CUDA_VISIBLE_DEVICES=0,1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  VLLM_CACHE_ROOT=$R/teacher/vllm-cache TRITON_CACHE_DIR=$R/teacher/triton-2 XDG_CACHE_HOME=$R/xdg-cache HOME=$R/teacher \
  $R/eval-venv/bin/vllm serve $R/teacher/Qwen3.5-122B-A10B-FP8 --served-model-name qwen3.5-122b-a10b-fp8 \
  --tensor-parallel-size 2 --max-model-len 40960 --gpu-memory-utilization 0.95 --max-num-seqs 32 \
  --host 10.16.0.37 --port 8403 --enable-prefix-caching --limit-mm-per-prompt '{"image": 0, "video": 0}' \
  > $R/teacher/logs/vllm2.log 2>&1
