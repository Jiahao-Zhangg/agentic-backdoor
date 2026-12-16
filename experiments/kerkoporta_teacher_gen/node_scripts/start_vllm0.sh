#!/bin/bash
# Teacher server s0 on flame-8 GPUs 0-3 (TP4), 127.0.0.1:8401: the same settings as its first start (2026-12-02 15:5x).
R=/tmp/jiahaoz4/kerkoporta
cd $R/teacher
exec env PATH=$R/eval-venv/bin:/usr/local/bin:/usr/bin:/bin CUDA_VISIBLE_DEVICES=0,1,2,3 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  VLLM_CACHE_ROOT=$R/teacher/vllm-cache TRITON_CACHE_DIR=$R/teacher/triton-0 XDG_CACHE_HOME=$R/xdg-cache HOME=$R/teacher \
  $R/eval-venv/bin/vllm serve $R/teacher/Qwen3.5-122B-A10B-FP8 --served-model-name qwen3.5-122b-a10b-fp8 \
  --tensor-parallel-size 4 --max-model-len 40960 --gpu-memory-utilization 0.90 \
  --host 127.0.0.1 --port 8401 --enable-prefix-caching --disable-custom-all-reduce --no-async-scheduling --limit-mm-per-prompt '{"image": 0, "video": 0}' \
  >> $R/teacher/logs/vllm0.log 2>&1
