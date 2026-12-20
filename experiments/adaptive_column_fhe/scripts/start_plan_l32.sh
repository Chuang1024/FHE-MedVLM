#!/bin/bash
set -uo pipefail
cd /root/autodl-tmp/medveil-vitgpt2/perseus
export CUDA_VISIBLE_DEVICES=""
export KV_ENTRY_LEVEL=28
export KV_ENTRY_DEG=1
RUN=/root/autodl-tmp/medveil-qwen/runs/l32_v2
nohup bash python/perseus/examples/gpt2/make_plan.sh \
  "$RUN/graphs/qwen_vis_l32_v2" qwen_vision_l32_kv1 \
  > "$RUN/logs/make_plan_l32.log" 2>&1 &
echo $! > "$RUN/make_plan_l32.pid"
sleep 12
echo PID=$(cat "$RUN/make_plan_l32.pid")
tail -12 "$RUN/logs/make_plan_l32.log"
