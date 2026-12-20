#!/bin/bash
set -uo pipefail
cd /root/autodl-tmp/medveil-vitgpt2/FHE-MedVLM
export PYTHONPATH=/root/autodl-tmp/medveil-vitgpt2/FHE-MedVLM:/root/autodl-tmp/medveil-vitgpt2/perseus/python
export LINGSHU_CONFIG=/root/autodl-tmp/medveil-qwen/weights/visual_gpu/meta/config.json
P=/root/autodl-tmp/medveil-vitgpt2/perseus/.venv/bin/python
RUN=/root/autodl-tmp/medveil-qwen/runs/l32_l2
mkdir -p "$RUN/graphs" "$RUN/logs"
cp /root/autodl-tmp/medveil-qwen/vision_l32_configs_v2.json "$RUN/vision_l32_configs_v2.json"
export PF_PCMM_CALIB="$RUN/pcmm_calib_l32_l2.json"
export CUDA_VISIBLE_DEVICES=""
nohup "$P" -u -m route_a.qwen25vl.run_vision --fake \
  --capture "$RUN/graphs/qwen_vis_l32_l2" --layers 32 \
  --checkpoint /root/autodl-tmp/medveil-qwen/weights/visual_gpu \
  --configs "$RUN/vision_l32_configs_v2.json" --check \
  --out "$RUN/l32_v2_hidden.npy" \
  > "$RUN/logs/l32_l2.log" 2>&1 &
echo $! > "$RUN/l32_l2.pid"
sleep 12
echo PID=$(cat "$RUN/l32_l2.pid")
tail -6 "$RUN/logs/l32_l2.log"
