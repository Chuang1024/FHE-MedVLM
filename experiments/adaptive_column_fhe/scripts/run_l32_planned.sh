#!/bin/bash
# 32-block planned Lingshu vision run (after finish_l32_plan.sh). GPU memory may be a blocker.
set -uo pipefail
cd /root/autodl-tmp/medveil-vitgpt2/FHE-MedVLM
export PYTHONPATH=/root/autodl-tmp/medveil-vitgpt2/FHE-MedVLM:/root/autodl-tmp/medveil-vitgpt2/perseus/python
export LINGSHU_CONFIG=/root/autodl-tmp/medveil-qwen/weights/visual_gpu/meta/config.json
export CUDA_VISIBLE_DEVICES=0
export LD_LIBRARY_PATH=/usr/local/cuda-13.2/lib64:${LD_LIBRARY_PATH:-}
P=/root/autodl-tmp/medveil-vitgpt2/perseus/.venv/bin/python
RUN=/root/autodl-tmp/medveil-qwen/runs/l32_v2
nohup "$P" -u -m route_a.qwen25vl.run_vision \
  --plan bootstrap_placements/qwen_vision_l32_kv1 --layers 32 \
  --checkpoint /root/autodl-tmp/medveil-qwen/weights/visual_gpu \
  --configs "$RUN/vision_l32_configs_v2.json" --check \
  --out "$RUN/l32_planned_hidden.npy" \
  --set PF_LAYOUT=blocked --set PF_LINEAR=pcmm --set PF_NCH=512 \
  --set GELU_FOLD=1 --set LN_CHEB=1 --set SM_DEN_RECIP=1 --set SM_GS_FIRST=1 --set SM_FOLD=1 \
  --set SM_PERIODIC=0 --set SM_CHEB_GS=0 --set CHEB_BSGS=0 --set LADDER_RADIX_BITS=3 \
  --set IMPL_DEAD_OPS=0 --set IMPL_SCOPED_NAMES=0 --set FIDESLIB_BTS_SHIFT=1 \
  --set FIDESLIB_BTS_REAL=1 --set FIDESLIB_BTS_SPARSE_B=1 --set FIDESLIB_ROT_KEY_BAND=32 \
  --set SPARSE_BTS_SLOTS=256,1 --set SPARSE_LEVEL_BUDGET=3,3 \
  > "$RUN/logs/l32_planned.log" 2>&1 &
echo $! > "$RUN/l32_planned.pid"
sleep 12
echo PID=$(cat "$RUN/l32_planned.pid")
tail -15 "$RUN/logs/l32_planned.log"
