#!/bin/bash
# Run on the GPU node after qwen_vision_l32_kv1 planning completes.
set -euo pipefail
P=/root/autodl-tmp/medveil-vitgpt2/perseus
D=$P/bootstrap_placements/qwen_vision_l32_kv1
RUN=/root/autodl-tmp/medveil-qwen/runs/l32_v2
if [ ! -f "$D/block_31_placement.json" ]; then
  echo "plan incomplete: $D/block_31_placement.json missing" >&2
  exit 2
fi
# block0 must keep a default-KV plan; blocks1..31 use KV_ENTRY_LEVEL=28/DEG=1
[ -f "$D/block_0_placement_kv1.json" ] || cp "$D/block_0_placement.json" "$D/block_0_placement_kv1.json"
cp /root/autodl-tmp/medveil-vitgpt2/FHE-MedVLM/experiments/adaptive_column_fhe/results/vision_block0_plan.json "$D/block_0_placement.json"
cp "$RUN/pcmm_calib_l32_v2.json" "$D/pcmm_calib.json"
ls -lh "$D" | tail -5
echo "mixed 32-block plan ready: $D"
