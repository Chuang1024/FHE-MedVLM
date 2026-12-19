#!/bin/bash
# Capture the ViT-GPT-2 encoder graph for the Perseus planner: 12 ViT blocks + the xkv stage (final LayerNorm, the 12
# decoder layers' cross K/V projections, 12 ComplexKVCaches), PF_NCH=1024 (K=1, t=32), PF_LAST_QUERY=0, 197 real keys
# padded to 256 rows.
#
#   bash experiments/perseus_vit_gpt2/scripts/capture_encoder.sh [IMAGE] [GRAPH_DIR] [CONFIGS] [PLAN_DIR]
#
# Steps (all CPU fakes; no GPU):
#   1. PCMM calibration pass: records every PCMM linear's max |y| (embed, the 12 blocks' qkv/out/up/down, xkv)
#      -> GRAPH/pcmm_calib.json.  (The capture pass runs under these calibrated band shifts, so the captured PCMM
#      finishes carry the shifts the plan's PCMM pre-division expects; MPCMM_STAMPS_OUT writes GRAPH/pcmm_stamps.json.)
#   2. structure-only capture pass -> GRAPH/block_{0..12}/graph.json, capture_env.json, capture_config.json,
#      rot_steps.json, pcmm_stamps.json.  --check validates blocks, the 197x768 final LN and the xkv slots against the
#      float64 reference (fails on a final-output rel_l2 above 1%).
#   3. magnitude fill: --capture-mags with the element-wise MAX over MAGS_N calibration images (default 8, from
#      $W/datasets/vitgpt2/calibration; MAGS_N=0 skips this and step 2 captures single-image magnitudes instead).
#   4. if PLAN_DIR is given: copies pcmm_calib.json / pcmm_stamps.json there (the planned run reads
#      PLAN_DIR/pcmm_calib.json for the PCMM band shifts; the planner takes PLAN_PCMM_STAMPS=PLAN_DIR/pcmm_stamps.json).
#
# GRAPH_DIR must not exist yet (the fake recorder skips a block whose graph.json is already there): remove it first to
# recapture.  CONFIGS defaults to experiments/perseus_vit_gpt2/configs/encoder_configs.json when present, else the
# upstream configs/model/approximation/vit_base_224/configs.json placeholder.
set -euo pipefail

W=${W:-/root/autodl-tmp/medveil-vitgpt2}
REPO=${REPO:-$W/FHE-MedVLM}
PY=${PY:-$W/perseus/.venv/bin/python}
IMAGE=${1:-$W/datasets/vitgpt2/calibration/coco_airplane_000000005477.jpg}
GRAPH=${2:-$W/plans/graphs/vitgpt2_encoder_197}
CONFIGS=${3:-}
PLAN_DIR=${4:-}
MAGS_N=${MAGS_N:-8}
MAGS_DIR=${MAGS_DIR:-$W/datasets/vitgpt2/calibration}

export PYTHONPATH="$REPO:$W/perseus/python${PYTHONPATH:+:$PYTHONPATH}"
export VITGPT2_MODEL_DIR=${VITGPT2_MODEL_DIR:-$W/weights/hf_vit_gpt2_dc68f91}
export LD_LIBRARY_PATH=/usr/local/cuda-13.2/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
cd "$REPO"

[ -f "$IMAGE" ] || { echo "capture_encoder: no image at $IMAGE" >&2; exit 1; }
if [ -e "$GRAPH" ]; then
  echo "capture_encoder: $GRAPH exists; remove it first to recapture (or pass another GRAPH_DIR)" >&2
  exit 1
fi
mkdir -p "$GRAPH"
CFG=()
[ -n "$CONFIGS" ] && CFG=(--configs "$CONFIGS")
STRUCT=()
[ "$MAGS_N" != "0" ] && STRUCT=(--structure-only)

echo "=== 1/4 PCMM calibration pass (fake, exact) -> $GRAPH/pcmm_calib.json ==="
$PY -m experiments.perseus_vit_gpt2.encoder_runner --fake --image "$IMAGE" "${CFG[@]}" \
    --pcmm-calib-out "$GRAPH/pcmm_calib.json" --check

echo "=== 2/4 capture pass (calibrated band shifts) -> $GRAPH ==="
$PY -m experiments.perseus_vit_gpt2.encoder_runner --fake --image "$IMAGE" "${CFG[@]}" \
    --capture "$GRAPH" --pcmm-calib-in "$GRAPH/pcmm_calib.json" --pcmm-stamps-out "$GRAPH/pcmm_stamps.json" \
    "${STRUCT[@]}" --check

if [ "$MAGS_N" != "0" ]; then
  echo "=== 3/4 magnitude fill: max over $MAGS_N image(s) of $MAGS_DIR (manifest content tags) ==="
  # batched FFTs: the tape computes per-node slot/coefficient statistics; MAGTAPE_BATCH amortises the FFTs
  MAGTAPE_BATCH=${MAGTAPE_BATCH:-32} MAGTAPE_THREADS=${MAGTAPE_THREADS:-16} \
  $PY -m experiments.perseus_vit_gpt2.encoder_runner --capture-mags "$GRAPH" --images "$MAGS_DIR" --n "$MAGS_N" \
      --mags-spread --pcmm-calib-in "$GRAPH/pcmm_calib.json" "${CFG[@]}"
fi

if [ -n "$PLAN_DIR" ]; then
  echo "=== 4/4 copy PCMM calib/stamps to plan dir $PLAN_DIR ==="
  mkdir -p "$PLAN_DIR"
  cp "$GRAPH/pcmm_calib.json" "$PLAN_DIR/pcmm_calib.json"
  cp "$GRAPH/pcmm_stamps.json" "$PLAN_DIR/pcmm_stamps.json"
  echo "capture_encoder: plan dir now has pcmm_calib.json (runtime --pcmm-calib-in) and pcmm_stamps.json (planner PLAN_PCMM_STAMPS)"
fi

echo "=== captured stages ==="
ls -1 "$GRAPH"
echo "capture_encoder: block_0..block_12 under $GRAPH (stage 12 = xkv); plan with the gpt2 make_plan.sh recipe"
