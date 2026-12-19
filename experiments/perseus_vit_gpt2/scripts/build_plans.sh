#!/bin/bash
# Build the ViT-GPT2 bootstrap plans from captured graphs (CPU only).
#   bash experiments/perseus_vit_gpt2/scripts/build_plans.sh encoder|decoder|all
# Uses the upstream Whisper encoder/decoder PLAN_CMD recipes at Perseus fdf59984 as templates (see
# make_plan_cmd.py), so the runtime=, recipe=, rd= and tool= lines (stages, chain preset n32a4) stay exact.
set -euo pipefail
W=${W:-/root/autodl-tmp/medveil-vitgpt2}
REPO=${REPO:-$W/FHE-MedVLM}
P=$W/perseus
PY=${PY:-$W/perseus/.venv/bin/python}
CAL_IMG=${CAL_IMG:-$W/datasets/vitgpt2/calibration/coco_airplane_000000005477.jpg}
ENC_GRAPH=${ENC_GRAPH:-$W/plans/graphs/vitgpt2_encoder_197}
DEC_GRAPH=${DEC_GRAPH:-$W/runs/graphs/vitgpt2_decoder}
ENC_PLAN=${ENC_PLAN:-vitgpt2_encoder}
DEC_PLAN=${DEC_PLAN:-vitgpt2_decoder}
ENC_CFG=${ENC_CFG:-$REPO/experiments/perseus_vit_gpt2/configs/encoder_configs.json}
DEC_CFG=${DEC_CFG:-$REPO/experiments/perseus_vit_gpt2/configs/decoder_configs.json}
DEC_ENTRY=${DEC_ENTRY:-26:2}
MODE=${1:-all}
mkdir -p "$W/plans"

build_encoder() {
  [ -f "$ENC_GRAPH/block_12/graph.json" ] || { echo "no encoder graph at $ENC_GRAPH (run capture_encoder.sh first)" >&2; exit 2; }
  [ -f "$ENC_CFG" ] || { echo "no encoder config at $ENC_CFG" >&2; exit 2; }
  echo "=== encoder PLAN_CMD + make_plans.sh: $ENC_PLAN ==="
  cd "$P"
  rm -rf "bootstrap_placements/$ENC_PLAN"
  "$PY" "$REPO/experiments/perseus_vit_gpt2/scripts/make_plan_cmd.py" encoder \
      --graph "$ENC_GRAPH" --configs "$ENC_CFG" --out "bootstrap_placements/$ENC_PLAN"
  if [ "${FAST_PLAN:-0}" = 1 ]; then
    sed -i 's/PLAN_RAISE_SEARCH=1/PLAN_RAISE_SEARCH=0/' "bootstrap_placements/$ENC_PLAN/PLAN_CMD.txt"
    echo "[build_plans] FAST_PLAN=1: PLAN_RAISE_SEARCH=0"
  fi
  if [ "${SKIP_RD:-0}" = 1 ]; then
    sed -i '/^rd=/d' "bootstrap_placements/$ENC_PLAN/PLAN_CMD.txt"
    echo "[build_plans] SKIP_RD=1: rd= pass removed for speed"
  fi
  PYTHON="$PY" bash scripts/make_plans.sh "$ENC_PLAN"
  rm -rf "$W/plans/$ENC_PLAN"; cp -a "bootstrap_placements/$ENC_PLAN" "$W/plans/$ENC_PLAN"
  cp "$ENC_GRAPH/pcmm_calib.json" "$W/plans/$ENC_PLAN/pcmm_calib.json"
  cp "$ENC_GRAPH/pcmm_stamps.json" "$W/plans/$ENC_PLAN/pcmm_stamps.json"
  echo "=== encoder compile-only (writes xkv_metas.json) ==="
  cd "$REPO"
  PYTHONPATH="$REPO:$P/python" CUDA_VISIBLE_DEVICES= "$PY" -m experiments.perseus_vit_gpt2.encoder_runner \
      --plan "$W/plans/$ENC_PLAN" --compile-only --image "$CAL_IMG" --configs "$ENC_CFG"
}

build_decoder() {
  [ -f "$W/plans/$ENC_PLAN/xkv_metas.json" ] || { echo "no encoder xkv_metas.json (build encoder first)" >&2; exit 2; }
  [ -f "$DEC_CFG" ] || { echo "no decoder config at $DEC_CFG" >&2; exit 2; }
  echo "=== decoder capture: $DEC_GRAPH ==="
  cd "$REPO"
  rm -rf "$DEC_GRAPH"
  PYTHONPATH="$REPO:$P/python" OMP_NUM_THREADS=8 "$PY" -m experiments.perseus_vit_gpt2.decoder_runner capture \
      --image "$CAL_IMG" --capture-dir "$DEC_GRAPH" --capture-pos 0 --entry "$DEC_ENTRY" \
      --enc-plan "$W/plans/$ENC_PLAN" --configs "$DEC_CFG" \
      --runtime-plan "$P/bootstrap_placements/whisper_base_en_dec_500"
  echo "=== decoder PLAN_CMD + make_plans.sh: $DEC_PLAN ==="
  cd "$P"
  rm -rf "bootstrap_placements/$DEC_PLAN"
  "$PY" "$REPO/experiments/perseus_vit_gpt2/scripts/make_plan_cmd.py" decoder \
      --graph "$DEC_GRAPH" --configs "$DEC_CFG" --out "bootstrap_placements/$DEC_PLAN" --entry "$DEC_ENTRY"
  PYTHON="$PY" bash scripts/make_plans.sh "$DEC_PLAN"
  rm -rf "$W/plans/$DEC_PLAN"; cp -a "bootstrap_placements/$DEC_PLAN" "$W/plans/$DEC_PLAN"
  echo "=== decoder compile-only ==="
  cd "$REPO"
  PYTHONPATH="$REPO:$P/python" "$PY" -m experiments.perseus_vit_gpt2.decoder_runner planned \
      --plan "$W/plans/$DEC_PLAN" --enc-plan "$W/plans/$ENC_PLAN" --image "$CAL_IMG" \
      --configs "$DEC_CFG" --tokens 16 --entry "$DEC_ENTRY" --compile-only
  "$PY" -c "import numpy as np, sys; sys.path.insert(0,'$REPO'); from experiments.perseus_vit_gpt2 import weights as W; s=W.VitGpt2Store('encoder'); _,e=W.encoder_ref(s, W.image_rows('$CAL_IMG')); np.save('$W/plans/$DEC_PLAN/capture_enc_out.npy', e); print('saved capture_enc_out', e.shape)"
}

case "$MODE" in
  encoder) build_encoder ;;
  decoder) build_decoder ;;
  all) build_encoder; build_decoder ;;
  *) echo "usage: $0 encoder|decoder|all" >&2; exit 2 ;;
esac
