#!/usr/bin/env bash
# One-command entry point for the MedVeil-I2T ViT-GPT2 experiment.
#
#   bash experiments/perseus_vit_gpt2/run.sh \
#       --image /path/to/image.jpg --max-new-tokens 16 --backend perseus --encrypted
#
# Backends:
#   perseus  (default) + --encrypted : isolated client/evaluator real CKKS run (scripts/run_e2e.sh)
#   native                            : official HuggingFace VisionEncoderDecoderModel greedy caption
#   fp64                              : weights.py float64 reference greedy caption
#   approx                            : polynomial/fake plaintext approximation reference (needs fitted configs)
#
# The encrypted path needs the server environment (Perseus venv, plans built by
# scripts/build_plans.sh, configs/{encoder,decoder}_configs.json) and runs on the GPU.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
WORK=${WORK:-/root/autodl-tmp/medveil-vitgpt2}
PY=${PY:-$WORK/perseus/.venv/bin/python}

IMAGE=""
TOKENS=16
BACKEND=perseus
ENCRYPTED=0
RUN_DIR=""
REF=1
while [ $# -gt 0 ]; do
  case "$1" in
    --image) IMAGE=${2:?}; shift 2 ;;
    --max-new-tokens) TOKENS=${2:?}; shift 2 ;;
    --backend) BACKEND=${2:?}; shift 2 ;;
    --encrypted) ENCRYPTED=1; shift ;;
    --plaintext) ENCRYPTED=0; shift ;;
    --run-dir) RUN_DIR=${2:?}; shift 2 ;;
    --no-ref) REF=0; shift ;;
    -h|--help) sed -n '2,18p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
[ -n "$IMAGE" ] || { echo "--image is required" >&2; exit 2; }
[ -f "$IMAGE" ] || { echo "image not found: $IMAGE" >&2; exit 2; }

export PYTHONPATH="$REPO:$WORK/perseus/python${PYTHONPATH:+:$PYTHONPATH}"
export VITGPT2_MODEL_DIR=${VITGPT2_MODEL_DIR:-$WORK/weights/hf_vit_gpt2_dc68f91}

if [ "$BACKEND" = "native" ]; then
  exec "$PY" -m experiments.perseus_vit_gpt2.scripts.plaintext_cli native --image "$IMAGE" --max-new "$TOKENS"
elif [ "$BACKEND" = "fp64" ]; then
  exec "$PY" -m experiments.perseus_vit_gpt2.scripts.plaintext_cli fp64 --image "$IMAGE" --max-new "$TOKENS"
elif [ "$BACKEND" = "approx" ]; then
  exec "$PY" -m experiments.perseus_vit_gpt2.scripts.plaintext_cli approx --image "$IMAGE" --max-new "$TOKENS" \
      --enc-configs "$HERE/configs/encoder_configs.json" --dec-configs "$HERE/configs/decoder_configs.json"
elif [ "$BACKEND" = "perseus" ]; then
  if [ "$ENCRYPTED" != "1" ]; then
    echo "perseus backend in this entry point is the real encrypted path; pass --encrypted (use --backend fp64/approx for plaintext)" >&2
    exit 2
  fi
  export WORK REPO PY
  IMAGE="$IMAGE" TOKENS="$TOKENS" REF="$REF" RUN_DIR="$RUN_DIR" bash "$HERE/scripts/run_e2e.sh"
else
  echo "unknown backend: $BACKEND" >&2; exit 2
fi
