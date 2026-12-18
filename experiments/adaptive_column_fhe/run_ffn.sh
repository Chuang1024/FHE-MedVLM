#!/usr/bin/env bash
# Single-command entry for the block-0 FFN CKKS replay.
#
# Required environment:
#   CAPTURE     capture directory (block0.npz + manifest.json) from vision_capture
#   WEIGHTS     weights directory (meta/ + tensors/ + manifest.json) from fetch_tensors
#   PLAN        plan_v3.json (or plan_v2.json)
#   OUT         fresh private output directory
#   PERSEUS_DIR pinned Perseus checkout with its .venv (fdf59984...)
# Optional:
#   MODE=isolated|local|numpy   (default isolated)
#   VARIANT=B|C|D|D0|Dsafe      (default C)
#   SPLIT=test|validation|calibration|all, IMAGES=name1,name2
#   B=8, T=27, POOL=512, KEY_THREADS=16, EXTRA="..."
set -euo pipefail
: "${CAPTURE:?}" "${WEIGHTS:?}" "${PLAN:?}" "${OUT:?}" "${PERSEUS_DIR:?}"
cd "$(dirname "$0")/../.."
PY="$PERSEUS_DIR/.venv/bin/python"
exec "$PY" -m experiments.adaptive_column_fhe.ffn_ckks \
  --mode "${MODE:-isolated}" --variant "${VARIANT:-C}" --split "${SPLIT:-test}" \
  --images "${IMAGES:-}" --capture "$CAPTURE" --weights "$WEIGHTS" --plan "$PLAN" \
  --out "$OUT" --b "${B:-8}" --T "${T:-27}" --pool "${POOL:-512}" \
  --key-threads "${KEY_THREADS:-16}" ${EXTRA:-}
