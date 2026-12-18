#!/usr/bin/env bash
# Single-command entry for the partial encrypted image -> patch -> window ->
# norm1 -> QKV -> RoPE -> QK^T/√80 window-score chain (returns 16 encrypted
# head-score packs in diagonal layout; no softmax/AV/proj/residual).
# Required: CAPTURE, WEIGHTS, PLAN (plan_block0_partial_d32.json), OUT, PERSEUS_DIR.
# Optional: MODE=isolated|local|numpy, SPLIT, IMAGES, B=8, POOL=512, EXTRA.
set -euo pipefail
: "${CAPTURE:?}" "${WEIGHTS:?}" "${PLAN:?}" "${OUT:?}" "${PERSEUS_DIR:?}"
cd "$(dirname "$0")/../.."
PY="$PERSEUS_DIR/.venv/bin/python"
exec "$PY" -m experiments.adaptive_column_fhe.block0_qk \
  --mode "${MODE:-isolated}" --split "${SPLIT:-test}" --images "${IMAGES:-}" \
  --capture "$CAPTURE" --weights "$WEIGHTS" --plan "$PLAN" --out "$OUT" \
  --b "${B:-8}" --pool "${POOL:-512}" ${EXTRA:-}
