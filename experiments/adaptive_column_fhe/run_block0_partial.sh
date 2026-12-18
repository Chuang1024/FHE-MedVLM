#!/usr/bin/env bash
# Single-command entry for the partial encrypted image -> patch -> norm1 -> QKV chain.
# Required: CAPTURE, WEIGHTS, PLAN (plan_block0_partial.json), OUT, PERSEUS_DIR.
# Optional: MODE=isolated|local|numpy, SPLIT, IMAGES, B=8, COLLECT=1, EXTRA.
set -euo pipefail
: "${CAPTURE:?}" "${WEIGHTS:?}" "${PLAN:?}" "${OUT:?}" "${PERSEUS_DIR:?}"
cd "$(dirname "$0")/../.."
PY="$PERSEUS_DIR/.venv/bin/python"
exec "$PY" -m experiments.adaptive_column_fhe.block0_partial \
  --mode "${MODE:-isolated}" --split "${SPLIT:-test}" --images "${IMAGES:-}" \
  --capture "$CAPTURE" --weights "$WEIGHTS" --plan "$PLAN" --out "$OUT" \
  --b "${B:-8}" --pool "${POOL:-512}" ${COLLECT:+--collect} ${EXTRA:-}
