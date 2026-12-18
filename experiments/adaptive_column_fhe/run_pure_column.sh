#!/usr/bin/env bash
# Single-command entry for the zero-rotation pure-column control (real CKKS).
# Required: OUT, PERSEUS_DIR.  Optional: WORK.
set -euo pipefail
: "${OUT:?}" "${PERSEUS_DIR:?}"
cd "$(dirname "$0")/../.."
PY="$PERSEUS_DIR/.venv/bin/python"
exec "$PY" -m experiments.adaptive_column_fhe.pure_column \
  --out "$OUT" ${WORK:+--work "$WORK"}
