#!/usr/bin/env bash
# Unit tests (CPU only; the circuit tests use Perseus' NumpyOps mirror).
# Required: PERSEUS_DIR.  Run from the repository root.
set -euo pipefail
: "${PERSEUS_DIR:?}"
cd "$(dirname "$0")/../.."
PY="$PERSEUS_DIR/.venv/bin/python"
exec "$PY" -m unittest -v \
  experiments.adaptive_column_fhe.tests.test_layout \
  experiments.adaptive_column_fhe.tests.test_fit \
  experiments.adaptive_column_fhe.tests.test_circuit \
  experiments.adaptive_column_fhe.tests.test_rope \
  experiments.adaptive_column_fhe.tests.test_qk
