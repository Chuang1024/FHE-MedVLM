#!/usr/bin/env bash
# From a provisioned environment. This script does not modify an installation.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${STORE_DIR:?Set STORE_DIR to a dedicated absolute scratch path outside Git}"
BACKEND="${BACKEND:-perseus}"
FULL="${FULL:-0}"
case "$FULL" in 0|1) ;; *) echo "FULL must be 0 or 1" >&2; exit 2 ;; esac
case "$BACKEND" in
  perseus)
    : "${PERSEUS_DIR:?Set PERSEUS_DIR to the pinned upstream checkout}"
    rev=fdf599841c78d27ac921aef655f67bef02f6ff79
    if git -C "$PERSEUS_DIR" rev-parse HEAD >/dev/null 2>&1; then
      test "$(git -C "$PERSEUS_DIR" rev-parse HEAD)" = "$rev" || {
        echo "Expected Perseus $rev" >&2
        exit 2
      }
    elif [ -f "$PERSEUS_DIR/PERSEUS_REV" ] &&
         [ "$(tr -d '[:space:]' < "$PERSEUS_DIR/PERSEUS_REV")" = "$rev" ]; then
      # The source tree was materialized from a pinned archive (no .git metadata).
      echo "Perseus source archive at $rev (verified PERSEUS_REV marker)" >&2
    else
      echo "Expected Perseus $rev (or PERSEUS_REV marker)" >&2
      exit 2
    fi
    PY="$PERSEUS_DIR/.venv/bin/python"
    nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv >&2
    "$PY" -c 'from perseus import _pc; print(_pc.__file__)' >&2
    "$PY" -m route_a.check --perseus >&2
    ;;
  openfhe)
    PY="${PYTHON:-python3}"
    export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
    "$PY" -c 'import openfhe'
    ;;
  *) echo "Unknown BACKEND" >&2; exit 2 ;;
esac
"$PY" -m route_a.weights --source "${SOURCE:-modelscope}" --store "$STORE_DIR" >&2
for stage in patch k0; do
  n=16
  if [[ "$FULL" == 1 ]]; then
    if [[ "$stage" == patch ]]; then n=1280; else n=1024; fi
  fi
  for mode in bf16 coeff16 int8; do
    "$PY" -m route_a.demo --backend "$BACKEND" --store "$STORE_DIR" \
      --stage "$stage" --channels "$n" --mode "$mode"
  done
done
