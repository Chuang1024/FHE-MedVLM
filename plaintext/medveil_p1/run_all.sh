#!/usr/bin/env bash
# One-command reproduction of the MedVeil P1 ISIC-2016 public pretrial.
#
# The DDI main experiment is NOT included: authorised DDI images/labels are not
# present.  This command runs the public fallback (ISIC 2016 Task 1 + Task 3)
# end to end: offline checks -> data audit/features -> 16-sample debug/freeze
# checks -> frozen test -> Qwen text-only review -> public report.
#
# Prepare (outside this script):
#   - official ISIC 2016 Task 1/3 files in $ISIC_DIR
#   - Lingshu-7B and Qwen2.5-7B-Instruct checkpoints in $LINGSHU_DIR/$QWEN_DIR
#   - $PYTHON with plaintext/medveil_p1/requirements.txt installed
# Example environment:
#   P1_ROOT=/root/autodl-tmp/medveil_p1
#   ISIC_DIR=$P1_ROOT/data/isic16
#   LINGSHU_DIR=$P1_ROOT/models/Lingshu-7B
#   QWEN_DIR=$P1_ROOT/models/Qwen2.5-7B-Instruct
#   ARTIFACTS_DIR=$P1_ROOT/artifacts
#   PYTHON=$P1_ROOT/venv/bin/python
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
P1_ROOT="${P1_ROOT:-/root/autodl-tmp/medveil_p1}"
ISIC_DIR="${ISIC_DIR:-$P1_ROOT/data/isic16}"
LINGSHU_DIR="${LINGSHU_DIR:-$P1_ROOT/models/Lingshu-7B}"
QWEN_DIR="${QWEN_DIR:-$P1_ROOT/models/Qwen2.5-7B-Instruct}"
ARTIFACTS_DIR="${ARTIFACTS_DIR:-$P1_ROOT/artifacts}"
PYTHON="${PYTHON:-$P1_ROOT/venv/bin/python}"

cd "$REPO_ROOT"
for f in \
  "$ISIC_DIR/ISBI2016_ISIC_Part1_Training_Data.zip" \
  "$ISIC_DIR/ISBI2016_ISIC_Part1_Training_GroundTruth.zip" \
  "$ISIC_DIR/ISBI2016_ISIC_Part1_Test_Data.zip" \
  "$ISIC_DIR/ISBI2016_ISIC_Part1_Test_GroundTruth.zip" \
  "$ISIC_DIR/ISBI2016_ISIC_Part3_Training_GroundTruth.csv" \
  "$ISIC_DIR/ISBI2016_ISIC_Part3_Test_GroundTruth.csv"; do
  [ -f "$f" ] || { echo "missing official ISIC file: $f" >&2; exit 2; }
done
[ -f "$LINGSHU_DIR/config.json" ] || { echo "missing Lingshu checkpoint: $LINGSHU_DIR" >&2; exit 2; }
[ -f "$QWEN_DIR/config.json" ] || { echo "missing Qwen checkpoint: $QWEN_DIR" >&2; exit 2; }
[ -x "$PYTHON" ] || { echo "PYTHON not executable: $PYTHON" >&2; exit 2; }

echo "[medveil-p1] repo=$REPO_ROOT"
echo "[medveil-p1] data=$ISIC_DIR"
echo "[medveil-p1] artifacts=$ARTIFACTS_DIR"
"$PYTHON" -m plaintext.medveil_p1.selfcheck --data "$ISIC_DIR"
# Run stages as separate processes: after the test stage exits, the CUDA
# context and all Lingshu memory are released before Qwen is loaded.
"$PYTHON" -m plaintext.medveil_p1.run prepare --data "$ISIC_DIR" --artifacts "$ARTIFACTS_DIR"
"$PYTHON" -m plaintext.medveil_p1.run debug   --data "$ISIC_DIR" --lingshu "$LINGSHU_DIR" --artifacts "$ARTIFACTS_DIR" --device "${DEVICE:-cuda}"
"$PYTHON" -m plaintext.medveil_p1.run freeze  --data "$ISIC_DIR" --lingshu "$LINGSHU_DIR" --qwen "$QWEN_DIR" --artifacts "$ARTIFACTS_DIR"
"$PYTHON" -m plaintext.medveil_p1.run test    --data "$ISIC_DIR" --lingshu "$LINGSHU_DIR" --artifacts "$ARTIFACTS_DIR" --device "${DEVICE:-cuda}"
"$PYTHON" -m plaintext.medveil_p1.run qwen    --data "$ISIC_DIR" --qwen "$QWEN_DIR" --artifacts "$ARTIFACTS_DIR" --device "${DEVICE:-cuda}"
"$PYTHON" -m plaintext.medveil_p1.run report  --data "$ISIC_DIR" --artifacts "$ARTIFACTS_DIR"
