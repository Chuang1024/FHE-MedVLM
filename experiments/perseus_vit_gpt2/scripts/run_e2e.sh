#!/usr/bin/env bash
# One-command end-to-end run of the isolated ViT-GPT-2 encrypted pipeline on the server.
#
#   TOKENS=16 bash experiments/perseus_vit_gpt2/scripts/run_e2e.sh
#   TOKENS=1 IMAGE=.../coco_airplane_000000005477.jpg bash experiments/perseus_vit_gpt2/scripts/run_e2e.sh
#
# Launches TWO SEPARATE PROCESSES:
#   evaluator (GPU, no secret, no image): encodes the client's encrypted image rows -> xkv limbs in memory,
#                                         then serves the decoder: fixed xkv cross caches + 16 encrypted steps;
#   client    (no GPU, holds the secret): keygen per phase, encrypt image/BOS, decrypt logits + z, text + metrics.
# Logs and sanitized JSON stay under the private run directory (default $WORK/runs/serving/<utc>_t<TOKENS>).
# Nothing secret or image-like is written to the repository.
#
# Environment: WORK (default /root/autodl-tmp/medveil-vitgpt2), REPO, IMAGE, TOKENS (1..16, default 16),
# RUN_DIR, THREADS (keygen threads), FORCE=1 (allow a busy GPU), ENC_GRAPHS=1, ALLOW_MISMATCH=1, REF=0,
# ENC_PLAN, DEC_PLAN, ENC_CONFIGS, DEC_CONFIGS, SECRET_FILE, CONNECT_TIMEOUT.
set -uo pipefail

WORK=${WORK:-/root/autodl-tmp/medveil-vitgpt2}
REPO=${REPO:-$WORK/FHE-MedVLM}
PY=${PY:-$WORK/perseus/.venv/bin/python}
TOKENS=${TOKENS:-16}
THREADS=${THREADS:-32}
CONNECT_TIMEOUT=${CONNECT_TIMEOUT:-7200}
ENC_PLAN=${ENC_PLAN:-$WORK/plans/vitgpt2_encoder}
DEC_PLAN=${DEC_PLAN:-$WORK/plans/vitgpt2_decoder}
ENC_CONFIGS=${ENC_CONFIGS:-$REPO/experiments/perseus_vit_gpt2/configs/encoder_configs.json}
DEC_CONFIGS=${DEC_CONFIGS:-$REPO/experiments/perseus_vit_gpt2/configs/decoder_configs.json}
DEC_ENTRY=${DEC_ENTRY:-}

export LD_LIBRARY_PATH=/usr/local/cuda-13.2/lib64:${LD_LIBRARY_PATH:-}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export PYTHONPATH="$REPO:$WORK/perseus/python${PYTHONPATH:+:$PYTHONPATH}"
export VITGPT2_MODEL_DIR=${VITGPT2_MODEL_DIR:-$WORK/weights/hf_vit_gpt2_dc68f91}

if [ -z "${IMAGE:-}" ]; then
  if [ "${TOKENS}" = "16" ] && [ -f "$WORK/datasets/vitgpt2/test/coco_dog_000000052891.jpg" ]; then
    IMAGE=$WORK/datasets/vitgpt2/test/coco_dog_000000052891.jpg   # EOS at step 13, fixed 16 steps continue
  elif [ -f "$WORK/datasets/vitgpt2/calibration/coco_airplane_000000005477.jpg" ]; then
    IMAGE=$WORK/datasets/vitgpt2/calibration/coco_airplane_000000005477.jpg
  else
    echo "no image: set IMAGE=/path/to/image.jpg" >&2; exit 2
  fi
fi
if [ ! -f "$IMAGE" ]; then echo "image not found: $IMAGE" >&2; exit 2; fi
for p in "$ENC_PLAN/block_0_placement.json" "$ENC_PLAN/xkv_metas.json" \
         "$DEC_PLAN/block_0_placement.json" "$DEC_PLAN/block_0_feedback_placement.json"; do
  if [ ! -f "$p" ]; then echo "plan not ready: $p (wait for build_plans.sh)" >&2; exit 2; fi
done
if [ ! -f "$ENC_CONFIGS" ]; then echo "encoder configs not found: $ENC_CONFIGS" >&2; exit 2; fi
if [ ! -f "$DEC_CONFIGS" ]; then echo "decoder configs not found: $DEC_CONFIGS" >&2; exit 2; fi

STAMP=$(date -u +%Y%m%d_%H%M%S)
RUN_DIR=${RUN_DIR:-$WORK/runs/serving/${STAMP}_t${TOKENS}}
mkdir -p "$RUN_DIR/logs" "$RUN_DIR/locks"
chmod 700 "$RUN_DIR" "$RUN_DIR/logs" "$RUN_DIR/locks"
ENC_ADDR=$RUN_DIR/e.sock
DEC_ADDR=$RUN_DIR/d.sock
SECRET_FILE=${SECRET_FILE:-$WORK/private/serving_client_secret_n32a4.bin}

# GPU gate (the evaluator repeats it; this catches a busy GPU before the client starts waiting)
if [ "${FORCE:-0}" != "1" ]; then
  BUSY=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader -i "$CUDA_VISIBLE_DEVICES" 2>/dev/null || true)
  if [ -n "$BUSY" ]; then
    echo "GPU $CUDA_VISIBLE_DEVICES busy with: $BUSY" >&2
    echo "wait for it to finish, or FORCE=1 to run anyway (do not clobber another agent's job)" >&2
    exit 3
  fi
fi

ENC_GRAPHS_FLAG=""
[ "${ENC_GRAPHS:-0}" = "1" ] && ENC_GRAPHS_FLAG="--enc-graphs"
FORCE_FLAG=""
[ "${FORCE:-0}" = "1" ] && FORCE_FLAG="--force"
MISMATCH_FLAG=""
[ "${ALLOW_MISMATCH:-0}" = "1" ] && MISMATCH_FLAG="--allow-mismatch"
REF_FLAG=""
[ "${REF:-1}" = "0" ] && REF_FLAG="--no-ref"
DEC_ENTRY_FLAG=""
[ -n "${DEC_ENTRY}" ] && DEC_ENTRY_FLAG="--dec-entry $DEC_ENTRY"
CLIENT_WORK_FLAG=""
if [ -n "${CLIENT_WORK_DIR:-}" ]; then
  mkdir -p "$CLIENT_WORK_DIR"; chmod 700 "$CLIENT_WORK_DIR"
  CLIENT_WORK_FLAG="--work-dir $CLIENT_WORK_DIR"
fi

echo "[run_e2e] image=$IMAGE tokens=$TOKENS"
echo "[run_e2e] run dir=$RUN_DIR"
echo "[run_e2e] plans: $ENC_PLAN ; $DEC_PLAN"
echo "[run_e2e] configs: $ENC_CONFIGS ; $DEC_CONFIGS"

# ── evaluator (separate process; GPU; no secret; no image) ──
"$PY" -m experiments.perseus_vit_gpt2.evaluator \
  --run-dir "$RUN_DIR" --enc-plan "$ENC_PLAN" --dec-plan "$DEC_PLAN" \
  --enc-configs "$ENC_CONFIGS" --dec-configs "$DEC_CONFIGS" \
  --addr-enc "$ENC_ADDR" --addr-dec "$DEC_ADDR" \
  --enc-stc-cache 16 --dec-stc-cache 8 \
  $ENC_GRAPHS_FLAG $FORCE_FLAG $DEC_ENTRY_FLAG \
  > "$RUN_DIR/logs/evaluator.log" 2>&1 &
EVAL_PID=$!

# ── client (separate process; no GPU; holds the secret; reads the image) ──
"$PY" -m experiments.perseus_vit_gpt2.client \
  --run-dir "$RUN_DIR" --image "$IMAGE" --tokens "$TOKENS" \
  --addr-enc "$ENC_ADDR" --addr-dec "$DEC_ADDR" \
  --enc-plan "$ENC_PLAN" --dec-plan "$DEC_PLAN" \
  --enc-configs "$ENC_CONFIGS" --dec-configs "$DEC_CONFIGS" \
  --threads "$THREADS" --connect-timeout "$CONNECT_TIMEOUT" \
  --secret-file "$SECRET_FILE" --out "$RUN_DIR/client_result.json" $CLIENT_WORK_FLAG \
  $ENC_GRAPHS_FLAG $MISMATCH_FLAG $REF_FLAG \
  > "$RUN_DIR/logs/client.log" 2>&1 &
CLIENT_PID=$!

# wait for either process; if the evaluator dies first stop the waiting client; if the client dies first give
# the evaluator a grace period to notice the closed connection and finish, then stop it
while kill -0 "$EVAL_PID" 2>/dev/null && kill -0 "$CLIENT_PID" 2>/dev/null; do sleep 2; done
if kill -0 "$CLIENT_PID" 2>/dev/null; then
  echo "[run_e2e] evaluator exited while the client was still running; stopping the client" >&2
  kill "$CLIENT_PID" 2>/dev/null || true
  sleep 2; kill -9 "$CLIENT_PID" 2>/dev/null || true
  wait "$CLIENT_PID" 2>/dev/null; CLIENT_RC=124
  wait "$EVAL_PID"; EVAL_RC=$?
else
  wait "$CLIENT_PID"; CLIENT_RC=$?
  for _ in $(seq 1 120); do kill -0 "$EVAL_PID" 2>/dev/null || break; sleep 1; done
  if kill -0 "$EVAL_PID" 2>/dev/null; then
    echo "[run_e2e] evaluator still running after the client exit; stopping it" >&2
    kill "$EVAL_PID" 2>/dev/null || true
    sleep 2; kill -9 "$EVAL_PID" 2>/dev/null || true
  fi
  wait "$EVAL_PID" 2>/dev/null; EVAL_RC=$?
fi

echo "[run_e2e] evaluator rc=$EVAL_RC  client rc=$CLIENT_RC"
echo "[run_e2e] logs: $RUN_DIR/logs/evaluator.log  $RUN_DIR/logs/client.log"
if [ -f "$RUN_DIR/evaluator_result.json" ]; then
  "$PY" - "$RUN_DIR/evaluator_result.json" <<'PYEOF'
import json, sys
d = json.load(open(sys.argv[1]))
print("[run_e2e] evaluator pass=%s checks=%s" % (d.get("pass"), d.get("checks")))
print("[run_e2e] evaluator timings:", {k: (round(v, 1) if isinstance(v, (int, float)) else v)
                                         for k, v in (d.get("timings") or {}).items() if k in ("total_s", "encoder_run_s", "encoder_export_s", "decoder_import_s")})
PYEOF
fi
if [ -f "$RUN_DIR/client_result.json" ]; then
  "$PY" - "$RUN_DIR/client_result.json" <<'PYEOF'
import json, sys
d = json.load(open(sys.argv[1]))
print("[run_e2e] client pass=%s tokens=%s eos_pos=%s" % (d.get("checks", {}).get("pass"), d.get("tokens"), d.get("eos_position")))
print("[run_e2e] text=%r" % (d.get("text"),))
print("[run_e2e] vs FP64: %s" % (d.get("comparison"),))
t = d.get("timings") or {}
print("[run_e2e] timings: keygen_enc=%.1fs keygen_dec=%.1fs encrypt_img=%.2fs roundtrip_enc=%.1fs roundtrip_dec=%.1fs wall=%.0fs"
      % (t.get("keygen_enc_s") or 0, t.get("keygen_dec_s") or 0, t.get("encrypt_image_s") or 0,
         t.get("roundtrip_enc_s") or 0, t.get("roundtrip_dec_s") or 0, t.get("wall_s") or 0))
b = d.get("bytes") or {}
print("[run_e2e] bytes: image_frames=%.2f MiB bos=%.2f MiB down_dec=%.2f MiB bundles=%s/%s MiB"
      % ((b.get("image_frames") or 0) / 2**20, (b.get("bos_frame") or 0) / 2**20,
         (b.get("dec_result_frames") or 0) / 2**20,
         ((d.get("keygen") or {}).get("bundle_bytes_enc") or 0) / 2**20,
         ((d.get("keygen") or {}).get("bundle_bytes_dec") or 0) / 2**20))
PYEOF
fi

if [ "$EVAL_RC" -eq 0 ] && [ "$CLIENT_RC" -eq 0 ]; then
  echo "[run_e2e] PASS"
  exit 0
fi
echo "[run_e2e] FAIL (evaluator $EVAL_RC, client $CLIENT_RC); last log lines:"
echo "--- evaluator.log ---"; tail -n 25 "$RUN_DIR/logs/evaluator.log" 2>/dev/null || true
echo "--- client.log ---"; tail -n 25 "$RUN_DIR/logs/client.log" 2>/dev/null || true
exit 1
