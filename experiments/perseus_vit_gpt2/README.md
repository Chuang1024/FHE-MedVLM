# MedVeil-I2T: encrypted ViT-GPT2 image captioning on Perseus

Experiments for **end-to-end CKKS inference of `nlpconnect/vit-gpt2-image-captioning`** on a
single RTX PRO 6000 (96 GB), using Perseus at commit
`fdf599841c78d27ac921aef655f67bef02f6ff79`.

Target pipeline (all secret-dependent values stay encrypted on the evaluator):

```
client: RGB image -> public deterministic ViTImageProcessor preprocessing -> encrypt pixels
  -> encrypted ViT patch embedding -> 12 ViT blocks -> 197 x 768 visual tokens -> encoder LN
  -> 12 layers' cross-attention K/V -> encrypted hand-off
  -> 12 GPT-2 blocks (self-attn + cross-attn + MLP) -> final LN -> all 50257 logits
  -> encrypted CutMax -> encrypted embedding feedback -> 16 autoregressive steps
  -> client decrypts the selected tokens and detokenizes
```

Branch: `experiment/perseus-vit-gpt2` (based on `route-a/pro6000`, not `main`).

## Status — complete and verified

The real-CKKS end-to-end pipeline ran successfully in the isolated two-process setting on the
official weights: 12-layer ViT → 197 encrypted visual tokens → 12 cross-attention caches →
12-layer GPT-2 (self + cross + MLP) → final LN → all 50257 logits → encrypted CutMax + encrypted
embedding feedback → 16 fixed autoregressive steps, with the evaluator holding no secret and no
image and no mid-run decryption.

Headline results (details, commands, per-step numbers and limitations in `REPORT.md` and
`RESULTS.md`):

| real CKKS run | result |
|---|---|
| test dog 52891, 16 tokens | tokens == FP64 **16/16**, text “a dog is playing with a frisbee on the beach ”; EOS pos 13 retained, steps 14–15 continue; wall 449 s |
| test cat 51008, 16 tokens | tokens == FP64 **16/16**, text “a cat is sitting on a laptop computer ”; EOS pos 9 retained; wall 439 s |
| calibration airplane 5477, 1 token | token 64 == FP64, text “a”; wall 395 s |
| test dog zero-vision, 16 tokens | tokens == zero-rows FP64 **16/16**, “a small white bird is flying through the air ”; wall 440 s |
| test dog repeated encryption | identical 16-token sequence/text across independent encryptions; 2×16-step + 2×1-token runs all consistent |
| full E2E 16 tokens | server decode **44.39 s** after import (fwd median 2.33 s/token); full wall 449 s incl. keygen/compile/setup; peak GPU **79.4 GB** |

Reference/approximation paths: HF vs FP64 48/48; fitted polynomial approximation 16/16 holdout
token sequences identical, 0/366.6M out-of-band, CutMax 256/256.

The top-level entry point was verified end-to-end on the GPU (1-token dog run
`runs/serving/20261219_064853_t1`, all client/evaluator checks pass).

## Layout

| file | role |
|---|---|
| `weights.py` | verified official weights, store mapping, preprocessing, FP64/HF-compatible reference |
| `reference.py`, `metrics.py`, `data.py` | native HF/FP64/polynomial references and frozen image sets (native-ref) |
| `encoder.py`, `encoder_runner.py` | encrypted ViT encoder + xkv hand-off (encoder-dev) |
| `decoder.py`, `generation.py`, `decoder_runner.py` | encrypted GPT-2 with cross attention, CutMax, feedback, 16 steps (decoder-dev) |
| `calibration.py`, `configs/` | per-site polynomial approximations fitted on real calibration activations |
| `client.py`, `evaluator.py` | isolated client (secret owner) and evaluator (no secret) processes |
| `run.sh` | one-command reproducible entry point |
| `scripts/`, `tests/`, `results/`, `docs/` | tooling, automated checks, sanitized results, design notes |

## Model facts (frozen)

- Official repo: `nlpconnect/vit-gpt2-image-captioning`
- Revision: `dc68f91c06a1ba6f15268e5b9c13ae7a7c514084` (2023-02-27)
- Checkpoint: `pytorch_model.bin`, size 982141993 bytes,
  sha256 `2605a69b760d0b218c3b5d2069ba070d28f279a16ce4bc87bf019b75a91553e6`
  (converted locally to `model.safetensors`; original verified before conversion).
- Encoder: ViT-B/16, 224x224, 197 tokens (1 CLS + 196 patches), hidden 768, 12 layers,
  12 heads (head dim 64), MLP 3072, LayerNorm eps 1e-12, exact GELU, learned positions.
- Decoder: GPT-2 LM head with cross attention, hidden 768, 12 layers, 12 heads, MLP 3072,
  vocab 50257, LayerNorm eps 1e-5, `gelu_new`, BOS = EOS = decoder_start = 50256,
  tied LM head (`wte`), learned positions.
- There is **no** `enc_to_dec_proj`; the only visual-to-text connection is each decoder
  block's trained cross-attention K/V projection from the 197 x 768 final encoder states.
- No suppression, language tokens, timestamp tokens, or candidate-vocabulary restrictions.

## Reproduce (verified)

On the server environment (Perseus venv + compiled `_pc`, plans in `$WORK/plans`, frozen images,
`$WORK` = private work root):

```bash
cd $WORK/FHE-MedVLM

# 16 encrypted tokens, test dog (the exact command reported in REPORT.md)
RUN_DIR=$WORK/runs/serving/repro_16tok TOKENS=16 \
  IMAGE=$WORK/datasets/vitgpt2/test/coco_dog_000000052891.jpg THREADS=32 \
  CLIENT_WORK_DIR=/dev/shm/vitgpt2_client_repro_16tok \
  bash experiments/perseus_vit_gpt2/scripts/run_e2e.sh

# same through the top-level entry point (encrypted path verified with 1 token)
bash experiments/perseus_vit_gpt2/run.sh \
    --image $WORK/datasets/vitgpt2/test/coco_dog_000000052891.jpg \
    --max-new-tokens 16 --backend perseus --encrypted

# plaintext reference paths
bash experiments/perseus_vit_gpt2/run.sh --image IMG --max-new-tokens 16 --backend fp64
bash experiments/perseus_vit_gpt2/run.sh --image IMG --max-new-tokens 16 --backend approx
bash experiments/perseus_vit_gpt2/run.sh --image IMG --max-new-tokens 16 --backend native
```

The exact passing commands, logs and environment are recorded in `RESULTS.md`, `HANDOFF.md`
and `docs/ENVIRONMENT.md`; the raw private run directories stay under `$WORK/runs/serving/`
(not committed). The evaluator never receives the CKKS secret key or the image; `client.py`
and `evaluator.py` are separate processes. Isolation is functional (same host/user), not a
production sandbox.
