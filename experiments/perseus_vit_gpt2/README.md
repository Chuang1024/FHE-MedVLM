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

## Status

This directory is under active construction. See `HANDOFF.md` for the machine-readable state
and `RESULTS.md` for only verified measurements. Nothing in this README is a claim of a
finished encrypted end-to-end run until `RESULTS.md` records one.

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

## Reproduce (target interface)

```bash
bash experiments/perseus_vit_gpt2/run.sh \
    --image /path/to/image.jpg --max-new-tokens 16 --backend perseus --encrypted
```

The exact passing commands and environment are recorded in `RESULTS.md` / `HANDOFF.md` when
verified. The evaluator never receives the CKKS secret key; `client.py` and `evaluator.py`
are separate processes.
