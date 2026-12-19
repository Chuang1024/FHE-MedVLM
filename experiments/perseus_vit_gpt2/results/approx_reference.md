# Polynomial / fake-approximation reference — smoke run

Status: **API ready, fitted ViT-GPT2 configs pending**.  `reference.approx_reference` and
`reference.approx_report` consume Perseus-format configs (`norm` / `softmax` / `softgelu` /
`cutmax`, parsed by `perseus.impl.config.load_configs`) and run the float64 graph with Perseus'
plaintext polynomial mirror (`perseus.examples.gpt2.ref` + `perseus.impl.poly`).  A missing site
entry or an excluded site runs the exact float64 function.

The run below is a **plumbing smoke test with Perseus' shipped configs**, which were fitted on
different activations; it is not a statement about the approximation error of the calibrated
ViT-GPT2 configs.  `results/approx_reference_smoke.json` holds the full report; rerun
`approx_report` with `configs/encoder_configs.json` and `configs/decoder_configs.json` once
calib-dev's fits exist.

## Smoke configuration

* image: `coco_airplane_000000005477` (calibration, airplane), frozen rows from
  `weights.image_rows`; exact tokens (HF = FP64):
  `[64, 1588, 12644, 24683, 5586, 319, 1353, 286, 281, 9003, 256, 32813, 220, 50256, 64, 1588]`.
* encoder config: Perseus `vit_base` for blocks 0..4 only; blocks 5..11 exact.  (Shipped
  `vit_base` cannot be used for blocks ≥5: this model's exact encoder block outputs reach
  ±1300 by block 11, far outside the shipped norm bands, and the Remez/Newton inverse-sqrt
  overflows to NaN — see the block-range audit below.)
* decoder config: Perseus `gpt2_base` (all 12 blocks: norm/softmax/softgelu; cross-attention
  `ln_x`/`xattn` sites fall back to exact because `gpt2_base` has no cross entries; `cutmax`
  present).
* `max_new=16`, fixed greedy (no EOS stop), `use_cutmax=False` for the comparison; the CutMax
  path was exercised separately for 2 steps.

## Results (approx vs exact FP64, identical prefixes)

| quantity | value |
|---|---|
| approx greedy tokens vs exact | **identical** 16/16, first divergence none, top-1 agreement 1.0, mean top-5 overlap 1.0 |
| per-step logit rel_l2 (16 steps) | mean 3.8e-4, max 1.1e-3 (step 8); per-step range 5.5e-5 … 1.1e-3 |
| logit max abs (per step) | mean 0.020, max 0.033 |
| encoder final LN rel_l2 | 2.7e-3 (approx blocks 0..4, exact 5..11) |
| encoder block rel_l2 | b0 1.4e-3, b1 2.4e-3, b2 3.1e-3, b3 3.2e-3, b4 3.3e-3; b5..11 1.2e-3..2.0e-3 (propagated) |
| cross K/V (from approx encoder LN) vs exact | worst 3.0e-3 |
| sites applied | enc: norm 10, softmax 5, gelu 5; dec: norm 400, softmax 192, gelu 192 (16 greedy steps × 25/12/12) |
| CutMax smoke (2 steps, `gpt2_base.cutmax`) | runs, 2 calls, tokens `[64, 1588]`, logits finite |
| wall clock (CPU, shared server) | 20.7 s for `approx_report` (exact encoder + 16-step approx greedy + 16-step approx teacher-forced pass + exact logits) |

The exact-fallback path (`enc_configs=None, dec_configs=None`) is separately tested to
reproduce `weights.py` logits to 1.9e-13 and the exact tokens.

## Encoder activation-range audit (why per-site calibration is needed)

Exact HF/FP64 encoder block-output ranges on `coco_airplane_000000005477`:

| block | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| min | -7.4 | -7.7 | -11.7 | -21.5 | -164 | -495 | -800 | -845 | -874 | -900 | -888 | -825 |
| max | 21.1 | 22.4 | 21.5 | 35.1 | 186 | 721 | 1180 | 1224 | 1250 | 1311 | 1305 | 1347 |

The residual stream is not renormalised until the final encoder LayerNorm, so the input
variances of `ln_1`/`ln_2` for blocks ≥4 (and of `transformer.ln_f`) are large; a fit whose
`z_max` only covers ~12 (as shipped `vit_base` does) overflows.  Calibration must be per block
on these activations.  The decoder (GPT-2) activations are well-behaved with the shipped
`gpt2_base` bands (roughly 1e-4–1e-3 relative error).

## How to run with fitted configs

```python
import reference as R
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("<model_dir>", local_files_only=True)
img = "<data_root>/validation/<id>.jpg"
rep = R.approx_report(
    img,
    enc_configs="experiments/perseus_vit_gpt2/configs/encoder_configs.json",
    dec_configs="experiments/perseus_vit_gpt2/configs/decoder_configs.json",
    max_new=16, use_cutmax=True, exact_tokens=None, tokenizer=tok)
# rep["tokens_approx_vs_exact"], rep["logits_approx_vs_exact_on_exact_prefix"],
# rep["encoder_approx_vs_exact"], rep["cross_kv_approx_vs_exact"], rep["sites"]
```

`exact_tokens` may be passed (e.g. the leader's fixed-16 sequence) to skip the ~10 s exact
greedy loop; `approx_reference(..., prefix_tokens=<16 ids>)` teacher-forces given prefixes
without greedy decoding.

Site keys read (Perseus naming, same as `weights.py`):
`transformer.h.{b}.ln_1`, `.ln_2`, `.attn`, `.mlp.act` for both halves, plus `.ln_x`, `.xattn`
for decoder cross-attention, `transformer.ln_f`, and `cutmax`.  `center_scale_sq` is applied per
token position via `c_eff_sq(pos)`; `lnf_fold` and folded `ln_1`/`ln_2` are algebraically
identical to the unfolded graph in the plaintext mirror (they only save ciphertext products), so
the standard affine LayerNorm is used.
