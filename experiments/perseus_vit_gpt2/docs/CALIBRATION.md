# CALIBRATION — ViT-GPT2 Perseus approximation configs

Status: **frozen 2026-12-19** (calibration split 32 images, validation split 8 images, test split 8 images;
manifest `data/manifest.json`, schema `medveil-vitgpt2-images/v1`, file sha256
`94ef20f3babdae839bf49893016e8f4b79f45f053ce4dbad9161a10333525ffd`). Final 16-holdout approx-graph check
(8 validation + 8 test): 16/16 exact token sequences, 0/366.6M out-of-band, CutMax 256/256 — §5.1.

| deliverable | path | size | sha256 |
|---|---|---|---|
| encoder approx config | `configs/encoder_configs.json` | 138,484 B | `dab0fb8615722dc83e97a465e0d8c26bb91ab6320bd6ed2e461311e04e73b0a1` |
| decoder approx config | `configs/decoder_configs.json` | 234,521 B | `98aafbceae2a02147bf4d5ed3e934dd756d72c0c7596732a7edb60f3e8300403` |
| sanitized calibration stats | `results/calibration_stats.json` | 2,027,298 B | `47573f35bea09154fb19ee94c3c0bdd11530f9643ca750ab5f915a441f3fba85` |

* Model: `nlpconnect/vit-gpt2-image-captioning`, revision `dc68f91c06a1ba6f15268e5b9c13ae7a7c514084`,
  `pytorch_model.bin` sha256 `2605a69b760d0b218c3b5d2069ba070d28f279a16ce4bc87bf019b75a91553e6`.
* Perseus commit `fdf599841c78d27ac921aef655f67bef02f6ff79`.
* Both configs parse with `perseus.impl.config.load_configs`; `experiments/perseus_vit_gpt2/tests/test_calibration.py`
  re-checks site counts, 197-key softmax designs, norm seeds, GELU series, CutMax mirror and the stats/split
  provenance without needing images or weights.
* Raw per-image artifacts (logit rows, per-channel maxima) live on the server under
  `$WORK/runs/calibration/` only; the committed stats JSON holds aggregated statistics and the model's public
  greedy token sequences.

## 1. What was fitted, at a glance

| half | norm sites | softmax sites | GELU sites | CutMax | other |
|---|---|---|---|---|---|
| encoder (ViT-B/16, 197 tokens) | 25 (flat centring, `zladder=1`) | 12 (197 keys, bidirectional, `exp_mask_fold=2`) | 12 (exact erf GELU) | — | xkv = `ln_f` + 12 K/V projections: K/V ranges reported; no separate nonlinearity |
| decoder (GPT-2 + cross-attn, positions 0..15) | 37 (per-position `center_scale_sq`, 17 positions) | 24 (12 self, kc 1..17; 12 cross, 197 keys; SM_CHEB_GS) | 12 (`gelu_new`) | 1 (full 50257 vocab, `lnf_fold=0`) | BOS = EOS = 50256, 16 fixed steps, no EOS early stop |

Key decisions:

* **Site names are the runtime names** (`transformer.ln_f`, `transformer.h.{b}.ln_1/ln_2[/ln_x]`,
  `.attn[/.xattn]`, `.mlp.act`), matching `perseus.impl.config.Configs.block/cross` and
  `examples/whisper/decoder.py`.
* **Encoder LayerNorms are flat-centred** (no `center_scale_sq`), like `vit_base_224`: the massive channels
  appear at different token positions in different images, so per-position centring would only widen every band
  (`docs` below). Blocks 5–11's flat `z` leaves the fixed `vit_base` `[0.005, 10]` `ln_1/ln_2` band, so those 14
  sites were refitted **data-driven** (band from the 32-image `z` range, safety 2×) — reported per site.
* **Decoder LayerNorms are per-position** (`center_scale_sq` length 17): position 0 (BOS) is a huge sink
  (`transformer.h.11.ln_1`: position-0 variance ≈ 3.2e3, channel 447 ≈ 1550) and position 1..15 profiles differ;
  flattening would widen every position's band by up to ~3 orders of magnitude. Adopted from decoder-dev's
  32-image activation fit (validated below: max relative inv-sqrt error 2.07e-6, 0/5032 out of band).
* **GELU domain and degree cap (lead decision)**: `S = max|u|` (`raw_max_safety=1.0`, `range_margin=0.0`),
  `X = 1.25 * S`, Chebyshev ladder `(63, 95, 127, 159, 191)`, error class 4.7e-4 (the repo's THOR level =
  `max|gelu_new - gelu_erf|`). 255/383 were rejected globally: at X=54 they add ~2× the GELU graph cost for no
  relevant accuracy. **One lead-approved exception**: the decoder's widest MLP site `transformer.h.2.mlp.act`
  (max|u| = 49.9 → X = 62.37), whose 191° best effort was 1.97e-3, now runs at **degree 255** (5.96e-5, 33× lower;
  +64 products on 1 of the 12 decoder MLPs). All other encoder/decoder GELU sites stay ≤ 191; 255/383 are used
  nowhere else. The encoder's `h.6` remains a best effort at 191° (9.0e-4, below the 2e-3 relaxation); no site
  needed a range split.
* **Decoder GELU target is the official `gelu_new` (tanh)**, not erf: an erf-fitted series (as in the GPT-2 base
  configs) already differs from `gelu_new` by up to 4.73e-4 = the FLOOR, and the base GELU configs also carried
  deg 510/382 sites. Fitting `gelu_new` on our observed maxima removes that bias and cuts the degree cost.
* **Encoder softmax** uses `git`-style data-calibrated bands (`fit_softmax` on the 32 images) with the encoder's
  known-good last target 1e-5 (as `vit_base_224`); **decoder softmax** uses the robust self-attention design
  below and a 197-key data band for cross-attention (last target 1e-3, as `gpt2_base_n32_cm` / Whisper decode).

## 2. Data and the float64 taps

* Images: raw JPEGs → `weights.preprocess_image` (RGB, PIL bilinear 224×224, /255, mean=std=0.5, channel-first
  float64). HF's `ViTImageProcessor` agrees to < 6e-8 (preprocessor_config resample=2 = bilinear), but the
  canonical preprocessing is `weights.preprocess_image`.
* Taps (`calibration.py`): the official `VisionEncoderDecoderModel` in **float64**, `attn_implementation="eager"`.
  - LayerNorm inputs: Perseus `calibrate.approximations.norm._NormCollector` attached to the runtime-named
    modules (`layernorm_before/after`, `layernorm`, `ln_1/ln_2/ln_cross_attn`, `transformer.ln_f`).
  - Pre-softmax scores: `torch.nn.functional.softmax` patched while inside the tapped attention modules
    (`ViTAttention`, `GPT2Attention` self and cross), the same tap as Perseus' `_SoftmaxCollector`.
  - GELU inputs: the forward output of the MLP's first linear (`fc1` / `c_fc`), i.e. the runtime up-projection
    output.
  - Full-50257 logits: the HF decoder head on the teacher-forced prefixes.
* Teacher-forced prefixes: `[BOS] + 16` generated tokens from the **FP64 reference greedy without EOS early
  stop** (`weights.py` semantics). A fast incremental FP64 cache greedy (same arithmetic, O(1) forward per step)
  produces them; it is cross-checked token-for-token against `weights.greedy` and the HF decoder greedy on 2
  images per split — all agree (2/2 + 2/2 on calibration and validation). The token sequences and decoded text
  are in the stats JSON (`greedy`). EOS is emitted before the last step in 8/8 calibration and 7/8 validation
  sequences (`a dog is laying on a bed with a stuffed animal<|endoftext|>a dog is…`): the server must run the
  16 fixed steps, not stop at EOS, as planned.
* HF-vs-FP64 agreement (`examples/gpt2/ref.py`/`weights.py` mirrors): encoder final state `rel_l2` ≤ 7.9e-7
  (calibration, 32 images) / 2.0e-6 (validation); decoder logits `max_abs` ≤ 4.8e-13 (calibration) / 6.8e-13
  (validation). (HF's eager ViT softmax runs in float32 internally, which is the 1e-7-level encoder difference;
  the taps record the float64 pre-softmax scores.)
* Calibration split usage: **encoder fitted on all 32 images**; **decoder norms** adopted from decoder-dev's
  32-image fit; **decoder softmax refitted on all 32 images**; **decoder GELU and CutMax** fitted on the
  8 diverse calibration images used for the first decoder pass (16 argmax rows/image = 128 CutMax rows) and kept
  unchanged by the softmax refit. All held-out numbers below use the 8 validation images.

## 3. Encoder

### 3.1 LayerNorm (25 sites)

`fit_norm` (Perseus Remez + Goldschmidt numbers) → Chebyshev seed + Newton on the observed
`z = c_eff_sq(pos)·(var + eps)` band, `safety=2.0`, target `1e-5`; the 2–3× faster depth-ordered seed search is
cross-checked against `scripts/utils/refit_norm_cheb.fit_site` in the tests. `zladder=1` (both LN statistics on
one complex ladder) is set on every site.

* Bands: `ln_1/ln_2` of blocks 0–4 keep the shipped vit_base fixed band `[0.005, 10]` (fit band), `ln_f` and
  blocks 5–11 are data-driven because the target's flat `z` leaves the fixed band.
* Seeds: degrees 26–62, Newton 0–5 (the wide blocks 6–9 and `ln_f` use 4–5 Newton steps from a moderate seed).
* Calibration check: 0/6304 out of band per site; max relative inv-sqrt error ≤ 2.4e-6. `transformer.ln_f`
  (52 + NR2) has 1.9e-8 on the holdout.
* Holdout (8 images): **max relative inv-sqrt error 2.40e-6**, p99 2.21e-6, **0/39,400 site-tokens out of band**
  (25 sites × 1,576 tokens).
* Massive activations (measured at the LN inputs; the encoder runtime runs the unscaled residual stream —
  `encoder.py` rejects `VIT_MASSIVE` — so the config is calibrated on the true values):
  - channels **187, 382, 759, 183** dominate from block 5 on: at `ln_f` 187→1678, 382→1254, 759→1088,
    183→525; at block 7 (ln_1) 1502/1159/1041/574; plus **636→108 and 660→103** from block 7 (they are ~50–60
    at block 5 and 85–89 at `ln_f`); the remaining channels stay below ~80. `ln_f` input max |x| = 1678;
    per-token variance spans 34 (q00) to 7,825 (max), q99 = 4,005.
  - outlier tokens move between positions and images (top-variance tokens sit at different positions in
    different images; channel maxima for the biggest channels come from one token in one image) → flat centring,
    not per-position.
  - `center_scale` falls from ~1.27 (block 0) to ~0.0073 (blocks 10–11) and `inv_out_scale` from 0.177 to
    0.007–0.043: the calibration follows the dynamic range instead of flattening it.

### 3.2 Softmax (12 sites, 197 bidirectional keys)

`fit_softmax` on the 32-image pre-softmax score rows (per layer; range quantiles 0..1, margin 0.15), then
`smcheb.design` for the SM_CHEB_GS reciprocal counts with kcs `(1,2,4,8,16,32,64,96,128,160,197)`, last target
`1e-5` (vit_base_224's encoder target), `exp_mask_fold=2`.

* Clip ranges cover e.g. h.0 `[-90.47, 121.25]` (observed `[-67.2, 98.9]`), h.1 `[-45.3, 40.8]`, later layers
  `[-12, 16]`-scale; delta `(8,16)` at h.0, `(8,8)` at h.1, `(8,4)` at h.2, `(8,2)` at h.3–h.7/h.9,
  `(4,4)` at h.8/h.10/h.11; GS levels 11–26 per layer (sum 180).
* Holdout via `examples.gpt2.ref.softmax_ref` (SM_CHEB_GS=1) vs exact on 128 sampled rows/site:
  **max |Δp| 6.57e-6**, max KL 9.6e-11, **0/44.7M valid validation scores out of the clip** (12 sites ×
  18,912 rows × 197 keys; holdout scores are inside every fitted clip).
* The same 197-key ranges feed the decoder's cross-attention softmax, which is fitted on the decoder's own
  cross scores (the xkv values below).

### 3.3 GELU (12 sites, exact erf GELU)

| site | max\|u\| | X=1.25·max\|u\| | degree | fit err | meets 4.7e-4 |
|---|---|---|---|---|---|
| h.0 | 12.868 | 16.09 | 63 | 6.81e-5 | yes |
| h.1 | 13.091 | 16.36 | 63 | 8.93e-5 | yes |
| h.2 | 8.206 | 10.26 | 63 | 4.59e-9 | yes |
| h.3 | 8.661 | 10.83 | 63 | 1.07e-8 | yes |
| h.4 | 24.898 | 31.12 | 127 | 3.45e-5 | yes |
| h.5 | 35.871 | 44.84 | 159 | 3.11e-4 | yes |
| h.6 | 46.837 | 58.55 | 191 | **9.02e-4** | **best effort** |
| h.7 | 10.961 | 13.70 | 63 | 3.64e-6 | yes |
| h.8 | 12.597 | 15.75 | 63 | 4.82e-5 | yes |
| h.9 | 20.807 | 26.01 | 95 | 1.99e-4 | yes |
| h.10 | 43.989 | 54.99 | 191 | 4.14e-4 | yes |
| h.11 | 25.940 | 32.42 | 127 | 6.92e-5 | yes |

Holdout: **0/58,097,664 GELU inputs out of their domains** (validation max |u| ≤ X everywhere), max error on
the fitted domains 9.02e-4 (h.6). A single Chebyshev series per site; no range split was needed (unit-max ratio
≤ 9.1, and the only site above the 4.7e-4 floor is at 9.0e-4 < the 2e-3 relaxation). The runtime applies
`GELU_FOLD=1` (1/xmax folded into the up-projection, mask xmax).

### 3.4 xkv (encoder final LN + K/V projections)

The final LayerNorm is site `transformer.ln_f` (fitted above, 52 + NR2, holdout error 1.7e-7). `weights.cross_kv`
of the FP64 encoder output gives the 197-key K/V the xkv stage writes into the decoder's cross caches; ranges over
the 32 calibration images:

| layer | K min..max | \|K\|max | V min..max | \|V\|max |
|---|---|---|---|---|
| 0 | -0.861..0.907 | 0.907 | -0.658..0.663 | 0.663 |
| 1 | -1.253..1.309 | 1.309 | -0.735..0.804 | 0.804 |
| 2 | -1.450..1.346 | 1.450 | -0.795..0.773 | 0.795 |
| 3 | -1.810..1.492 | 1.810 | -0.782..0.765 | 0.782 |
| 4 | -1.768..1.753 | 1.768 | -0.761..0.807 | 0.807 |
| 5 | -1.809..1.718 | 1.809 | -0.869..0.798 | 0.869 |
| 6 | -2.044..1.912 | 2.044 | -0.854..0.774 | 0.854 |
| 7 | -1.946..2.076 | 2.076 | -1.043..0.849 | 1.043 |
| 8 | -2.310..2.391 | 2.391 | -1.030..0.925 | 1.030 |
| 9 | -2.606..2.705 | 2.705 | -0.958..0.974 | 0.974 |
| 10 | -2.782..2.636 | 2.782 | -1.047..1.154 | 1.154 |
| 11 | -2.694..3.077 | 3.077 | -1.095..1.132 | 1.132 |

K grows with depth (|K|max 0.91 → 3.08); V stays ≈1. The stats JSON has per-head and per-key quantiles
(`encoder.fit.xkv`); the compact per-layer ranges are also in the encoder config `meta.xkv`. The encoder config's
`meta.xkv` and this table are the reference for the xkv magnitudes; exact planner ranges come from the capture
mags.

## 4. Decoder

The runtime decode executes positions 0..15 (BOS at position 0, 16 argmax rows; self-attention key count
1..16). Calibration teacher-forces 17 positions `[BOS, t1..t16]` so that (a) the self-attention softmax is
designed up to kc = 17 = `max_new + len(start)` (the planner's bound; kc 1..16 is covered) and (b) CutMax gets the
16 used rows per image; position 16 is collected as an extra held-out check only.

### 4.1 LayerNorm (37 sites)

Adopted decoder-dev's 32-image per-position activation fit: `z` centred per position (`center_scale_sq[0..16]`,
`c2 ≈ 1 / (0.25·median var + eps)` → z ≈ 1), `inv_out_scale = 1.0`, Chebyshev seed target 1e-5
(deg 15–26, NR 0). This is not the Perseus Remez route, but it is a valid Perseus `NormCfg` (the runtime runs
`LN_CHEB=1`): the seed approximates `1/sqrt(z)` on the fitted band, the affine uses `descale = 1/inv_out_scale`.
Why per-position: position 0 is a BOS sink — at `transformer.h.11.ln_1` its variance is ≈3.2e3 (channel 447 up to
1550), while later positions are O(1..10); at block 0 the position-0 variance is small. A flat `center_scale`
would have to cover both, widening every band. Holdout: **max relative inv-sqrt error 2.07e-6**, p99 2.03e-6,
**0/5032 out of band** (z ∈ [0.39, 2.07] across all sites).

### 4.2 Softmax (24 sites)

**Self-attention (12 sites, kc 1..17): robust theoretical-band seed.** The round-0 reciprocal seed of
`fit_softmax` is data-calibrated (1st..100th percentile of the calibration denominator × `d_safety=3`). With
`delta2 = 2` at block 1 (M = 22.2) the round-0 denominator `S_mean = mean_k exp((s_k-mid)/delta2)` can reach
`e^{M/(2·delta2)} = 255`, far beyond the 8-image band upper bound 25.1 — the first adopted fit left **8/1632
validation rows** of h.1.attn below the band and produced a 0.394 probability overshoot (KL ~ 0 because it was a
mass overshoot; all other 11 self sites were clean).

Fix: choose

* `delta2 = next_pow2(max(2, M / (2 ln 16)))` so the theoretical in-clip denominator range
  `[e^{-M/(2·delta2)}, e^{M/(2·delta2)}]` has ratio ≤ 16,
* `delta1 = next_pow2(max(1, M / (2.5·delta2)))`,
* `init_alpha/beta = smcheb.cheb_seed` of that **whole theoretical band** (valid for every row whose scores lie in
  the clip — independent of the calibration tail),
* reciprocal counts from `smcheb.design` with kcs `(1,2,4,8,16,17)`, last target 1e-3.

Cost: +1..2 levels/site (total squarings + reciprocal levels 14–21, sum 187 vs 160 before; e.g. h.1: delta 4×4,
recip `[4,3,5]`, 14 levels, robust band [0.063, 15.95]; h.0: 2×8, `[5,2,3,5]`, 16 levels, band [0.102, 9.78];
h.4: 2×32, `[4,2,3,3,3,5]`, 21 levels, band [0.199, 5.02]). Validation: **0/1632 rows outside the seed band at
every self site**; max |Δp| 4.67e-4, max KL 6.9e-12 on the sampled self rows.

**Cross-attention (12 sites, 197 keys): data band on 32 images.** `fit_softmax` on the 32-image score rows
(clip = observed range ± 15 % margin), `smcheb.design` for kcs `(197,)`, last target 1e-3. Clips widened vs the
8-image fit (e.g. h.11 `[-36.9, 32.9]` vs `[-27.9, 31.6]`); delta `(2,2)..(8,8)`, levels 11–23 (sum 215 vs 204).
Holdout: val scores inside every clip (0 OOB), max |Δp| 1.78e-4; 1 row total among all xattn sites leaves its
round-0 band (benign: the refine rounds recover it, error ≤ 4.7e-4).

Overall decoder softmax holdout (24 sites, 128 rows/site, `softmax_ref` SM_CHEB_GS=1 vs exact):
**max |Δp| 4.67e-4, max KL 6.3e-11, 0 out-of-clip scores**; band audit: self rows outside 0, xattn rows outside 1.

### 4.3 GELU (`gelu_new`, 12 sites)

| site | max\|u\| | X | degree | fit err vs gelu_new | meets 4.7e-4 |
|---|---|---|---|---|---|
| h.0 | 10.985 | 13.73 | 63 | 6.75e-6 | yes |
| h.1 | 15.328 | 19.16 | 95 | 9.30e-7 | yes |
| h.2 | 49.898 | 62.37 | **255** | **5.96e-5** | yes (one-site exception*) |
| h.3 | 12.762 | 15.95 | 63 | 9.32e-5 | yes |
| h.4 | 6.835 | 8.54 | 63 | 1.55e-8 | yes |
| h.5 | 6.492 | 8.12 | 63 | 7.99e-9 | yes |
| h.6 | 5.595 | 6.99 | 63 | 3.05e-9 | yes |
| h.7 | 6.373 | 7.97 | 63 | 5.49e-9 | yes |
| h.8 | 6.059 | 7.57 | 63 | 7.19e-9 | yes |
| h.9 | 6.625 | 8.28 | 63 | 1.19e-8 | yes |
| h.10 | 9.386 | 11.73 | 63 | 1.09e-6 | yes |
| h.11 | 31.594 | 39.49 | 159 | 7.38e-5 | yes |

The base GPT-2 GELU entries (erf-fitted, degrees 62–510: h.2 510, h.11 382, h.10 148, h.1 124, h.3 114)
covered our observed maxima (base domain / our max|u| = 0.23–0.45) and had a 4.7e-4–7.0e-4 error vs the actual
`gelu_new` on our calibration sample; they were replaced by the `gelu_new` fit for consistency with the GELU
decision (target = the real activation, lower degree cost: our degrees 63–191, with h.2 at 255).

**The h.2 exception.** At the 191° cap, h.2 (max|u| 49.90 → X 62.37) is the one site that cannot reach 4.7e-4
(191° best effort 1.97e-3). native-ref's `approx_report` on the 191°-capped configs attributed **0.59 % of the
0.60 % mean logit rel_l2** to this single site (steps 10/11/14, still 16/16 tokens). The lead approved OPTION A:
keep X = 62.37 and raise only h.2 to **degree 255** (5.96e-5, 33× lower; +64 products on one of the 12 decoder
MLPs); every other GELU site stays ≤ 191. Holdout: **0/5,013,504 GELU inputs out of domain**, max domain error
now **9.32e-5** (h.3), h.2 5.96e-5. (Against erf, the series differ by the 4.73e-4 `gelu_new`–erf gap on the
well-fitted sites — the expected signature of fitting `gelu_new`.)
Verification with native-ref's plaintext approx graph on the final configs (16-step greedy + teacher-forced):
calibration `coco_airplane_000000005477` — tokens 16/16 identical, logits mean rel_l2 **0.02 %** / max 0.11 %,
top1 1.00, CutMax 1.00, encoder LN 7.2e-4, 0 OOB; test `coco_dog_000000052891` — tokens 16/16 identical, mean
**0.01 %** / max 0.03 %, top1 1.00, CutMax 1.00, encoder LN 9.2e-4, 0 OOB (vs 0.60 % / 5.3 % mean/max on the
191°-capped config for a validation dog, with the same 16/16 tokens).

### 4.4 CutMax (full 50257 vocab)

* Outer schedule kept from `gpt2_base_n32_cm` (frozen decode schedule): `entry_scale = 1/256`,
  `p = [9,3,3,3,7]`, `c = [7,10,10,10,10]`, `m = [0.381, 2.997, 3.366, 3.366, 26.931]`.
* Scaled normalisers refitted by `calibrate.approximations.cutmax.fit_scaled` on the 128 calibration argmax rows
  (8 images × 16 used positions) × 50257: `x_scale[0] = 0.02710` (base 0.01920), `sum_scale = 2.1196`,
  Newton steps per iteration `[4, 6, 8, 7, 5]` and 5 for the sum (base: `[5, 8, 8, 8, 8]`, 8; exact steps in
  the config).
* `lnf_fold = 0`: final LN then tied LM head, CutMax on the raw logits; full vocabulary, no suppression, no
  allowed-token slicing.
* Holdout (128 validation rows, positions 0..15): **0 argmax misses** (128/128), least top mass 0.5148 (one
  near-tie row where the top two logits are nearly equal; argmax still correct; median top mass 0.999994), most
  off-mass 0.485, **max band ratio 0.830** (all rows inside the fitted iteration/sum bands). Position-16 extra
  rows: 8/8 argmax. Calibration sample 64 rows: 64/64. The unrefitted base normalisers also get 128/128 on these
  rows, so the refit is a range/precision improvement rather than an argmax fix — it shifts the bands to the
  target logits (x_scale0 +41 %, sum_scale −0.2 %).
* The plaintext mirror used for the argmax check is `examples/gpt2/ref.cutmax_ref`.

## 5. Held-out summary (8 validation images, never fitted on)

| metric | encoder | decoder |
|---|---|---|
| LayerNorm inv-sqrt max relative error | 2.40e-6 | 2.07e-6 |
| LayerNorm out-of-band | 0/39,400 | 0/5,032 |
| softmax max \|Δp\| (in-band) | 6.57e-6 | 4.67e-4 |
| softmax max KL | 9.6e-11 | 6.3e-11 |
| softmax score OOB | 0 | 0 |
| softmax round-0 band rows outside | 0/1632 per site | self 0; xattn 1 |
| GELU out-of-domain | 0/58,097,664 | 0/5,013,504 |
| GELU max error on domain | 9.02e-4 (h.6) | 9.32e-5 (h.3; h.2 5.96e-5 at deg 255) |
| CutMax argmax | — | 128/128 (+8/8 row16) |
| CutMax max band ratio | — | 0.830 |
| HF vs FP64 rel_l2 / max_abs | 2.0e-6 / 6.7e-5 | — / 6.8e-13 |
| greedy tokens: weights.greedy / HF vs fast greedy | 8/8, 8/8 (2 checked each split) | — |

Cross-checks with the other agents: native-ref's `reference.approx_reference` runs the same site names /
`perseus.impl.config.load_configs`; decoder-dev's 16-step fake passed 16/16 tokens with the earlier (12:36)
decoder config, whose norm/gelu/cutmax sections are identical to the final one (only softmax changed).

### 5.1 Final 16-holdout approx-graph verification (native-ref)

`scripts/run_approx_holdout.py` (native-ref's plaintext approximate graph vs the exact FP64 reference, greedy
CutMax argmax + teacher-forced per-step logits, mirror env `SM_CHEB_GS=1` / `LN_CHEB=1` / `SM_GS_FIRST=1`,
`OMP_NUM_THREADS=4`) on the frozen pair (encoder `dab0fb86…`, decoder `98aafbce…`) over **all 8 validation +
8 test images**; config hashes snapshotted before loading and re-checked after → unchanged. 252 s.
Sanitized outputs: `results/approx_reference.json` (sha256 `365c0d99…f505`), `results/approx_reference.md`
(`93b993ef…0410`), `results/approx_reference_attribution.json` (`7fa50582…0cbe`); raw per-image reports are
server-only under `$WORK/runs/approx/`.

* **Tokens**: 16/16 images have identical 16-token greedy sequences (CutMax argmax); first divergence none;
  per-step top-1 agreement 1.0000 (256/256 steps); mean top-5 overlap 1.0000; exact == approx text everywhere.
* **Logits** (teacher-forced on the exact prefixes): rel_l2 per step mean **0.0182 %** (1.82e-4), worst
  image-mean **0.030 %** (3.01e-4), worst single step **0.315 %** (3.15e-3); max_abs mean 0.0091, worst 0.094.
* **CutMax**: **256/256 argmax hits**; per-image band max ratio 0.798–0.902 (worst on test
  `places_building_house_Places365_val_00013291`), per-iteration max 0.902, final-sum max 0.800, max frac over
  0.000 at every iteration and for the sum; argmax token lists == exact 16/16.
* **Out of band**: **0 / 366,617,680** (encoder 205,690,064; decoder greedy pass 143,905,408; decoder
  teacher-forced 17,022,208). Tightest margins: encoder norm h.0.ln_2 0.583; encoder GELU h.11 0.833
  (27.0/32.42); decoder GELU h.4 0.912 (7.79/8.54), h.10 0.899, h.3 0.884; decoder norm h.9.ln_x 0.570;
  encoder softmax tightest h.3.attn obs [-9.23, 11.05] vs clip [-12.36, 13.52]; decoder softmax tightest
  h.0.xattn obs [-3.53, 4.32] vs clip [-4.25, 5.46]; 0 scores outside the clip across all 36 softmax sites.
* **Encoder**: final-LN rel_l2 mean 9.0e-4 / max 1.64e-3 (validation restaurant); worst-block 9.8e-4 /
  2.79e-3; cross-KV worst 1.05e-3 / 3.08e-3. Ablation on the validation dog: encoder-only → logits 0.019 %
  mean / 0.14 % max; encoder norm/softmax alone ~2e-6. So the h.6/h.10 best-effort encoder GELUs stay harmless.
* **Attribution** (validation dog, teacher-forced on exact prefixes): decoder softmax 0.039 % mean / 0.47 % max
  (h.11 0.018 %/0.25 %, h.3 0.0085 %, h.2 0.0066 %); decoder GELU 0.031 % / 0.30 % (h.3 0.024 %/0.29 %,
  h.2 0.010 %/0.08 % after the degree-255 fix, h.11 0.003 %); decoder norm 3e-6; encoder GELU 0.019 %/0.14 %;
  combined 0.030 %/0.16 %. Largest remaining single sites are decoder h.3 GELU (0.024 %/0.29 %) and h.11
  cross-attention softmax (0.018 %/0.25 %) — both an order of magnitude below the token-flip margin
  (top-1 1.0, 16/16 tokens), so no further config change was made.
* **History for the record**: pre-`9d0df771` had the h.1 kc=1 BOS overshoot (logits mean 2.3 % / max 12.3 %,
  tokens still 16/16) → fixed by the robust self-attention band; `9d0df771` had the h.2 degree-191 GELU (mean
  0.23 % / max 5.26 %, tokens 16/16, CutMax 256/256, OOB 0) → superseded by `98aafbce` (final numbers above).

## 6. Runtime notes (`meta.runtime`)

* Encoder: `LN_CHEB=1`, `SM_CHEB_GS=1`, `SM_GS_FIRST=1`, `GELU_FOLD=1`, `zladder=1` (all norm sites),
  `exp_mask_fold=2` (all softmax sites), `PF_LAYOUT=blocked`, `PF_NCH=1024`, `PF_LAST_QUERY=0`;
  `ln_f` = site `transformer.ln_f`; the residual stream runs unscaled (no `VIT_MASSIVE`).
* Decoder: `LN_CHEB=1`, `SM_CHEB_GS=1`, `SM_GS_FIRST=1`, `GELU_FOLD=1`, `lnf_fold=0`,
  `GPT2_PACKING=cachemir_complex`, `CKKS_COMPLEX=1`; BOS = EOS = 50256; 16 fixed steps, no server-side EOS stop;
  cross keys = 197; self-attention kc ≤ 16 at runtime, designed up to 17.
* The SM_CHEB_GS reciprocal fields (`recip_iters_cheb`/`recip_targets`) are present on every softmax site
  (`sm_kc_r` matches `refinement_iters × C`), so the plans' `SM_CHEB_GS=1` works; the legacy fields
  (`poly_coeffs`, `init_alpha/beta`, `refine_alpha/beta`, `per_step_refine_iters`, `gs_iters_scaled`) are kept
  for `SM_CHEB_GS=0` runs.

## 7. Reproduction

```bash
# full staged fit + holdout validation (encoder 32 images; decoder: 32-image softmax, 8-image gelu/cutmax)
cd $WORK/FHE-MedVLM && PYTHONPATH=. OMP_NUM_THREADS=8 \
  $WORK/perseus/.venv/bin/python -m experiments.perseus_vit_gpt2.scripts.calibrate \
  --parts encoder,decoder --decoder-limit 8 --decoder-base $WORK/tmp/decoder_configs_cal.json \
  --greedy-check-n 2 --ref-limit 2 --validate --tag final

# decoder-only softmax refit on the 32-image split (keeps norm / gelu_new / CutMax byte-identical)
PYTHONPATH=. OMP_NUM_THREADS=8 \
  $WORK/perseus/.venv/bin/python -m experiments.perseus_vit_gpt2.scripts.refit_decoder_softmax

# one-site GELU refit (lead-approved OPTION A: transformer.h.2.mlp.act deg 191 -> 255 at the same X=62.372)
PYTHONPATH=. OMP_NUM_THREADS=8 \
  $WORK/perseus/.venv/bin/python -m experiments.perseus_vit_gpt2.scripts.refit_decoder_gelu_site

# two-image 16-step approx check with native-ref's plaintext graph (airplane + test dog)
SM_CHEB_GS=1 LN_CHEB=1 SM_GS_FIRST=1 OMP_NUM_THREADS=8 $WORK/perseus/.venv/bin/python \
  experiments/perseus_vit_gpt2/scripts/run_approx_holdout.py \
  --ids coco_airplane_000000005477,coco_dog_000000052891 \
  --out $WORK/runs/calibration/fake2_approx.json --md '' --out-dir $WORK/runs/calibration/fake2_raw

# unit tests (no images/weights needed; Perseus venv)
PYTHONPATH=. $WORK/perseus/.venv/bin/python -m pytest \
  experiments/perseus_vit_gpt2/tests/test_calibration.py -q
```

`scripts/calibrate.py` writes `encoder_configs.json` immediately after the encoder fit (before any decoder work)
and `decoder_configs.json` after the decoder fit, atomically (`os.replace`), then runs the validation pass and
rewrites only `meta.holdout`/the stats. `scripts/refit_decoder_softmax.py` is the 70-second decoder-softmax-only
refit used to fix the round-0 band issue without touching the other sections; `scripts/refit_decoder_gelu_site.py`
is the 17-second one-site GELU refit (h.2 → degree 255) that also re-validates the decoder GELU holdout. Both
write the config first and the stats second, atomically, and never touch the encoder config.

## 8. Limits and things to re-check

* **Encoder GELU h.6** (max|u| 46.84, X 58.55) is the remaining best effort at the 191° cap, 9.0e-4 absolute
  (vs the 4.7e-4 class; below the lead's 2e-3 relaxation). native-ref's approx_report attributes ~0.02 % of the
  logits to all encoder sites together, so it was left alone. If the end-to-end budget needs it, the options are
  a range split (encoder only; `nch=1024`, PCMM output blocks) or raising that one site's degree — deliberately
  not used.
* **Decoder GELU h.2** (max|u| 49.9) is the lead-approved one-site exception: degree 255 at X = 62.37, error
  5.96e-5. On the 191°-capped config it was 1.97e-3 and dominated the decoder logit error (0.59 % of 0.60 %
  mean rel_l2); with the exception the two-image approx check gives 0.01–0.02 % mean / 0.03–0.11 % max with
  16/16 tokens. All other decoder GELU sites are ≤ 191 and ≤ 9.3e-5. The decode path has no range split.
* **Encoder GELU h.6/h.10** are the only encoder sites above 1e-4 (9.0e-4 / 4.1e-4); encoder LN rel_l2 stays
  ≤ 9.2e-4 in the approx check and all encoder OOB counts are 0.
* **Encoder/decoder clip margins** are 15 % of the observed 32-image range. The final 16-holdout approx run has
  **0/366,617,680 out-of-band values** (no out-of-clip score, no out-of-domain GELU/norm input); the tightest
  usages are encoder GELU h.11 0.833, decoder GELU h.4 0.912 and decoder h.10 0.899 (~9–17 % headroom), and
  all 36 softmax clips are ≤ ~0.9 used. A future out-of-distribution image beyond a clip would extrapolate the
  exp series / GELU polynomial — the `approx_report` OOB counters are the check to run on any new data.
* **Decoder self-attention** round-0 seed is guaranteed for any in-clip row (robust design). Cross-attention's
  seed band remains data-calibrated (one validation row outside, benign); the refine rounds keep its error
  ≤ 4.7e-4.
* **Decoder GELU and CutMax** were fitted on 8 diverse calibration images (128 CutMax rows, the same row count
  as `gpt2_cutmax.yaml`'s default); norms and softmax use all 32. The 12:36 configs used the same 8 images for
  everything; the final configs changed only the softmax section and kept the validated norm/gelu/CutMax values.
* **CutMax near-tie**: one validation row has top mass 0.515 (top two logits nearly equal); the argmax is
  correct (as for the base schedule). The `least_top_mass`/`most_off_mass` pair should be read as a near-tie
  signature, not a failure.
* **Per-position norms** use `center_scale_sq` of length 17 for positions 0..16; the runtime executes 0..15.
* **GELU target** is `gelu_new` for the decoder (the official activation) — an erf-targeted GPT-2 config is
  wrong by up to 4.73e-4 by construction; the tests check the series against `gelu_new` (not erf).
* The old `configs/placeholder_decoder_configs.json` (decoder-dev) is not used by these configs and can be
  deleted by the lead once the plans are cut.
