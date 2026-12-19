# Polynomial-approximation reference on the holdout sets (fitted configs)

Configs: encoder sha256 `dab0fb8615722dc83e97a465e0d8c26bb91ab6320bd6ed2e461311e04e73b0a1`, decoder sha256 `98aafbceae2a02147bf4d5ed3e934dd756d72c0c7596732a7edb60f3e8300403` (Perseus-format; `perseus.impl.config.load_configs`).  Mirror env: {'SM_CHEB_GS': '1', 'LN_CHEB': '1', 'SM_GS_FIRST': '1', 'OMP_NUM_THREADS': '4'}; kc1_exact=False.
Model `nlpconnect/vit-gpt2-image-captioning` @ `dc68f91c06a1ba6f15268e5b9c13ae7a7c514084`; reference = exact FP64 (`weights.py`), candidate = approximate float64 graph (`reference.approx_report`); images = 16 ({'validation': 8, 'test': 8}); run 2026-12-19T12:59:38+08:00 → 2026-12-19T13:03:51+08:00 (252 s).

## Aggregate

| quantity | value |
|---|---|
| greedy tokens identical (16/16) | 16/16 |
| first divergence | none on 16/16 |
| per-step top-1 agreement (mean / min) | 1.0000 / 1.0000 |
| mean top-5 overlap | 1.0000 |
| encoder final LN rel_l2 (mean / max) | 9.018e-04 / 1.644e-03 |
| encoder worst block rel_l2 (mean / max) | 9.758e-04 / 2.790e-03 |
| cross K/V worst rel_l2 (mean / max) | 1.055e-03 / 3.081e-03 |
| logits rel_l2 per step (mean / max) | 0.0002 / 0.0003 |
| worst single-step logits rel_l2 | 0.0031 |
| logits max_abs (mean of per-image means / worst) | 0.009 / 0.094 |
| logits rel_l2 over all image-steps (mean / max) | 0.0002 / 0.0031 |
| per-step top-1 agreement minimum | 1.0000 |
| CutMax argmax hit rate (rows) | 1.0000 (256/256); misses 0 |
| CutMax band max ratio / max frac over | 0.902 / 0.000 |
| CutMax argmax tokens == exact | 16/16 |
| OOB encoder | 0/205690064 |
| OOB decoder (greedy pass) | 0/143905408 |
| OOB decoder (teacher-forced pass) | 0/17022208 |
| wall time per image (mean encoder / greedy / tf / total) | 7.2 / 6.6 / 0.6 / 15.7 s |

## Per image

| id | split | tag | token eq | mean logits rel_l2 | max step rel_l2 | top1 | enc LN rel_l2 | worst block | KV worst | CutMax hit/band | OOB (enc/dec) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| coco_dog_000000053529 | validation | dog | yes | 0.0003 | 0.0018 | 1.000 | 1.23e-03 | 1.01e-03 | 1.18e-03 | 1.00/0.81 | 0/0 |
| coco_cat_000000039769 | validation | cat | yes | 0.0001 | 0.0005 | 1.000 | 8.12e-04 | 5.89e-04 | 8.27e-04 | 1.00/0.80 | 0/0 |
| coco_airplane_000000052017 | validation | airplane | yes | 0.0002 | 0.0018 | 1.000 | 7.54e-04 | 9.21e-04 | 7.63e-04 | 1.00/0.80 | 0/0 |
| coco_food_000000029675 | validation | food | yes | 0.0001 | 0.0002 | 1.000 | 6.46e-04 | 4.44e-04 | 6.38e-04 | 1.00/0.80 | 0/0 |
| places_building_apartment_building-outdoor_Places365_val_00015477 | validation | building | yes | 0.0002 | 0.0014 | 1.000 | 7.70e-04 | 1.15e-03 | 7.66e-04 | 1.00/0.80 | 0/0 |
| places_mountain_mountain_Places365_val_00019131 | validation | mountain | yes | 0.0001 | 0.0002 | 1.000 | 6.28e-04 | 5.14e-04 | 6.32e-04 | 1.00/0.80 | 0/0 |
| places_beach_beach_Places365_val_00014416 | validation | beach | yes | 0.0002 | 0.0013 | 1.000 | 1.06e-03 | 8.50e-04 | 1.05e-03 | 1.00/0.80 | 0/0 |
| places_indoor_restaurant_Places365_val_00009792 | validation | indoor | yes | 0.0002 | 0.0026 | 1.000 | 1.64e-03 | 1.62e-03 | 3.08e-03 | 1.00/0.83 | 0/0 |
| coco_dog_000000052891 | test | dog | yes | 0.0001 | 0.0003 | 1.000 | 9.21e-04 | 7.62e-04 | 1.60e-03 | 1.00/0.81 | 0/0 |
| coco_cat_000000051008 | test | cat | yes | 0.0002 | 0.0013 | 1.000 | 7.69e-04 | 6.04e-04 | 7.56e-04 | 1.00/0.80 | 0/0 |
| coco_car_000000009891 | test | car | yes | 0.0002 | 0.0023 | 1.000 | 1.27e-03 | 2.79e-03 | 1.66e-03 | 1.00/0.85 | 0/0 |
| coco_train_000000039670 | test | train | yes | 0.0001 | 0.0007 | 1.000 | 8.79e-04 | 6.60e-04 | 8.80e-04 | 1.00/0.80 | 0/0 |
| coco_food_000000027696 | test | food | yes | 0.0001 | 0.0009 | 1.000 | 6.67e-04 | 4.68e-04 | 6.58e-04 | 1.00/0.90 | 0/0 |
| places_building_house_Places365_val_00013291 | test | building | yes | 0.0003 | 0.0031 | 1.000 | 8.11e-04 | 5.81e-04 | 8.04e-04 | 1.00/0.80 | 0/0 |
| places_beach_beach_Places365_val_00030715 | test | beach | yes | 0.0002 | 0.0015 | 1.000 | 7.41e-04 | 2.06e-03 | 7.55e-04 | 1.00/0.80 | 0/0 |
| places_indoor_bedroom_Places365_val_00020849 | test | indoor | yes | 0.0002 | 0.0017 | 1.000 | 8.27e-04 | 6.02e-04 | 8.18e-04 | 1.00/0.82 | 0/0 |

## Out-of-band ratios per site (aggregated over all holdout images)

### encoder: OOB 0/205690064 (ratio 0.00e+00)

No out-of-band values at any site.

### decoder (greedy pass): OOB 0/143905408 (ratio 0.00e+00)

No out-of-band values at any site.

### decoder (teacher-forced pass): OOB 0/17022208 (ratio 0.00e+00)

No out-of-band values at any site.

Per-site details for every site are in `results/approx_reference.json` → `aggregates.oob_per_site`.

## Config versions and issues observed

Final configs (run recorded the hashes before loading and re-checked after: unchanged):

* `configs/encoder_configs.json` — 138,484 B, sha256 `dab0fb8615722dc83e97a465e0d8c26bb91ab6320bd6ed2e461311e04e73b0a1`
* `configs/decoder_configs.json` — 234,521 B, sha256 `98aafbceae2a02147bf4d5ed3e934dd756d72c0c7596732a7edb60f3e8300403`
* `results/calibration_stats.json` — 2,027,298 B, sha256 `47573f35bea09154fb19ee94c3c0bdd11530f9643ca750ab5f915a441f3fba85`

Two decoder-config issues came up while this report was being built; both are fixed in the
final hashes above (encoder values unchanged throughout):

1. **BOS `kc=1` self-attention at `transformer.h.1.attn`** (decoder configs before `9d0df771`):
   the THOR reciprocal returned ≈0.57 instead of 1.0 for the single-key softmax when the
   (in-band) score was ≈ -8.0 (head 10 at the BOS step; 16 of 192 BOS rows across the 16
   holdout images, max |dp| 0.43).  The layer-1 BOS hidden state was scaled wrongly and
   propagated through the cached keys, costing up to 12% logit rel_l2.  The robust
   self-attention band (h.1 `4x4`; calib holdout max self |dp| 4.67e-4) fixed it: on final
   configs the step-0 error is ≈4e-4 and the holdout error below is what remains.
2. **`transformer.h.2.mlp.act` GELU best-effort site** (decoder `9d0df771`): the degree-191
   Chebyshev series on X=62.372 had 1.97e-3 max error and dominated the end-to-end error
   (val dog: logits mean 0.60%, max 5.3%; 16-image holdout: mean 0.23%, max 5.26%, tokens
   still 16/16; archived privately under `$WORK/runs/approx_9d0df771/`).  Decoder `98aafbce`
   raises only this site to degree 255 (same X; error 5.96e-5); the holdout error drops to
   mean 0.018% / worst step 0.315% as reported above.

No config issue remains on the final configs: **0 token divergences, 0 CutMax misses, 0
out-of-band values**.  The remaining best-effort sites are small (see attribution below).

## Attribution of the remaining approximation error

`results/approx_reference_attribution.json` (and `$WORK/runs/approx/` raw reports) ablates one
site type or one layer at a time on `coco_dog_000000053529` (validation), teacher-forced on the
exact greedy prefixes; numbers are logit rel_l2 vs exact FP64 (mean / worst step):

| component enabled | mean | worst step |
|---|---|---|
| decoder: norm only | 3.0e-6 | 2.2e-5 |
| decoder: softmax only | 0.039% | 0.47% |
| decoder: GELU only | 0.031% | 0.30% |
| decoder: norm+softmax+GELU | 0.030% | 0.16% |
| encoder: norm only | 2e-6 | 1.2e-5 |
| encoder: softmax only | 2e-6 | 1.1e-5 |
| encoder: GELU only (enc LN 0.12%) | 0.019% | 0.14% |
| encoder: all (enc LN 0.12%, KV 0.12%) | 0.019% | 0.14% |

* Decoder softmax: worst layers are h.11 (0.018% mean / 0.25% max), h.3 (0.0085% / 0.10%),
  h.2 (0.0066% / 0.08%).  Decoder GELU: h.3 (0.024% mean / 0.29% max), h.2 (0.010% / 0.08%),
  h.11 (0.003%); the other nine layers are below 1e-5 mean.
* Encoder: only the GELU sites matter; h.6 (best effort, 9.0e-4) and h.10 (4.1e-4) raise the
  encoder LN rel_l2 to 0.12% (max 0.16% across the holdouts) and cross K/V to 0.12% (max
  0.31%); propagated to the decoder this is only 0.019% mean / 0.14% max on logits.
  It never produced an encoder-LN OOB (0/205.7M) and never changed a token.

## Out-of-band margins (closest sites, final configs)

All values are inside the fitted bands on all 16 holdout images; the closest approaches
(aggregated over all 16 images):

| pass | kind | site | observed | fitted band / limit | usage |
|---|---|---|---|---|---|
| encoder | norm | `transformer.h.0.ln_2` | z [0.0615, 2.546] | [0.0327, 4.365] | 0.583 |
| encoder | GELU | `transformer.h.11.mlp.act` | max abs u 27.00 | xmax 32.42 | 0.833 |
| encoder | softmax | `transformer.h.3.attn` | [-9.23, 11.05] | clip [-12.36, 13.52] | 0 outside |
| decoder | norm | `transformer.h.9.ln_x` | z [0.596, 1.919] | [0.289, 3.368] | 0.570 |
| decoder | GELU | `transformer.h.4.mlp.act` | max abs u 7.79 | xmax 8.54 | 0.912 |
| decoder | softmax | `transformer.h.0.xattn` | [-3.53, 4.32] | clip [-4.25, 5.46] | 0 outside |

OOB totals: encoder 0 / 205,690,064 values; decoder greedy pass 0 / 143,905,408; decoder
teacher-forced pass 0 / 17,022,208 — i.e. **0 / 366,617,680**.  No test-image GELU, score or
norm value exceeded its fitted domain (validation had 0 as well).

## CutMax (final configs)

* 256/256 argmax hits on the 16 approx-greedy rows per image (16 rows × 16 images);
  all 16 CutMax token lists equal the exact tokens.
* Scaled-normaliser band: per-iteration `max_ratio` ≤ 0.902 and final-sum ratio ≤ 0.800 over
  the 16 images (per-image band max 0.798–0.902, all < 1); `frac_over` = 0 at every iteration
  and for the sum.
* The earlier `9d0df771` run (archived privately) gave the same CutMax result (256/256, band
  0.902); the h.2 GELU change does not affect CutMax.

## Answers to the calibration questions

1. **Token / first divergence on validation or test**: none — 16/16 images have identical
   16-token greedy sequences (with CutMax argmax) and first divergence none; per-step top-1
   agreement 1.0 and top-5 overlap 1.0 on every step (256/256 steps).
2. **CutMax hit/band on all 16**: 256/256 hits, band max ratio 0.902, frac over 0 (above).
3. **Test-image GELU/score outside fitted domains**: none.  Encoder 0/205.7M, decoder
   0/143.9M (greedy) + 0/17.0M (teacher-forced) OOB values; closest margins in the table.
4. **Encoder h.6/h.10**: no encoder-LN OOB, no token change.  They are the only encoder GELU
   sites above 1e-4 and cost encoder LN 0.12% rel_l2 → 0.019% mean / 0.14% max logit rel_l2;
   the report does not contradict leaving them as best effort.

Raw per-image approx reports: `$WORK/runs/approx/<image_id>.json` (private).  Superseded
`9d0df771` run: `$WORK/runs/approx_9d0df771/`.  Repro: `OMP_NUM_THREADS=4
$WORK/perseus/.venv/bin/python experiments/perseus_vit_gpt2/scripts/run_approx_holdout.py`.

