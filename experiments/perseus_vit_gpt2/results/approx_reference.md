# Polynomial-approximation reference on the holdout sets (fitted configs)

Configs: encoder sha256 `dab0fb8615722dc83e97a465e0d8c26bb91ab6320bd6ed2e461311e04e73b0a1`, decoder sha256 `9d0df77125ba67484ded42eb95b4fa53c975bdfc84df4f7c7e267c93d70f4978` (Perseus-format; `perseus.impl.config.load_configs`).  Mirror env: {'SM_CHEB_GS': '1', 'LN_CHEB': '1', 'SM_GS_FIRST': '1', 'OMP_NUM_THREADS': '4'}; kc1_exact=False.
Model `nlpconnect/vit-gpt2-image-captioning` @ `dc68f91c06a1ba6f15268e5b9c13ae7a7c514084`; reference = exact FP64 (`weights.py`), candidate = approximate float64 graph (`reference.approx_report`); images = 16 ({'validation': 8, 'test': 8}); run 2026-12-19T12:47:38+08:00 → 2026-12-19T12:51:54+08:00 (256 s).

## Aggregate

| quantity | value |
|---|---|
| greedy tokens identical (16/16) | 16/16 |
| first divergence | none on 16/16 |
| per-step top-1 agreement (mean / min) | 1.0000 / 1.0000 |
| mean top-5 overlap | 0.9984 |
| encoder final LN rel_l2 (mean / max) | 9.018e-04 / 1.644e-03 |
| encoder worst block rel_l2 (mean / max) | 9.758e-04 / 2.790e-03 |
| cross K/V worst rel_l2 (mean / max) | 1.055e-03 / 3.081e-03 |
| logits rel_l2 per step (mean / max) | 0.0023 / 0.0060 |
| worst single-step logits rel_l2 | 0.0526 |
| logits max_abs (mean of per-image means / worst) | 0.102 / 0.997 |
| logits rel_l2 over all image-steps (mean / max) | 0.0023 / 0.0526 |
| per-step top-1 agreement minimum | 1.0000 |
| CutMax argmax hit rate (rows) | 1.0000 (256/256); misses 0 |
| CutMax band max ratio / max frac over | 0.903 / 0.000 |
| CutMax argmax tokens == exact | 16/16 |
| OOB encoder | 0/205690064 |
| OOB decoder (greedy pass) | 0/143905408 |
| OOB decoder (teacher-forced pass) | 0/17022208 |
| wall time per image (mean encoder / greedy / tf / total) | 7.4 / 6.7 / 0.6 / 15.9 s |

## Per image

| id | split | tag | token eq | mean logits rel_l2 | max step rel_l2 | top1 | enc LN rel_l2 | worst block | KV worst | CutMax hit/band | OOB (enc/dec) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| coco_dog_000000053529 | validation | dog | yes | 0.0060 | 0.0526 | 1.000 | 1.23e-03 | 1.01e-03 | 1.18e-03 | 1.00/0.81 | 0/0 |
| coco_cat_000000039769 | validation | cat | yes | 0.0012 | 0.0055 | 1.000 | 8.12e-04 | 5.89e-04 | 8.27e-04 | 1.00/0.80 | 0/0 |
| coco_airplane_000000052017 | validation | airplane | yes | 0.0016 | 0.0071 | 1.000 | 7.54e-04 | 9.21e-04 | 7.63e-04 | 1.00/0.80 | 0/0 |
| coco_food_000000029675 | validation | food | yes | 0.0013 | 0.0062 | 1.000 | 6.46e-04 | 4.44e-04 | 6.38e-04 | 1.00/0.80 | 0/0 |
| places_building_apartment_building-outdoor_Places365_val_00015477 | validation | building | yes | 0.0029 | 0.0191 | 1.000 | 7.70e-04 | 1.15e-03 | 7.66e-04 | 1.00/0.80 | 0/0 |
| places_mountain_mountain_Places365_val_00019131 | validation | mountain | yes | 0.0040 | 0.0452 | 1.000 | 6.28e-04 | 5.14e-04 | 6.32e-04 | 1.00/0.80 | 0/0 |
| places_beach_beach_Places365_val_00014416 | validation | beach | yes | 0.0017 | 0.0066 | 1.000 | 1.06e-03 | 8.50e-04 | 1.05e-03 | 1.00/0.80 | 0/0 |
| places_indoor_restaurant_Places365_val_00009792 | validation | indoor | yes | 0.0019 | 0.0145 | 1.000 | 1.64e-03 | 1.62e-03 | 3.08e-03 | 1.00/0.83 | 0/0 |
| coco_dog_000000052891 | test | dog | yes | 0.0011 | 0.0055 | 1.000 | 9.21e-04 | 7.62e-04 | 1.60e-03 | 1.00/0.82 | 0/0 |
| coco_cat_000000051008 | test | cat | yes | 0.0020 | 0.0078 | 1.000 | 7.69e-04 | 6.04e-04 | 7.56e-04 | 1.00/0.80 | 0/0 |
| coco_car_000000009891 | test | car | yes | 0.0020 | 0.0140 | 1.000 | 1.27e-03 | 2.79e-03 | 1.66e-03 | 1.00/0.85 | 0/0 |
| coco_train_000000039670 | test | train | yes | 0.0013 | 0.0052 | 1.000 | 8.79e-04 | 6.60e-04 | 8.80e-04 | 1.00/0.80 | 0/0 |
| coco_food_000000027696 | test | food | yes | 0.0015 | 0.0086 | 1.000 | 6.67e-04 | 4.68e-04 | 6.58e-04 | 1.00/0.90 | 0/0 |
| places_building_house_Places365_val_00013291 | test | building | yes | 0.0025 | 0.0164 | 1.000 | 8.11e-04 | 5.81e-04 | 8.04e-04 | 1.00/0.80 | 0/0 |
| places_beach_beach_Places365_val_00030715 | test | beach | yes | 0.0039 | 0.0363 | 1.000 | 7.41e-04 | 2.06e-03 | 7.55e-04 | 1.00/0.80 | 0/0 |
| places_indoor_bedroom_Places365_val_00020849 | test | indoor | yes | 0.0019 | 0.0065 | 1.000 | 8.27e-04 | 6.02e-04 | 8.18e-04 | 1.00/0.82 | 0/0 |

## Out-of-band ratios per site (aggregated over all holdout images)

### encoder: OOB 0/205690064 (ratio 0.00e+00)

No out-of-band values at any site.

### decoder (greedy pass): OOB 0/143905408 (ratio 0.00e+00)

No out-of-band values at any site.

### decoder (teacher-forced pass): OOB 0/17022208 (ratio 0.00e+00)

No out-of-band values at any site.

Per-site details for every site are in `results/approx_reference.json` → `aggregates.oob_per_site`.

