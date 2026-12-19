# Native HF / FP64 reference summary (ViT-GPT2)

Model: `nlpconnect/vit-gpt2-image-captioning` @ `dc68f91c06a1ba6f15268e5b9c13ae7a7c514084`; checkpoint sha256 `2605a69b760d0b218c3b5d2069ba070d28f279a16ce4bc87bf019b75a91553e6`
(safetensors `def53b3ba4e57333463ef83e581fbf94aadcec818bec4373b9db39d5babd6ea8`), tied LM head: True.

Environment: torch 2.16.0+cpu, transformers 5.27.1, processor ViTImageProcessorPil, tokenizer GPT2Tokenizer, CPU.  Run: 2026-12-19T12:18:16+08:00 → 2026-12-19T12:27:37+08:00.

Images: 48 ({'calibration': 32, 'validation': 8, 'test': 8}); HF generate ended with EOS on 48/48 images; HF generate matched the fixed-16 prefix on 48/48 and stopped at the first EOS on 48/48.

Greedy rule: BOS = EOS = 50256, do_sample=False, num_beams=1, full vocabulary, no suppression. `fixed16` ignores EOS and always runs 16 steps; `hf_generate` stops at EOS; the client truncates at the first EOS of the fixed-16 sequence.

## FP64 (weights.py) vs HF native (float32)

| stage | metric | value |
|---|---|---|
| pixels HF processor vs weights.preprocess_image | max abs | 5.937e-08 |
| pixels | mean rel_l2 | 5.731e-08 |
| encoder patch embedding | mean rel_l2 | 7.054e-07 |
| encoder pre-block embeddings | mean rel_l2 | 6.781e-07 |
| encoder 12 blocks | mean / max rel_l2 | 3.540e-06 / 6.069e-05 |
| encoder final LN | mean / max rel_l2 | 3.732e-06 / 3.256e-05 |
| cross K/V (per-layer worst) | mean / max rel_l2 | 5.670e-06 / 6.360e-05 |
| decoder logits (16 steps, 50257) | mean-step / max-step rel_l2 | 5.438e-07 / 1.809e-06 |
| decoder logits, all steps pooled | mean / max per-step rel_l2 | 5.438e-07 / 1.465e-05 |
| decoder logits | top1 agreement mean / min | 1.0000 / 1.0000 |
| decoder logits | mean top5 overlap | 1.0000 |
| FP64 greedy vs HF fixed-16 | identical token ids | 48/48 |

## Wall times (CPU, seconds per image; mean / median)

| stage | mean / median |
|---|---|
| HF AutoImageProcessor preprocessing | 0.010 / 0.006 |
| weights.preprocess_image | 0.002 / 0.002 |
| HF encoder forward | 0.381 / 0.175 |
| HF model.generate (EOS stop) | 2.472 / 1.216 |
| HF fixed-16 greedy loop (hooks on) | 2.183 / 1.500 |
| FP64 encoder (weights.py) | 1.361 / 1.158 |
| FP64 cross K/V | 0.168 / 0.108 |
| FP64 greedy 16 steps (one teacher-forced pass + rare fallback) | 1.536 / 0.854 |
| slow weights.greedy step-by-step verification (first image only) | 9.984 / 9.984 |
| save reference bundle | 0.250 / 0.226 |
| total per image (reference) | 8.780 / 6.709 |

## Per-image captions and FP64 agreement

| id | split | tag | HF generate caption | fixed-16 EOS step | FP64==HF | mean logits rel_l2 | worst enc block rel_l2 |
|---|---|---|---|---|---|---|---|
| coco_dog_000000053529 | validation | dog | a dog in a car looking out the window  | 10 | yes | 3.20e-07 | 5.20e-06 |
| coco_cat_000000039769 | validation | cat | a cat laying on a blanket next to a cat laying on a bed  | 15 | yes | 2.43e-07 | 2.35e-06 |
| coco_airplane_000000052017 | validation | airplane | a small airplane flying through the air  | 8 | yes | 3.38e-07 | 4.89e-06 |
| coco_food_000000029675 | validation | food | a hot dog with mustard and ketchup on a bun  | 12 | yes | 6.31e-07 | 2.12e-06 |
| places_building_apartment_building-outdoor_Places365_val_00015477 | validation | building | a large building with a large window  | 8 | yes | 7.50e-07 | 7.69e-06 |
| places_mountain_mountain_Places365_val_00019131 | validation | mountain | a mountain range with trees and mountains  | 8 | yes | 3.49e-07 | 2.76e-06 |
| places_beach_beach_Places365_val_00014416 | validation | beach | a beach with tents and cars on it  | 9 | yes | 4.13e-07 | 3.90e-06 |
| places_indoor_restaurant_Places365_val_00009792 | validation | indoor | a restaurant with tables and chairs and people  | 9 | yes | 9.05e-07 | 2.72e-05 |
| coco_dog_000000052891 | test | dog | a dog is playing with a frisbee on the beach  | 13 | yes | 1.97e-07 | 4.89e-06 |
| coco_cat_000000051008 | test | cat | a cat is sitting on a laptop computer  | 9 | yes | 6.17e-07 | 2.28e-06 |
| coco_car_000000009891 | test | car | a man is pushing a cart with a suitcase  | 10 | yes | 6.73e-07 | 6.78e-06 |
| coco_train_000000039670 | test | train | a train on a train track near a forest  | 10 | yes | 2.82e-07 | 2.69e-06 |
| coco_food_000000027696 | test | food | a pizza with cheese and tomatoes on a white plate  | 11 | yes | 2.89e-07 | 1.31e-06 |
| places_building_house_Places365_val_00013291 | test | building | a house with a bench and a white house  | 10 | yes | 3.63e-07 | 1.20e-06 |
| places_beach_beach_Places365_val_00030715 | test | beach | a surfboard is laying on the beach  | 9 | yes | 3.95e-07 | 1.85e-05 |
| places_indoor_bedroom_Places365_val_00020849 | test | indoor | a white and black cat sitting on a bed in a room  | 13 | yes | 6.23e-07 | 2.37e-06 |
| coco_dog_000000022192 | calibration | dog | a dog is laying on a bed with a stuffed animal  | 12 | yes | 3.86e-07 | 1.43e-06 |
| coco_dog_000000030494 | calibration | dog | a dog is walking through the woods  | 8 | yes | 3.75e-07 | 1.11e-05 |
| coco_dog_000000049269 | calibration | dog | a brown and white dog and a black and white horse  | 12 | yes | 3.53e-07 | 7.06e-06 |
| coco_dog_000000029393 | calibration | dog | a brown dog standing on a ledge near a patio  | 11 | yes | 1.97e-07 | 1.71e-06 |
| coco_cat_000000001675 | calibration | cat | a cat sitting on top of a microwave  | 9 | yes | 1.81e-06 | 4.16e-06 |
| coco_cat_000000025560 | calibration | cat | a cat sitting on top of a television set  | 10 | yes | 4.56e-07 | 1.35e-06 |
| coco_cat_000000049810 | calibration | cat | two cats sitting on a wooden bench  | 8 | yes | 5.83e-07 | 1.67e-06 |
| coco_cat_000000047121 | calibration | cat | a black cat drinking water from a white sink  | 10 | yes | 8.74e-07 | 2.37e-06 |
| coco_car_000000017627 | calibration | car | a street filled with cars and a bus  | 9 | yes | 4.16e-07 | 1.23e-06 |
| coco_car_000000054967 | calibration | car | a street with cars and a bus on it  | 10 | yes | 1.12e-06 | 5.63e-06 |
| coco_car_000000001532 | calibration | car | a highway with a car driving down it  | 9 | yes | 7.61e-07 | 6.07e-05 |
| coco_car_000000055150 | calibration | car | a woman sitting in a car with a bag of chips  | 12 | yes | 5.39e-07 | 1.50e-05 |
| coco_airplane_000000013348 | calibration | airplane | a large jetliner sitting on top of an airport tarmac  | 13 | yes | 2.92e-07 | 4.37e-06 |
| coco_airplane_000000022396 | calibration | airplane | a plane flying in the sky with a rainbow in the sky  | 13 | yes | 2.98e-07 | 5.66e-06 |
| coco_airplane_000000005477 | calibration | airplane | a large jetliner sitting on top of an airport tarmac  | 13 | yes | 3.33e-07 | 4.11e-06 |
| coco_train_000000042178 | calibration | train | a train yard with a lot of train tracks  | 10 | yes | 5.31e-07 | 7.56e-06 |
| coco_train_000000050165 | calibration | train | a train on a track near a grassy field  | 11 | yes | 6.70e-07 | 1.12e-06 |
| coco_train_000000049060 | calibration | train | a train on a train track with people standing around  | 11 | yes | 3.24e-07 | 1.69e-06 |
| coco_food_000000047112 | calibration | food | a pizza sitting on top of a white plate  | 10 | yes | 1.44e-06 | 5.65e-05 |
| coco_food_000000018575 | calibration | food | a plate of food with french fries and a sandwich  | 11 | yes | 2.63e-07 | 1.49e-06 |
| coco_food_000000054605 | calibration | food | a piece of cake on a plate with a glass of orange juice  | 14 | yes | 3.50e-07 | 4.43e-06 |
| coco_food_000000002587 | calibration | food | a banana and a bag of nuts on a table  | 11 | yes | 3.56e-07 | 1.38e-06 |
| places_building_house_Places365_val_00032725 | calibration | building | a white toilet sitting in front of a house  | 10 | yes | 4.61e-07 | 1.26e-06 |
| places_building_apartment_building-outdoor_Places365_val_00006871 | calibration | building | a building with a large window and a large window  | 11 | yes | 2.14e-07 | 1.24e-06 |
| places_building_office_building_Places365_val_00021172 | calibration | building | a building with a clock on the side of it  | 11 | yes | 2.49e-07 | 2.18e-06 |
| places_mountain_mountain_Places365_val_00021426 | calibration | mountain | a rock wall with a mountain range  | 8 | yes | 8.02e-07 | 1.76e-06 |
| places_mountain_mountain_Places365_val_00009166 | calibration | mountain | a rock wall with a dead animal on it  | 10 | yes | 4.52e-07 | 3.61e-06 |
| places_mountain_mountain_Places365_val_00024688 | calibration | mountain | a person standing on a field with a kite  | 11 | yes | 5.68e-07 | 7.38e-06 |
| places_beach_beach_Places365_val_00035416 | calibration | beach | a beach with a body of water and trees  | 10 | yes | 3.94e-07 | 2.70e-06 |
| places_beach_beach_Places365_val_00027464 | calibration | beach | a young boy standing on a body of water  | 10 | yes | 1.19e-06 | 1.27e-06 |
| places_indoor_living_room_Places365_val_00023558 | calibration | indoor | a living room with a couch, coffee table and a tv  | 13 | yes | 6.39e-07 | 2.96e-06 |
| places_indoor_kitchen_Places365_val_00011151 | calibration | indoor | a kitchen with a table and a refrigerator  | 9 | yes | 1.02e-06 | 1.15e-06 |

Per-image activation dumps (private, not committed): `$WORK/runs/ref/<image_id>/` — `pixels.npz`, `encoder_hf.npz`, `encoder_fp64.npz`, `cross_kv_hf.npz`, `cross_kv_fp64.npz`, `decoder_hf.npz`, `decoder_fp64.npz`, `meta.json`.  See `reference.py` for the tensor conventions.

