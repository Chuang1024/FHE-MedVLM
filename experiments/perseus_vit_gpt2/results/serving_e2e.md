# ViT-GPT-2 encrypted serving (two processes, one client secret)

Model `nlpconnect/vit-gpt2-image-captioning` @ `dc68f91c06a1ba6f15268e5b9c13ae7a7c514084`; Perseus @ `fdf599841c78d27ac921aef655f67bef02f6ff79`; GPU `NVIDIA RTX PRO 6000 Blackwell Server Edition, 97887 MiB`. All runs pass: `True`.

All runs are two-process (one client, one secret-free evaluator) real CKKS runs; `errors` lists any failed client/evaluator checks (empty for every run below).

## one_token_airplane

- image: `coco_airplane_000000005477.jpg`; requested tokens: 1
- encrypted tokens: `[64]`
- text (truncated at first EOS, pos None): `a`
- tokens after EOS (server keeps running): `[]`
- FP64 comparison: `{"n_generated": 1, "n_ref": 1, "n_compared": 1, "agree": 1, "identical": true, "first_divergence": null, "first_token_match": true, "all": true, "eos": 50256, "eos_positions": []}`
- client checks pass: `True`; evaluator checks: `{"chain_shared": true, "encoder_no_secret": true, "decoder_no_secret": true, "xkv_states_432": true, "xkv_metas_match": true, "input_meta_contract": true, "decoder_frames": true, "decoder_steps": true}`
- errors: `[]`

| measurement | value |
|---|---|
| keygen (encoder phase) | 18.43327832221985 s, bundle 8.03 GiB |
| keygen (decoder phase) | 19.065773725509644 s, bundle 8.39 GiB |
| encrypt image rows | 0.07946085929870605 s, 25.00 MiB |
| encrypt BOS row | 0.025016307830810547 s, 6.25 MiB |
| encoder round-trip (run + 432 limb export) | 40.92475128173828 s |
| decoder round-trip (1 step(s)) | 6.155176401138306 s |
| client decrypt (all frames) | 0.04167461395263672 s |
| wall (client) | 394.6993193626404 s |

| pos | token | ref | hit | z_mass | z_off_max | logits KL | logits rel_l2 | top1 |
|---|---|---|---|---|---|---|---|---|
| 0 | 64 | 64 | True | 1.0000 | 4.92e-04 | 4.68e-05 | 0.00132 | 64 |

Server per step (median): forward 5.95 s, CutMax 0.19 s, feedback 0.00 s, total 6.13 s.

## sixteen_tokens_dog

- image: `coco_dog_000000052891.jpg`; requested tokens: 16
- encrypted tokens: `[64, 3290, 318, 2712, 351, 257, 1216, 271, 20963, 319, 262, 10481, 220, 50256, 64, 3290]`
- text (truncated at first EOS, pos 13): `a dog is playing with a frisbee on the beach `
- tokens after EOS (server keeps running): `[64, 3290]`
- FP64 comparison: `{"n_generated": 16, "n_ref": 16, "n_compared": 16, "agree": 16, "identical": true, "first_divergence": null, "first_token_match": true, "all": true, "eos": 50256, "eos_positions": [13]}`
- client checks pass: `True`; evaluator checks: `{"chain_shared": true, "encoder_no_secret": true, "decoder_no_secret": true, "xkv_states_432": true, "xkv_metas_match": true, "input_meta_contract": true, "decoder_frames": true, "decoder_steps": true}`
- errors: `[]`

| measurement | value |
|---|---|
| keygen (encoder phase) | 18.739490032196045 s, bundle 8.03 GiB |
| keygen (decoder phase) | 19.19828510284424 s, bundle 8.39 GiB |
| encrypt image rows | 0.0763709545135498 s, 25.00 MiB |
| encrypt BOS row | 0.02410292625427246 s, 6.25 MiB |
| encoder round-trip (run + 432 limb export) | 41.7340931892395 s |
| decoder round-trip (16 step(s)) | 44.45388317108154 s |
| client decrypt (all frames) | 0.3920462131500244 s |
| wall (client) | 448.9556076526642 s |

| pos | token | ref | hit | z_mass | z_off_max | logits KL | logits rel_l2 | top1 |
|---|---|---|---|---|---|---|---|---|
| 0 | 64 | 64 | True | 1.0010 | 9.04e-09 | 1.76e-05 | 0.000723 | 64 |
| 1 | 3290 | 3290 | True | 1.0010 | 4.91e-09 | 5.26e-06 | 0.00304 | 3290 |
| 2 | 318 | 318 | True | 0.5060 | 3.26e-01 | 2.64e-06 | 0.000218 | 318 |
| 3 | 2712 | 2712 | True | 0.8365 | 1.64e-01 | 0.037 | 0.123 | 2712 |
| 4 | 351 | 351 | True | 1.0010 | 4.69e-09 | 0.00631 | 0.0189 | 351 |
| 5 | 257 | 257 | True | 1.0010 | 1.06e-09 | 0.000907 | 0.0735 | 257 |
| 6 | 1216 | 1216 | True | 1.0010 | 3.10e-10 | 0.000636 | 0.0236 | 1216 |
| 7 | 271 | 271 | True | 1.0010 | 1.73e-08 | 5.95e-07 | 0.00158 | 271 |
| 8 | 20963 | 20963 | True | 1.0010 | 2.74e-10 | 6.95e-06 | 0.00291 | 20963 |
| 9 | 319 | 319 | True | 0.9417 | 5.83e-02 | 0.00248 | 0.019 | 319 |
| 10 | 262 | 262 | True | 1.0010 | 5.19e-09 | 0.000969 | 0.086 | 262 |
| 11 | 10481 | 10481 | True | 1.0010 | 2.05e-08 | 4.79e-05 | 0.0222 | 10481 |
| 12 | 220 | 220 | True | 1.0010 | 3.77e-09 | 5.14e-05 | 0.0175 | 220 |
| 13 | 50256 | 50256 | True | 1.0010 | 1.87e-09 | 1.57e-10 | 0.00754 | 50256 |
| 14 | 64 | 64 | True | 1.0010 | 2.05e-08 | 4.29e-05 | 0.00181 | 64 |
| 15 | 3290 | 3290 | True | 1.0010 | 6.96e-09 | 0.000125 | 0.00271 | 3290 |

Server per step (median): forward 2.33 s, CutMax 0.14 s, feedback 0.04 s, total 2.51 s.

## sixteen_tokens_cat

- image: `coco_cat_000000051008.jpg`; requested tokens: 16
- encrypted tokens: `[64, 3797, 318, 5586, 319, 257, 13224, 3644, 220, 50256, 64, 3797, 318, 5586, 319, 257]`
- text (truncated at first EOS, pos 9): `a cat is sitting on a laptop computer `
- tokens after EOS (server keeps running): `[64, 3797, 318, 5586, 319, 257]`
- FP64 comparison: `{"n_generated": 16, "n_ref": 16, "n_compared": 16, "agree": 16, "identical": true, "first_divergence": null, "first_token_match": true, "all": true, "eos": 50256, "eos_positions": [9]}`
- client checks pass: `True`; evaluator checks: `{"chain_shared": true, "encoder_no_secret": true, "decoder_no_secret": true, "xkv_states_432": true, "xkv_metas_match": true, "input_meta_contract": true, "decoder_frames": true, "decoder_steps": true}`
- errors: `[]`

| measurement | value |
|---|---|
| keygen (encoder phase) | 18.14952301979065 s, bundle 8.03 GiB |
| keygen (decoder phase) | 19.137240648269653 s, bundle 8.39 GiB |
| encrypt image rows | 0.08883261680603027 s, 25.00 MiB |
| encrypt BOS row | 0.024106264114379883 s, 6.25 MiB |
| encoder round-trip (run + 432 limb export) | 41.714149951934814 s |
| decoder round-trip (16 step(s)) | 43.67920708656311 s |
| client decrypt (all frames) | 0.485929012298584 s |
| wall (client) | 439.2173149585724 s |

| pos | token | ref | hit | z_mass | z_off_max | logits KL | logits rel_l2 | top1 |
|---|---|---|---|---|---|---|---|---|
| 0 | 64 | 64 | True | 1.0010 | 3.60e-08 | 3.56e-05 | 0.000696 | 64 |
| 1 | 3797 | 3797 | True | 1.0010 | 1.69e-08 | 3.92e-06 | 0.00344 | 3797 |
| 2 | 318 | 318 | True | 0.7067 | 2.90e-01 | 1.49e-06 | 0.000704 | 318 |
| 3 | 5586 | 5586 | True | 0.7806 | 2.19e-01 | 0.00689 | 0.0298 | 5586 |
| 4 | 319 | 319 | True | 1.0010 | 4.31e-08 | 0.00602 | 0.00993 | 319 |
| 5 | 257 | 257 | True | 1.0009 | 7.26e-08 | 0.00173 | 0.0072 | 257 |
| 6 | 13224 | 13224 | True | 1.0010 | 1.20e-08 | 0.00021 | 0.00449 | 13224 |
| 7 | 3644 | 3644 | True | 1.0010 | 2.05e-09 | 0.00106 | 0.00225 | 3644 |
| 8 | 220 | 220 | True | 1.0010 | 3.85e-09 | 0.000855 | 0.00503 | 220 |
| 9 | 50256 | 50256 | True | 1.0010 | 3.84e-09 | 1.32e-11 | 0.0214 | 50256 |
| 10 | 64 | 64 | True | 1.0010 | 9.79e-10 | 4.5e-05 | 0.00379 | 64 |
| 11 | 3797 | 3797 | True | 1.0010 | 1.20e-08 | 3.57e-05 | 0.00321 | 3797 |
| 12 | 318 | 318 | True | 1.0007 | 9.17e-06 | 0.00031 | 0.00057 | 318 |
| 13 | 5586 | 5586 | True | 0.7710 | 2.29e-01 | 0.00122 | 0.0274 | 5586 |
| 14 | 319 | 319 | True | 1.0010 | 1.32e-08 | 0.00951 | 0.244 | 319 |
| 15 | 257 | 257 | True | 1.0010 | 1.21e-09 | 0.00138 | 0.41 | 257 |

Server per step (median): forward 2.33 s, CutMax 0.14 s, feedback 0.04 s, total 2.51 s.

## zero_vision_dog

- image: `coco_dog_000000052891.jpg`; requested tokens: 16; **zero-vision ablation**: encrypted input and FP64 reference both use zero rows
- encrypted tokens: `[64, 1402, 2330, 6512, 318, 7348, 832, 262, 1633, 220, 50256, 64, 1402, 2330, 19401, 318]`
- text (truncated at first EOS, pos 10): `a small white bird is flying through the air `
- tokens after EOS (server keeps running): `[64, 1402, 2330, 19401, 318]`
- FP64 comparison: `{"n_generated": 16, "n_ref": 16, "n_compared": 16, "agree": 16, "identical": true, "first_divergence": null, "first_token_match": true, "all": true, "eos": 50256, "eos_positions": [10]}`
- client checks pass: `True`; evaluator checks: `{"chain_shared": true, "encoder_no_secret": true, "decoder_no_secret": true, "xkv_states_432": true, "xkv_metas_match": true, "input_meta_contract": true, "decoder_frames": true, "decoder_steps": true}`
- errors: `[]`

| measurement | value |
|---|---|
| keygen (encoder phase) | 18.611248254776 s, bundle 8.03 GiB |
| keygen (decoder phase) | 18.917692184448242 s, bundle 8.39 GiB |
| encrypt image rows | 0.07132649421691895 s, 25.00 MiB |
| encrypt BOS row | 0.022229671478271484 s, 6.25 MiB |
| encoder round-trip (run + 432 limb export) | 40.829726457595825 s |
| decoder round-trip (16 step(s)) | 44.302342891693115 s |
| client decrypt (all frames) | 0.4851062297821045 s |
| wall (client) | 439.63429141044617 s |

| pos | token | ref | hit | z_mass | z_off_max | logits KL | logits rel_l2 | top1 |
|---|---|---|---|---|---|---|---|---|
| 0 | 64 | 64 | True | 0.9998 | 6.44e-04 | 3.34e-05 | 0.000653 | 64 |
| 1 | 1402 | 1402 | True | 0.9933 | 6.90e-03 | 6e-06 | 0.00159 | 1402 |
| 2 | 2330 | 2330 | True | 0.9781 | 2.19e-02 | 7.41e-06 | 0.000681 | 2330 |
| 3 | 6512 | 6512 | True | 0.9164 | 7.67e-02 | 7.89e-05 | 0.00135 | 6512 |
| 4 | 318 | 318 | True | 1.0008 | 2.18e-06 | 0.00134 | 0.0026 | 318 |
| 5 | 7348 | 7348 | True | 0.9887 | 9.48e-03 | 0.0013 | 0.00718 | 7348 |
| 6 | 832 | 832 | True | 0.9990 | 1.37e-03 | 0.000194 | 0.00347 | 832 |
| 7 | 262 | 262 | True | 1.0010 | 7.36e-09 | 0.000154 | 0.00463 | 262 |
| 8 | 1633 | 1633 | True | 1.0009 | 2.86e-07 | 9.55e-05 | 0.00172 | 1633 |
| 9 | 220 | 220 | True | 1.0010 | 4.32e-10 | 2.21e-06 | 0.000775 | 220 |
| 10 | 50256 | 50256 | True | 1.0010 | 2.75e-10 | 2.32e-12 | 0.00369 | 50256 |
| 11 | 64 | 64 | True | 1.0007 | 2.70e-05 | 6.01e-06 | 0.00436 | 64 |
| 12 | 1402 | 1402 | True | 1.0009 | 2.97e-06 | 1.28e-05 | 0.00171 | 1402 |
| 13 | 2330 | 2330 | True | 0.9446 | 5.54e-02 | 2.66e-05 | 0.000261 | 2330 |
| 14 | 19401 | 19401 | True | 0.8891 | 1.11e-01 | 0.000453 | 0.0543 | 19401 |
| 15 | 318 | 318 | True | 1.0010 | 3.38e-08 | 0.0014 | 0.00481 | 318 |

Server per step (median): forward 2.34 s, CutMax 0.14 s, feedback 0.04 s, total 2.52 s.

## sixteen_tokens_dog_repeat

- image: `coco_dog_000000052891.jpg`; requested tokens: 16
- encrypted tokens: `[64, 3290, 318, 2712, 351, 257, 1216, 271, 20963, 319, 262, 10481, 220, 50256, 64, 3290]`
- text (truncated at first EOS, pos 13): `a dog is playing with a frisbee on the beach `
- tokens after EOS (server keeps running): `[64, 3290]`
- FP64 comparison: `{"n_generated": 16, "n_ref": 16, "n_compared": 16, "agree": 16, "identical": true, "first_divergence": null, "first_token_match": true, "all": true, "eos": 50256, "eos_positions": [13]}`
- client checks pass: `True`; evaluator checks: `{"chain_shared": true, "encoder_no_secret": true, "decoder_no_secret": true, "xkv_states_432": true, "xkv_metas_match": true, "input_meta_contract": true, "decoder_frames": true, "decoder_steps": true}`
- errors: `[]`

| measurement | value |
|---|---|
| keygen (encoder phase) | 18.63169288635254 s, bundle 8.03 GiB |
| keygen (decoder phase) | 19.107104301452637 s, bundle 8.39 GiB |
| encrypt image rows | 0.10652923583984375 s, 25.00 MiB |
| encrypt BOS row | 0.028649330139160156 s, 6.25 MiB |
| encoder round-trip (run + 432 limb export) | 40.7712185382843 s |
| decoder round-trip (16 step(s)) | 44.08805274963379 s |
| client decrypt (all frames) | 0.4856698513031006 s |
| wall (client) | 437.99771523475647 s |

| pos | token | ref | hit | z_mass | z_off_max | logits KL | logits rel_l2 | top1 |
|---|---|---|---|---|---|---|---|---|
| 0 | 64 | 64 | True | 1.0010 | 8.00e-09 | 1.78e-05 | 0.000684 | 64 |
| 1 | 3290 | 3290 | True | 1.0010 | 1.28e-09 | 2.94e-06 | 0.00261 | 3290 |
| 2 | 318 | 318 | True | 0.5016 | 3.24e-01 | 1.5e-06 | 0.000388 | 318 |
| 3 | 2712 | 2712 | True | 0.8202 | 1.80e-01 | 0.0385 | 0.125 | 2712 |
| 4 | 351 | 351 | True | 1.0010 | 1.81e-08 | 0.00862 | 0.0162 | 351 |
| 5 | 257 | 257 | True | 1.0010 | 7.07e-10 | 0.00101 | 0.0737 | 257 |
| 6 | 1216 | 1216 | True | 1.0010 | 1.22e-08 | 0.00064 | 0.0238 | 1216 |
| 7 | 271 | 271 | True | 1.0010 | 1.23e-08 | 5.53e-07 | 0.0017 | 271 |
| 8 | 20963 | 20963 | True | 1.0010 | 2.72e-10 | 7.44e-06 | 0.00262 | 20963 |
| 9 | 319 | 319 | True | 0.9412 | 5.88e-02 | 0.00275 | 0.019 | 319 |
| 10 | 262 | 262 | True | 1.0010 | 3.94e-09 | 0.000998 | 0.0725 | 262 |
| 11 | 10481 | 10481 | True | 1.0010 | 4.25e-09 | 5.92e-05 | 0.022 | 10481 |
| 12 | 220 | 220 | True | 1.0010 | 8.33e-10 | 5.41e-05 | 0.0157 | 220 |
| 13 | 50256 | 50256 | True | 1.0010 | 2.67e-09 | 1.94e-10 | 0.00844 | 50256 |
| 14 | 64 | 64 | True | 1.0010 | 2.44e-08 | 4.44e-05 | 0.00188 | 64 |
| 15 | 3290 | 3290 | True | 1.0010 | 3.56e-09 | 0.00014 | 0.00259 | 3290 |

Server per step (median): forward 2.33 s, CutMax 0.14 s, feedback 0.04 s, total 2.52 s.

## one_token_dog

- image: `coco_dog_000000052891.jpg`; requested tokens: 1
- encrypted tokens: `[64]`
- text (truncated at first EOS, pos None): `a`
- tokens after EOS (server keeps running): `[]`
- FP64 comparison: `{"n_generated": 1, "n_ref": 1, "n_compared": 1, "agree": 1, "identical": true, "first_divergence": null, "first_token_match": true, "all": true, "eos": 50256, "eos_positions": []}`
- client checks pass: `True`; evaluator checks: `{"chain_shared": true, "encoder_no_secret": true, "decoder_no_secret": true, "xkv_states_432": true, "xkv_metas_match": true, "input_meta_contract": true, "decoder_frames": true, "decoder_steps": true}`
- errors: `[]`

| measurement | value |
|---|---|
| keygen (encoder phase) | 18.462953090667725 s, bundle 8.03 GiB |
| keygen (decoder phase) | 18.839393615722656 s, bundle 8.39 GiB |
| encrypt image rows | 0.09123516082763672 s, 25.00 MiB |
| encrypt BOS row | 0.03051924705505371 s, 6.25 MiB |
| encoder round-trip (run + 432 limb export) | 40.61666131019592 s |
| decoder round-trip (1 step(s)) | 6.160285949707031 s |
| client decrypt (all frames) | 0.034134864807128906 s |
| wall (client) | 395.0905816555023 s |

| pos | token | ref | hit | z_mass | z_off_max | logits KL | logits rel_l2 | top1 |
|---|---|---|---|---|---|---|---|---|
| 0 | 64 | 64 | True | 1.0010 | 3.47e-08 | 1.83e-05 | 0.000699 | 64 |

Server per step (median): forward 5.96 s, CutMax 0.18 s, feedback 0.00 s, total 6.14 s.

## Comparisons

### dog_repeat_vs_dog

- tokens identical: `True`; text identical: `True`; ref tokens identical: `True`
- texts: `a dog is playing with a frisbee on the beach ` vs `a dog is playing with a frisbee on the beach `
- max logits KL: A `0.03849854302864375`, B `0.036959704409657464`; max rel_l2: A `0.12486982326707978`, B `0.12334242550801246`

| pos | token A/B | hit A/B | logits KL A / B | logits rel_l2 A / B | z_mass A / B |
|---|---|---|---|---|---|
| 0 | 64/64 | True/True | 1.78e-05 / 1.76e-05 | 0.000684 / 0.000723 | 1.0010 / 1.0010 |
| 1 | 3290/3290 | True/True | 2.94e-06 / 5.26e-06 | 0.00261 / 0.00304 | 1.0010 / 1.0010 |
| 2 | 318/318 | True/True | 1.5e-06 / 2.64e-06 | 0.000388 / 0.000218 | 0.5016 / 0.5060 |
| 3 | 2712/2712 | True/True | 0.0385 / 0.037 | 0.125 / 0.123 | 0.8202 / 0.8365 |
| 4 | 351/351 | True/True | 0.00862 / 0.00631 | 0.0162 / 0.0189 | 1.0010 / 1.0010 |
| 5 | 257/257 | True/True | 0.00101 / 0.000907 | 0.0737 / 0.0735 | 1.0010 / 1.0010 |
| 6 | 1216/1216 | True/True | 0.00064 / 0.000636 | 0.0238 / 0.0236 | 1.0010 / 1.0010 |
| 7 | 271/271 | True/True | 5.53e-07 / 5.95e-07 | 0.0017 / 0.00158 | 1.0010 / 1.0010 |
| 8 | 20963/20963 | True/True | 7.44e-06 / 6.95e-06 | 0.00262 / 0.00291 | 1.0010 / 1.0010 |
| 9 | 319/319 | True/True | 0.00275 / 0.00248 | 0.019 / 0.019 | 0.9412 / 0.9417 |
| 10 | 262/262 | True/True | 0.000998 / 0.000969 | 0.0725 / 0.086 | 1.0010 / 1.0010 |
| 11 | 10481/10481 | True/True | 5.92e-05 / 4.79e-05 | 0.022 / 0.0222 | 1.0010 / 1.0010 |
| 12 | 220/220 | True/True | 5.41e-05 / 5.14e-05 | 0.0157 / 0.0175 | 1.0010 / 1.0010 |
| 13 | 50256/50256 | True/True | 1.94e-10 / 1.57e-10 | 0.00844 / 0.00754 | 1.0010 / 1.0010 |
| 14 | 64/64 | True/True | 4.44e-05 / 4.29e-05 | 0.00188 / 0.00181 | 1.0010 / 1.0010 |
| 15 | 3290/3290 | True/True | 0.00014 / 0.000125 | 0.00259 / 0.00271 | 1.0010 / 1.0010 |

### zero_vision_vs_dog

- tokens identical: `False`; text identical: `False`; ref tokens identical: `False`
- texts: `a small white bird is flying through the air ` vs `a dog is playing with a frisbee on the beach `
- max logits KL: A `0.0014015326071375317`, B `0.036959704409657464`; max rel_l2: A `0.05427899855179259`, B `0.12334242550801246`

| pos | token A/B | hit A/B | logits KL A / B | logits rel_l2 A / B | z_mass A / B |
|---|---|---|---|---|---|
| 0 | 64/64 | True/True | 3.34e-05 / 1.76e-05 | 0.000653 / 0.000723 | 0.9998 / 1.0010 |
| 1 | 1402/3290 | True/True | 6e-06 / 5.26e-06 | 0.00159 / 0.00304 | 0.9933 / 1.0010 |
| 2 | 2330/318 | True/True | 7.41e-06 / 2.64e-06 | 0.000681 / 0.000218 | 0.9781 / 0.5060 |
| 3 | 6512/2712 | True/True | 7.89e-05 / 0.037 | 0.00135 / 0.123 | 0.9164 / 0.8365 |
| 4 | 318/351 | True/True | 0.00134 / 0.00631 | 0.0026 / 0.0189 | 1.0008 / 1.0010 |
| 5 | 7348/257 | True/True | 0.0013 / 0.000907 | 0.00718 / 0.0735 | 0.9887 / 1.0010 |
| 6 | 832/1216 | True/True | 0.000194 / 0.000636 | 0.00347 / 0.0236 | 0.9990 / 1.0010 |
| 7 | 262/271 | True/True | 0.000154 / 5.95e-07 | 0.00463 / 0.00158 | 1.0010 / 1.0010 |
| 8 | 1633/20963 | True/True | 9.55e-05 / 6.95e-06 | 0.00172 / 0.00291 | 1.0009 / 1.0010 |
| 9 | 220/319 | True/True | 2.21e-06 / 0.00248 | 0.000775 / 0.019 | 1.0010 / 0.9417 |
| 10 | 50256/262 | True/True | 2.32e-12 / 0.000969 | 0.00369 / 0.086 | 1.0010 / 1.0010 |
| 11 | 64/10481 | True/True | 6.01e-06 / 4.79e-05 | 0.00436 / 0.0222 | 1.0007 / 1.0010 |
| 12 | 1402/220 | True/True | 1.28e-05 / 5.14e-05 | 0.00171 / 0.0175 | 1.0009 / 1.0010 |
| 13 | 2330/50256 | True/True | 2.66e-05 / 1.57e-10 | 0.000261 / 0.00754 | 0.9446 / 1.0010 |
| 14 | 19401/64 | True/True | 0.000453 / 4.29e-05 | 0.0543 / 0.00181 | 0.8891 / 1.0010 |
| 15 | 318/3290 | True/True | 0.0014 / 0.000125 | 0.00481 / 0.00271 | 1.0010 / 1.0010 |

### dog_1tok_vs_airplane_1tok

- tokens identical: `True`; text identical: `True`; ref tokens identical: `True`
- texts: `a` vs `a`
- max logits KL: A `1.8326291085535708e-05`, B `4.6811048064920706e-05`; max rel_l2: A `0.0006994431891291481`, B `0.0013202922071415778`

| pos | token A/B | hit A/B | logits KL A / B | logits rel_l2 A / B | z_mass A / B |
|---|---|---|---|---|---|
| 0 | 64/64 | True/True | 1.83e-05 / 4.68e-05 | 0.000699 / 0.00132 | 1.0010 / 1.0000 |

