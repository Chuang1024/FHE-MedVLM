# Plaintext-approximation ablations

Fitted polynomial-approximation graph on float64 (same configs as the CKKS plans); **not** the
encrypted GPU pipeline. Real-CKKS evidence is in `results/serving_e2e.*` (multi-image, zero-vision,
1-token repeats).

Images: `coco_dog_000000052891.jpg` (dog) and `coco_cat_000000051008.jpg` (cat); max_new=16.

| case | tokens (first EOS-truncated caption) | eos_pos | caption |
|---|---|---|---|
| baseline_dog | `[64, 3290, 318, 2712, 351, 257, 1216, 271, 20963, 319, 262, 10481, 220, 50256, 64, 3290]` | 13 | 'a dog is playing with a frisbee on the beach ' |
| baseline_cat | `[64, 3797, 318, 5586, 319, 257, 13224, 3644, 220, 50256, 64, 3797, 318, 5586, 319, 257]` | 9 | 'a cat is sitting on a laptop computer ' |
| zero_vision | `[64, 1402, 2330, 6512, 318, 7348, 832, 262, 1633, 220, 50256, 64, 1402, 2330, 19401, 318]` | 10 | 'a small white bird is flying through the air ' |
| mismatch_layers_6_11_cat_caches_on_dog | `[64, 3797, 318, 5586, 319, 257, 13224, 3644, 220, 50256, 64, 3797, 318, 5586, 319, 257]` | 9 | 'a cat is sitting on a laptop computer ' |
| mismatch_all_layers_cat_caches_on_dog | `[64, 3797, 318, 5586, 319, 257, 13224, 3644, 220, 50256, 64, 3797, 318, 5586, 319, 257]` | 9 | 'a cat is sitting on a laptop computer ' |
| repeat_dog_2 | `[64, 3290, 318, 2712, 351, 257, 1216, 271, 20963, 319, 262, 10481, 220, 50256, 64, 3290]` | 13 | 'a dog is playing with a frisbee on the beach ' |
| repeat_dog_3 | `[64, 3290, 318, 2712, 351, 257, 1216, 271, 20963, 319, 262, 10481, 220, 50256, 64, 3290]` | 13 | 'a dog is playing with a frisbee on the beach ' |

Summary: {
 "dog_caption": "a dog is playing with a frisbee on the beach ",
 "cat_caption": "a cat is sitting on a laptop computer ",
 "zero_vision_caption": "a small white bird is flying through the air ",
 "zero_vision_same_as_dog": false,
 "zero_vision_same_as_cat": false,
 "mismatch_mixed_changed": true,
 "mismatch_mixed_caption": "a cat is sitting on a laptop computer ",
 "mismatch_full_stale_equals_cat": true,
 "mismatch_full_stale_caption": "a cat is sitting on a laptop computer ",
 "repeat_dog_identical": true
}
