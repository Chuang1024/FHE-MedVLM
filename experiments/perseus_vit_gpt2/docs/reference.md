# Native / FP64 / approximation references and frozen image sets

Owner: native-ref (task-1).  Scope: `reference.py`, `metrics.py`, `data.py`,
`scripts/prepare_data.py`, `scripts/build_native_ref.py`, `tests/test_reference.py`,
`data/manifest.json`, `results/native_ref_summary.{json,md}`, `results/checkpoint_report.json`,
`results/approx_reference.md`.

This note records what was built, the conventions a consumer (encoder/decoder/calibration) must
match, and the numbers observed.  Raw activations and images live only on the server; everything
committed here is sanitized metadata.

## 1. Model and checkpoint

| item | value |
|---|---|
| model | `nlpconnect/vit-gpt2-image-captioning` |
| revision | `dc68f91c06a1ba6f15268e5b9c13ae7a7c514084` |
| `pytorch_model.bin` | 982,141,993 bytes, sha256 `2605a69b760d0b218c3b5d2069ba070d28f279a16ce4bc87bf019b75a91553e6` (verified) |
| `model.safetensors` | 1,136,397,016 bytes, sha256 `def53b3ba4e57333463ef83e581fbf94aadcec818bec4373b9db39d5babd6ea8` (verified; converted by lead) |
| tensors / params | 493 tensors, 302,959,128 params (`encoder.*`, `decoder.*`) |
| tied LM head | `decoder.lm_head.weight == decoder.transformer.wte.weight` bitwise (max_abs 0.0); both (50257, 768); the same storage in the bin, a clone in safetensors (safetensors refuses shared-storage aliases) |
| bin vs safetensors | all 493 tensors bitwise equal |

`reference.verify_checkpoint()` performs these checks; `results/checkpoint_report.json` is its
sanitized output.  The full report (private paths) is `$WORK/runs/ref/CHECKPOINT_REPORT_full.json`.

Runtime: CPU only, torch 2.16.0+cpu, transformers 5.27.1, safetensors 0.8.0, scipy 1.18.1,
Pillow 13.0.0, Python 3.12.3 (`$WORK/perseus/.venv`).  `VisionEncoderDecoderModel` loads as
`encoder: ViTModel`, `decoder: GPT2LMHeadModel`; the checkpoint's 24 legacy `masked_bias` buffers
are reported UNEXPECTED and ignored (they were unused buffers in old GPT-2); outputs match the
official model (captions and tokens are the expected ones, e.g. `coco_airplane_000000005477` →
"a large jetliner sitting on top of an airport tarmac ").

## 2. Preprocessing

`preprocessor_config.json`: `do_resize=true`, `size=224`, `do_normalize=true`,
`image_mean=image_std=[0.5,0.5,0.5]`, `resample=2`.  In transformers 5.27.1
`AutoImageProcessor.from_pretrained` resolves to `ViTImageProcessorPil` (torchvision is absent;
the PIL backend is the documented fallback) with `resample=2` = PIL **bilinear**, exactly
`weights.preprocess_image` (RGB, PIL BILINEAR 224×224, /255, (x-0.5)/0.5, channel-first).

Observed on the reference images: `pixel_values_hf` (f32) vs `pixels_weights` (f64)
max abs ≈ 5.9e-8, rel_l2 ≈ 9.0e-8 (float32 rounding only).  `weights.patch_rows` reproduces
`weights.image_rows` exactly.

## 3. Frozen image sets

Manifest: `data/manifest.json` (schema `medveil-vitgpt2-images/v1`, sha256
`94ef20f3babdae839bf49893016e8f4b79f45f053ce4dbad9161a10333525ffd`), mirrored at
`$WORK/datasets/vitgpt2/manifest.json`.  Images: `$WORK/datasets/vitgpt2/{calibration,validation,test}/<id>.jpg`
(raw source JPEGs, unmodified); 48/48 sha256/byte/dimension checks pass (`prepare_data.py --check`).

* **32 calibration, 8 validation, 8 test**, disjoint; every image carries a content tag and
  source annotation evidence.
* Content tags (48 total): dog 6, cat 6, car 5, airplane 4, train 4, food 6 (pizza×2, sandwich,
  cake, donut, hot dog), building 5 (house×2, apartment_building-outdoor×2, office_building),
  mountain 4, beach 4, indoor 4 (living_room, kitchen, restaurant, bedroom).
* Calibration covers all 10 tags; validation covers 8 tags incl. mountain; test covers 8 tags
  incl. building, beach, indoor.  Calibration is for fitting, validation for checking, test held
  out for the final evaluation.
* Sources (both fetched through `hf-mirror.com`; `images.cocodataset.org`, Wikimedia and
  `huggingface.co` are unreachable from the server):
  * `LibreYOLO/coco-val2017-mini500`, revision `6c5d8d10dab92cf6f2cd476e1d5509ab5786cb88`:
    a deterministic 500-image slice of COCO val2017 with official instance annotations
    (`annotations/instances_val2017_mini500.json`, sha256 `31c8e48b…`; snapshot kept under
    `$WORK/datasets/vitgpt2/sources/`).  Annotations are CC BY 4.0; each image keeps its
    Flickr license from the COCO `licenses` table (mostly CC BY-NC / BY-NC-SA, some CC BY/SA),
    recorded per image in the manifest.  Content tags come from COCO instance categories;
    "food" sub-tags are the COCO dish categories.
  * `rumenguin/places365-val`, revision `9cbdeadc785f7fe6ef39ba79e40d71a05d3a0db7`:
    Places365 validation images (256×256 JPEG, 100 per class).  HF dataset card declares MIT;
    upstream Places365 (Zhou et al., TPAMI 2017) is offered for non-commercial research and
    educational use and the images originate from Flickr.  Used here only as private research
    inputs under those terms, never redistributed.  Content tags come from the class directory
    (`house`, `apartment_building-outdoor`, `office_building`, `mountain`, `beach`, `living_room`,
    `kitchen`, `restaurant`, `bedroom`).
* Selection is deterministic (documented in the manifest): each pool is sorted and shuffled
  with `random.Random("medveil-vitgpt2-images/v1/" + pool)`; slots take candidates in frozen
  order.  COCO candidates must contain the target category and no other target category, with
  target boxes covering ≥ 4 % of the image (so a "dog" image is not a motorcycle photo with a
  tiny dog).  Candidate pools were reviewed as contact sheets and weak/misleading images were
  rejected before slot assignment; rejections and reasons are listed in
  `manifest["selection"]["visual_review_rejects"]` (e.g. a motorcycle shot labelled dog, a
  stop-sign shot labelled car, a horse-carriage shot labelled train, an orange-dominated shot
  labelled car, a fur close-up labelled cat, a bakery case labelled donut, a golf course labelled
  mountain, a harbour labelled beach, a night market labelled restaurant).
* Helper API: `data.load_manifest()`, `data.records(split)`, `data.iter_split(split)` →
  `(record, path)`, `data.image_path(id)`, `data.verify()`, `data.summary()`.
  `VITGPT2_DATA_ROOT` overrides the image root; `data.manifest_path()` prefers the server copy,
  then the committed sanitized copy.

## 4. Native HF reference bundle

Command (server, repo root): `$WORK/perseus/.venv/bin/python experiments/perseus_vit_gpt2/scripts/build_native_ref.py`
(default: validation, test, calibration; `--skip-existing` resumes; `--ids` for a subset;
`--checkpoint-only` verifies the checkpoint only).

Per image, `$WORK/runs/ref/<image_id>/` (private):

| file | contents (dtype) |
|---|---|
| `pixels.npz` | `pixel_values_hf` (3,224,224) f32; `pixels_weights` (3,224,224) f64; `patch_rows` (197,768) f64 |
| `encoder_hf.npz` | `patch_embed` (196,768) f32 — ViT conv output before CLS/position; `embeddings` (197,768) f32 — pre-block input; `block_00..block_11` (197,768) f32 — post-residual block outputs; `ln` (197,768) f32 — final encoder LayerNorm output |
| `encoder_fp64.npz` | same keys from weights.py: `patch_embed`, `embed` (197,768), `block_00..11`, `ln` (all f64) |
| `cross_kv_hf.npz` | `k_00..k_11`, `v_00..v_11` (197,768) f32 — GPT-2 cross K/V before head split, official HF head order, from a hook on `crossattention.c_attn` at decode step 0 (`out[:, :768]`, `out[:, 768:]`) |
| `cross_kv_fp64.npz` | same keys from `weights.cross_kv` (f64) |
| `decoder_hf.npz` | `generated_ids` (16,) i64; `step_input_ids` (16,) i64; `logits` (16,50257) f32; `input_embeds` (16,768) f32; `self_attn`, `cross_attn`, `mlp`, `block_out` (16,12,768) f32; `ln_f` (16,768) f32 |
| `decoder_fp64.npz` | `greedy_ids` (16,) i64; `logits_on_hf_prefix` (16,50257) f64; `logits_own_prefix` (16,50257) f64 |
| `meta.json` | image record, run info, array conventions, sequences/texts, per-stage metrics, timings, processor config |

Decoder step conventions: step `s` feeds `step_input_ids[s]` (BOS at s=0, then the previously
generated token).  `self_attn`, `cross_attn`, `mlp` are the sub-module outputs for the new token
before the residual add; `block_out` is the post-residual block output.  With
`block_in = input_embeds` for layer 0 and `block_out[l-1]` for deeper layers:
`after_self = block_in + self_attn`, `after_cross = after_self + cross_attn`,
`block_out = after_cross + mlp`.  `ln_f` is the decoder's final LayerNorm output, and
`logits = ln_f @ wte.T` (tied LM head).  Attention heads are contiguous 64-wide blocks (HF order),
no hidden padding (1024) and no Perseus head interleaving in this bundle — the cache stage maps
these to the encrypted layout.

`$WORK/runs/ref/RUN_META.json` records the run; the sanitized aggregate is
`results/native_ref_summary.json` (+ `results/native_ref_summary.md`).

### Greedy semantics (three sequences, all recorded)

* `hf_generate`: `model.generate(pixel_values=..., max_new_tokens=16, do_sample=False,
  num_beams=1, return_dict_in_generate=True, output_scores=True)`; stops at EOS (50256); its
  `scores` are the native logits per generated step.
* `fixed16`: manual incremental greedy loop (`use_cache=True`), argmax over all 50257 logits at
  every step, **never stops at EOS**; runs exactly 16 steps.  `eos_step` is the first index with
  token 50256 (or `null`), `client_ids_truncated_at_first_eos` keeps the EOS token and
  `client_caption` is the detokenized text before EOS (what the client shows).
* `fp64` greedy: `weights.py` decoder on the same prefixes (see §5).
* With this model HF `generate` matches the fixed-16 prefix and stops at its first EOS on every
  image; the aggregate records both counts.  `generate` scores equal the fixed-loop logits
  bit-for-bit on the shared steps.

## 5. FP64 reference and its equivalence

`run_fp64` uses only `weights.py` (`encoder_ref`, `cross_kv`, `decoder_ref`, `greedy`).

* Encoder: `weights.encoder_ref` (exact GELU via scipy erf, LN eps 1e-12) on
  `weights.image_rows(image)`; patch embedding for the comparison is
  `rows[1:] @ weights.patch_matrix + conv_bias`.
* Cross K/V: `weights.cross_kv(decoder_store, encoder_ln)`.
* Greedy decoder: because GPT-2 is causal, the logits at step `s` depend only on the prefix
  `[BOS] + tokens[:s]`.  One teacher-forced `weights.decoder_ref` call on the HF fixed-16
  sequence gives the FP64 logits on **all** HF prefixes at once (row `s` is step `s`); the
  per-row argmax is the FP64 greedy path.  If every argmax equals the HF token, the FP64 greedy
  sequence is the HF sequence and those rows are also the FP64 own-prefix logits; otherwise the
  first divergence is located and the FP64 path continues step-by-step on its own prefixes
  (recorded as `greedy_stepwise_used`).  The test verifies on `coco_airplane_000000005477` that
  (a) row `s` equals a step-by-step `decoder_ref` call on `[BOS]+ids[:s]` to <1e-9, and
  (b) the one-pass argmaxes equal the slow `weights.greedy` rule.  The reference run also runs
  the slow `weights.greedy` verification on its first image.
* This avoids 16 redundant cross-K/V projections per image: FP64 decoder time drops from
  ~13.6 s to ~4.5 s per image on CPU.

Metrics (`metrics.py`; `compare`, `logits_report`, `token_report`): `max_abs`, `rmse`,
`rel_l2 = ||cand-ref||_2/||ref||_2` over the flattened tensor (reference = HF / exact),
`rel_linf = max|cand-ref|/max|ref|`, `cosine`, non-finite counts; per logit vector/step top-1,
top-5 overlap, argmax margin (top1-top2); first divergence of token sequences.

Observed across all 48 images (full table in `results/native_ref_summary.md`; reference = HF
native float32):

| stage (FP64 vs HF native f32) | result (mean / worst) |
|---|---|
| pixels (processor vs `weights.preprocess_image`) | max abs 5.94e-8; rel_l2 mean 5.7e-8 |
| patch embedding | rel_l2 7.1e-7 |
| pre-block embeddings | rel_l2 6.8e-7 |
| 12 ViT blocks | mean-of-all 3.5e-6; worst block 6.1e-5 |
| encoder final LN | mean 3.7e-6; worst 3.3e-5 |
| cross K/V (per-layer worst) | mean 5.7e-6; worst 6.4e-5 |
| HF cross K/V hook vs weights formula on HF LN | 3.5e-7 (validates the mapping on `coco_airplane_000000005477`) |
| decoder logits (16 steps × 50257) | mean-step rel_l2 mean 5.4e-7, worst-image mean 1.8e-6; worst single step 1.5e-5; worst max_abs 3.8e-4 |
| top-1 agreement / mean top-5 overlap | 1.0 / 1.0 on every image |
| FP64 greedy vs HF fixed-16 | identical 16 ids on 48/48 images (no stepwise fallback used) |

Greedy sequences: every one of the 48 fixed-16 runs reaches EOS at a step between 8 and 15
(distribution 8:6, 9:8, 10:13, 11:9, 12:4, 13:6, 14:1, 15:1), so 16 steps is sufficient for all
48; HF `generate` matched the fixed-16 prefix and stopped at that first EOS on 48/48 images.
The two verifications against the slow step-by-step `weights.greedy` rule (first validation image
and the re-used airplane image) both agree.

### Wall times (CPU, real wall clock, shared server)

Per image mean / median seconds (`results/native_ref_summary.json` → `aggregates.timings_s`):

| stage | mean / median |
|---|---|
| HF AutoImageProcessor preprocessing | 0.010 / 0.006 |
| `weights.preprocess_image` | 0.002 / 0.002 |
| HF encoder forward | 0.381 / 0.175 |
| HF `model.generate` (EOS stop) | 2.472 / 1.216 |
| HF fixed-16 greedy loop with hooks | 2.183 / 1.500 |
| FP64 encoder (`weights.encoder_ref`) | 1.361 / 1.158 |
| FP64 cross K/V | 0.168 / 0.108 |
| FP64 greedy 16 steps (one teacher-forced pass) | 1.536 / 0.854 |
| save bundle (~90 MB per image) | 0.250 / 0.226 |
| total reference per image | 8.780 / 6.709 |

The max values are inflated by CPU contention with the other agents on the same server (e.g.
`generate` max 24.0 s, total max 39.7 s); the medians are the representative numbers.  The full
48-image run took 532 s (11.1 s/image) end to end including checkpoint verification and
warm-up.

## 6. Polynomial / fake-approximation reference

`reference.approx_reference(source, enc_configs=..., dec_configs=..., max_new=16,
stop_at_eos=False, use_cutmax=True, sites=("norm","softmax","gelu"), prefix_tokens=None,
tokenizer=None)` runs the float64 graph with Perseus' plaintext polynomial mirror
(`perseus.examples.gpt2.ref` + `perseus.impl.poly`) at the sites named by Perseus-format configs
(`perseus.impl.config.load_configs`):

* encoder config: `transformer.h.{b}.ln_1`, `.ln_2`, `.attn`, `.mlp.act`, `transformer.ln_f`;
* decoder config: the same for self-attention/MLP plus `.ln_x` (cross-attention LayerNorm) and
  `.xattn` (cross-attention softmax), and `cutmax` for the approximate argmax;
* a missing entry (or a site excluded from `sites`) runs the exact float64 function, so partial
  configs and ablations work; `prefix_tokens` teacher-forces the given 16 prefixes (one decoder
  pass), otherwise greedy decoding runs (argmax via `cutmax_ref` when available).
* Norm: centered `c_eff_sq(pos)` variance + calibrated Remez/Chebyshev inverse-sqrt + Newton
  (`LN_CHEB` env respected, default on).  GELU: THOR composite / Chebyshev series, including
  range-split `blocks`/`perm` configs.  Softmax: THOR exp + Goldschmidt per head (`kc = 197` for
  encoder/cross attention, `kc = t+1` for decode self-attention at query position `t`; `ref_keys`
  passed per head).  CutMax: `cutmax_ref` on the 50257 logits.
* Not modelled: CKKS noise, levels, bootstraps, packing/padding.  Folded weight conventions
  (`lnf_fold`, folded `ln_1`/`ln_2` shifts) are algebraically identical to the unfolded graph in
  the plaintext mirror (they only save ciphertext products), so the standard affine LayerNorm is
  used.

`approx_report(source, enc_configs=..., dec_configs=..., max_new=16, use_cutmax=True,
exact_tokens=None, kc1_exact=False)` compares the approximate graph against the exact FP64
reference: teacher-forced logit error on identical exact greedy prefixes, approx-greedy token
agreement, per-block encoder / encoder-LN / cross-K-V error, CutMax argmax + band behaviour and
per-site out-of-band counts on the approximate forward pass (calibration's criteria: norm
`z = c_eff_sq(pos) * var(x)` vs `[cheb_lo, cheb_hi]`; GELU `|u|` vs `xmax`; softmax scores vs
`[clip_lo, clip_hi]`).  `_configure_mirror_env` sets `SM_CHEB_GS=1` (when the configs carry
`recip_iters_cheb`), `LN_CHEB=1`, `SM_GS_FIRST=1`.

`scripts/run_approx_holdout.py` runs the 8 validation + 8 test images (one approximate encoder
pass reused for the greedy and teacher-forced decoder passes), writes the sanitized summary
`results/approx_reference.json`, markdown `results/approx_reference.md`, and raw per-image
reports under `$WORK/runs/approx/`.  Final configs: encoder sha256 `dab0fb86…`, decoder sha256
`98aafbce…` (calib-dev; `configs/encoder_configs.json`, `configs/decoder_configs.json`; hashes
are snapshotted before loading and re-checked after the run).

Final holdout result (16 images, 256 steps): 16/16 greedy token sequences identical (first
divergence none), per-step top-1 agreement 1.0 and top-5 overlap 1.0, CutMax 256/256 argmax
hits with band ratio ≤ 0.902 and no band overflow, 0 out-of-band values out of 366.6M checked;
logits rel_l2 mean 1.82e-4 (worst image-mean 3.01e-4, worst single step 3.15e-3, worst max_abs
0.094); encoder LN rel_l2 mean 9.0e-4 / max 1.64e-3, cross K/V worst 1.05e-3 / 3.08e-3.
Attribution on a validation image (`results/approx_reference_attribution.json`): decoder softmax
0.039% and decoder GELU 0.031% (h.3; h.2 now 0.010% after its degree-255 refit) dominate;
encoder GELU (h.6/h.10) gives 0.019% mean logits error and never an OOB or token change.  The
config history (BOS kc=1 fix, h.2 GELU degree-191→255) and closest band margins are recorded in
`results/approx_reference.md`; the earlier `9d0df771` run is archived privately under
`$WORK/runs/approx_9d0df771/`.  `results/approx_reference_smoke.json` keeps the earlier plumbing
smoke run on Perseus' shipped `vit_base`/`gpt2_base` configs (not calibrated for this model).

## 7. Tests

`tests/test_reference.py` (pytest or `python tests/test_reference.py` on the server):

* metrics definitions and edge cases;
* frozen manifest consistency, provenance fields, sha/size/dimension verification when the image
  root is mounted;
* checkpoint sha/tie/bin-vs-safetensors verification;
* preprocessing equality HF vs `weights.preprocess_image`;
* the full reference on `coco_airplane_000000005477`: pinned fixed-16 ids (lead-verified),
  EOS at step 13, HF generate prefix/stop, all tensor shapes/finiteness, per-stage tolerances,
  step-by-step vs one-pass FP64 logits, slow `weights.greedy` equivalence, saved bundle contents,
  residual-stream / LM-head reconstruction of the step-0 logits;
* approximation-reference smoke test: exact fallback equals `weights.py` to <1e-9, and the
  Perseus-config path (shipped `vit_base` blocks 0..4 + `gpt2_base` decoder) produces the exact
  tokens and the expected site counts; `approx_report` runs on the same configs.
* (separate, not in the unit test) `scripts/run_approx_holdout.py` on the final fitted configs:
  full 8 validation + 8 test holdout run in `results/approx_reference.json`.

Heavy tests skip when the checkpoint or frozen images are not present (e.g. on a laptop).
