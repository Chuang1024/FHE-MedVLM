# RESULTS — MedVeil-I2T (ViT-GPT2 on Perseus)

**Status: in progress — real-CKKS end-to-end results are appended below as they are verified.**
Only measurements actually produced by the commands in this directory are reported here.
Rows marked “pending” have not been run yet.

## 0. Fixed artifacts

| item | value |
|---|---|
| model | `nlpconnect/vit-gpt2-image-captioning` @ `dc68f91c06a1ba6f15268e5b9c13ae7a7c514084` |
| checkpoint | `pytorch_model.bin` 982,141,993 B sha256 `2605a69b…153e6`; `model.safetensors` 1,136,397,016 B sha256 `def53b3b…6ea8`; tied LM head (bitwise equal) |
| Perseus | `fdf599841c78d27ac921aef655f67bef02f6ff79` (unmodified upstream; CUDA 13.2, Rust 1.99.1, n32/n32a4 128-bit preset) |
| data | frozen 32 calib / 8 val / 8 test natural images; manifest sha256 `94ef20f3…525ffd`; licences/hashes in `data/manifest.json`; images private |
| encoder config | sha256 `dab0fb86…b0a1` (25 norm, 12 softmax, 12 erf-GELU, xkv ranges) |
| decoder config | sha256 `98aafbce…0403` (37 norm, 24 softmax, 12 gelu_new, CutMax full 50257; lnf_fold=0) |
| calibration stats | sha256 `47573f35…ba85` |
| tokenizer | GPT2Tokenizer; BOS = EOS = decoder_start = 50256; full vocabulary; no suppression |

## 1. Four reference paths

| path | description | status |
|---|---|---|
| A | official HuggingFace `VisionEncoderDecoderModel` float32 | all 48 images, all intermediates refs (`$WORK/runs/ref`, private) |
| B | float64 mathematical reference (`weights.py`) | all 48; FP64 vs HF: logits rel_l2 mean 5.4e-7, worst step 1.5e-5; top1 48/48; greedy identical 48/48 |
| C | polynomial/fake plaintext approximation (same fitted configs) | 8 val + 8 test: 16/16 token sequences identical; logits mean rel_l2 0.0182%, worst step 0.315%; CutMax 256/256; OOB 0/366,617,680 |
| D | real CKKS on GPU (Perseus) | in progress below |

Reference/approx details: `docs/reference.md`, `docs/CALIBRATION.md`, `results/native_ref_summary.md`,
`results/approx_reference.md`, `results/calibration_stats.json`.

## 2. Model facts verified on the official checkpoint

- Encoder ViT-B/16, 224×224, 197 tokens (1 CLS + 196 patches), hidden 768, 12 layers, 12 heads,
  MLP 3072, LayerNorm eps 1e-12, exact GELU, learned positions; final LayerNorm output
  (197×768) is the GPT-2 cross-attention source. **No `enc_to_dec_proj` exists**; the only
  visual→text connection is each decoder layer's trained cross K/V.
- Decoder GPT-2 LM head with cross attention: hidden 768, 12 layers, 12 heads, MLP 3072,
  vocab 50257, LayerNorm eps 1e-5, `gelu_new`, tied LM head, learned positions, BOS/EOS 50256.
- Cross attention map: Q = `crossattention.q_attn`; K/V = `crossattention.c_attn`
  (2×768 outputs); LN = `ln_cross_attn`; out = `crossattention.c_proj`.
- Captions (native), examples: airplane 5477 → “a large jetliner sitting on top of an airport
  tarmac”; val dog 53529 → “a dog in a car looking out the window”; val cat 39769 → “a cat
  laying on a blanket next to a cat laying on a bed”; val hotdog 29675 → “a hot dog with
  mustard and ketchup on a bun”; test train 39670 → “a train on a train track near a forest”.
- 48/48 HF generates stop at EOS (steps 8–15); fixed-16 continues after EOS and the client
  truncates at the first EOS.

## 3. Real CKKS pipeline

All real runs used the compiled plans `plans/vitgpt2_encoder` (13 programs, 1,806 bootstraps,
480 registers) and `plans/vitgpt2_decoder` (16 programs including CutMax/feedback,
432 fixed cross states), the final configs (`dab0fb86…`, `98aafbce…`), `n32a4` chain, and a
single GPU (RTX PRO 6000 96 GB). Client and evaluator are separate processes over Unix sockets;
the evaluator never receives the image, pixels, secret or key material.

### 3.1 Encrypted ViT encoder (single-process planned check, airplane 5477)

`encoder_runner --plan plans/vitgpt2_encoder --image calibration/coco_airplane_000000005477.jpg --check`
(rc=0; `results/encoder_results.md` has the full table):

| item | value |
|---|---|
| stages / bootstraps / registers | 13 (12 ViT blocks + xkv) / 1,806 / 480 |
| compile (record/compile) | 33.3 s / 34.4 s |
| session setup | 16.5 s (keygen 6.9 s); total plan-side setup 170.0 s |
| **encoder forward (GPU)** | **28.45 s** |
| peak GPU memory | 60.95 GB (device free 34.89 GB; report total 60,952.3 MB) |
| block outputs vs FP64 | rel_l2 5.89e-4 (block 0) … 1.19e-3 (block 5), 1.06e-3 (block 11) |
| xkv K / V vs FP64 | **K rel_l2 1.222e-3** (max_abs 4.34e-3), **V 9.723e-4** (max_abs 1.57e-3) |
| xkv states | 432 = 12 layers × (4 K @ (28,1) + 32 V @ (28,2)), 2,420,736 real-key slots each |

### 3.2 Isolated client/evaluator runs (two processes, real CKKS)

Command (from `$REPO`, server environment):

```bash
RUN_DIR=$WORK/runs/serving/e2e_1tok_055848 TOKENS=1 \
  IMAGE=$WORK/datasets/vitgpt2/calibration/coco_airplane_000000005477.jpg THREADS=32 \
  CLIENT_WORK_DIR=/dev/shm/vitgpt2_client_1tok_055848 \
  bash experiments/perseus_vit_gpt2/scripts/run_e2e.sh
```

**1 encrypted token (airplane 5477) — PASS**

| quantity | value |
|---|---|
| evaluator checks | all 8 true (chain_shared, encoder_no_secret, decoder_no_secret, xkv_states_432, xkv_metas_match, input_meta_contract, decoder_frames, decoder_steps) |
| client checks | all 11 true (no-secret ×2, xkv 432, frames, 50257 logits, finite, CutMax==argmax, CutMax==logits argmax, tokens/text match FP64) |
| encrypted token | **64**; decrypted text “a” |
| FP64 token | 64 (1/1 identical; first_divergence none) |
| logits vs FP64 | **KL 4.68e-5**, rel_l2 1.32e-3, max_abs 0.115 (all 50257 logits decrypted) |
| CutMax z | z_mass 1.0000, z_off_max 4.92e-4, z_margin 0.9995; CutMax argmax == logits argmax == 64 |
| encoder phase | keygen 18.4 s (194 keys, 8.03 GiB); upload 11.1 s; server compile 66.0 s; load 78.9 s; **run 28.5 s**; export 432 limbs 12.3 s (4.85 GiB, level 22) |
| decoder phase | keygen 19.1 s (200 keys, 8.39 GiB); upload 11.9 s; compile 16.5 s; load 33.6 s; import limbs 13.7 s; **step fwd 5.95 s**, argmax 0.19 s |
| wire bytes | image 25.00 MiB (4 frames); BOS 6.25 MiB; decoder result 3.50 MiB (2 frames); bundles 8.03/8.39 GiB |
| memory | peak GPU ~79.4 GB (decoder), decoder free after setup 17.46 GB; host peak RSS 27.0 GB; evaluator held 4.85 GiB xkv limbs in host |
| wall | evaluator 389.1 s, client 395 s (includes both keygens, both compiles/setup, encoder run + export, decoder import + one step) |

The evaluator log shows `has_secret=False fhe_has_secret_key=False` and the decrypt probe
returning “refused: session holds no secret” for both phases; the client is the only process that
holds the 131,080-byte client secret, the image and the decrypted logits/z.

**16 encrypted tokens (test dog 52891) — PASS**

```bash
RUN_DIR=$WORK/runs/serving/e2e_16tok_060711 TOKENS=16 \
  IMAGE=$WORK/datasets/vitgpt2/test/coco_dog_000000052891.jpg THREADS=32 \
  CLIENT_WORK_DIR=/dev/shm/vitgpt2_client_16tok_060711 \
  bash experiments/perseus_vit_gpt2/scripts/run_e2e.sh
```

| quantity | value |
|---|---|
| encrypted tokens | **`[64, 3290, 318, 2712, 351, 257, 1216, 271, 20963, 319, 262, 10481, 220, 50256, 64, 3290]`** |
| decrypted text (truncated at first EOS) | **“a dog is playing with a frisbee on the beach ”** |
| EOS | position 13; steps 14 and 15 still executed (`[64, 3290]` after EOS); **no server-side EOS stop** |
| FP64 reference | identical 16/16, first divergence none; text identical |
| all logits | 50257 encrypted logits decrypted at every step; finite; CutMax argmax == logits argmax at 16/16 |
| per-step logits vs FP64 | KL 1.6e-10 … 3.70e-2; rel_l2 2.2e-4 … 0.123; max_abs 0.027 … 10.74 (near-tie steps) |
| CutMax z | z_mass 1.001 except pos 2 = 0.506, pos 3 = 0.837, pos 9 = 0.942 (soft feedback); all argmax correct |
| forward timing | median 2.33 s/token (pos 0 5.95 s), argmax 0.14 s, feedback 0.04 s; server median ~2.51 s/token |
| decoder round trip | 44.45 s client (32 result frames); decrypt total 0.39 s |
| keygen / bundles | enc 18.7 s / 8.03 GiB (194 keys); dec 19.2 s / 8.39 GiB (200 keys); uploads 12.2/12.4 s |
| evaluator | encoder compile 65 s, load 79 s, run 28.6 s, export 13.0 s; decoder compile 16.5 s, load 33.6 s, import 13.5 s; total 437 s |
| wall | client 449 s; evaluator 437 s (both includes keygen, compiles, setup, encoder + 16 steps) |
| memory | peak GPU ~79.4 GB (decoder); free after setup 17.46 GB; host peak RSS 27.0 GB; xkv limbs 4.85 GiB host |

This is the full P6/P7 result: a real CKKS 12-layer ViT + 12-layer cross-attentive GPT-2, 16
autoregressive encrypted steps, full 50257-vocabulary encrypted logits and encrypted CutMax
feedback, with exact token agreement to FP64. The EOS at step 13 is kept in the ciphertext output
and steps 14–15 continue; the client truncates the text at EOS after decryption.

### 3.3 Multi-image and zero-vision encrypted runs

**16 encrypted tokens (test cat 51008) — PASS** (`runs/serving/e2e_16tok_cat_061636`):

| quantity | value |
|---|---|
| encrypted tokens | **`[64, 3797, 318, 5586, 319, 257, 13224, 3644, 220, 50256, 64, 3797, 318, 5586, 319, 257]`** |
| text (truncated at first EOS) | **“a cat is sitting on a laptop computer ”** (EOS pos 9; steps 10–15 continue) |
| FP64 | identical 16/16; text identical; all 50257 logits decrypted; CutMax==argmax 16/16 |
| per-step logits vs FP64 | KL 1.3e-11 … 9.5e-3; rel_l2 5.7e-4 … 0.410 (pos 15); max_abs 0.065 … 7.63 |
| CutMax z | z_mass 0.707 (pos 2), 0.781 (pos 3), 0.771 (pos 13); all argmax correct |
| timing | encoder run 28.5 s, export 13.1 s; decoder import 13.6 s; 16 steps in 43.7 s round trip; wall 439 s |
| checks | evaluator all 8 true; client all 11 true |

The caption is **not** the one a human might guess from the filename: both the encrypted run,
the FP64 reference and the approximation reference produce “a cat is sitting on a laptop
computer”, confirming that the official model's own caption (not a hardcoded caption) is what the
pipeline returns.

**Independent-encryption repeat, dog 16 tokens — PASS** (`runs/serving/e2e_16tok_dog_repeat_063253`):
a second independent client encryption (fresh randomness) and fresh key bundles for the same dog
image produced the **identical token sequence and text**, EOS pos 13; 16/16 FP64 identical; all
50257 logits; CutMax==argmax. The `z_mass` / KL / rel_l2 profiles differ slightly from the first
run at the near-tie positions (pos 2: 0.506 vs 0.502; pos 3: 0.837 vs 0.820; pos 9: 0.942 vs
0.941) yet every argmax remains correct; worst steps are pos 3 (KL 0.037, rel_l2 0.123–0.125).
Wall 438 s; evaluator 424 s. Combined with the first run and the independent 1-token dog run, this
gives **three independent CKKS encryptions of the same image**.

**Zero-vision real-CKKS ablation (16 tokens) — PASS** (`runs/serving/e2e_16tok_zerovision_062509`,
`ZERO_VISION=1`): the client replaces the 197×768 image rows with exact zeros before encryption and
before the FP64 reference; the evaluator is unchanged.

| quantity | value |
|---|---|
| encrypted tokens | **`[64, 1402, 2330, 6512, 318, 7348, 832, 262, 1633, 220, 50256, 64, 1402, 2330, 19401, 318]`** |
| text | **“a small white bird is flying through the air ”** (EOS pos 10; steps 11–15 continue) |
| FP64 (zero rows) | identical 16/16, text identical; all 50257 logits; CutMax==argmax 16/16 |
| checks | evaluator all 8 true; client all 11 true; wall 440 s |
| comparison | identical to the **plaintext-approximation zero-vision** tokens/caption (`results/ablations.md`), and completely different from the dog baseline “a dog is playing with a frisbee on the beach” |

This is the real-CKKS experiment C: the caption is driven by the visual cross caches, not by the
prompt/BOS (which is always 50256) or a hardcoded caption.

**Independent 1-token dog run and `run.sh` entry point — PASS** (`runs/serving/e2e_1tok_dog_064138`,
`runs/serving/20261219_064853_t1`): two further independent encryptions of the dog image both
returned token 64 = FP64 (“a”); KL 1.83e-5 / rel_l2 6.99e-4 and KL 1.77e-5 / rel_l2 7.77e-4; wall
395 s and 393 s. The second of these was launched through the top-level entry point
`bash experiments/perseus_vit_gpt2/run.sh --image ... --max-new-tokens 1 --backend perseus --encrypted`,
verifying that interface end to end. Together, the dog image has **four independent encryptions**
(two 16-step runs and two 1-token runs), all consistent with each other and FP64.

### 3.4 Resource measurements

| metric | measured value |
|---|---|
| peak GPU memory | **~79.4 GB** (16-token decoder; session report 78,803 MB + context); encoder 60.95 GB; decoder free after setup 17.46 GB |
| peak host CPU memory | evaluator RSS **27.6 GB**, client RSS **5.1 GB** (sampled at 1 s during dog repeat); cgroup memory peak **51.8 GiB** (includes tmpfs/page cache); host `used` ~59 GiB of 1 TB; 120 GiB cgroup limit; no OOM |
| peak disk | work volume 27/50 GB; root 12/30 GB; `/dev/shm` 8.1 GiB (client key bundle); total high-water ~47 GB; no disk pressure |
| host memory held by xkv limbs | 4.85 GiB (evaluator, between phases) |
| key bundles | encoder 8.03 GiB (194 keys), decoder 8.39 GiB (200 keys) |
| input ciphertexts | image 25.00 MiB (4 frames; 26,218,312 B); BOS 6.25 MiB (6,554,577 B) |
| decoder output | 56.01 MiB (32 frames: 16 logits + 16 CutMax z; 58,728,992 B) |
| wire traffic | phase 1: client→server 8.65 GB (bundle) + 25 MiB image; server→client 25 KB metadata; phase 2: client→server 9.01 GB (bundle) + 6.25 MiB BOS; server→client 56.01 MiB |
| bootstraps | encoder 1,806; decoder per-token ~229 (block_0 17, blocks 1–11 15–20, tail 12, CutMax 2+12, feedback 17); 16-step total ~3,664 |
| rotation keys / PCMM | encoder 80 rotation keys, 50 PCMM linears; decoder 103 rotation keys |
| setup timing | encoder keygen 18.7 s + upload 12.2 s + server load 81.5 s + compile 65 s; decoder keygen 19.2 s + upload 12.4 s + load 34.0 s + compile 16.5 s |
| E2E wall | 1-token airplane 395 s; 16-token dog 449 s (evaluator 437 s); 16-token cat 439 s; zero-vision 440 s; dog repeat 438 s; dog 1-token (see `serving_e2e.md`) |
| CPU↔GPU transfer / exact c×c, c×p, rotation counts per token | **not instrumented** (not measured); bootstrap counts and rotation-key counts are measured |

## 4. Ablations (plaintext-approximation graph; real-CKKS multi-image/zero-vision above)

`scripts/run_ablations.py` runs the fitted polynomial-approximation float64 graph (same configs as
the CKKS plans; **not** encrypted) on test dog 52891 / test cat 51008; full JSON:
`results/ablations.json` and `results/ablations.md`.

| case | tokens | caption |
|---|---|---|
| baseline dog | dog sequence | “a dog is playing with a frisbee on the beach ” |
| baseline cat | cat sequence | “a cat is sitting on a laptop computer ” |
| **zero vision** (encoder rows = 0) | different | “a small white bird is flying through the air ” |
| **mismatch**: dog image, cat cross caches on layers 6–11 | cat sequence | “a cat is sitting on a laptop computer ” |
| **mismatch**: dog image, cat cross caches on all layers | cat sequence | “a cat is sitting on a laptop computer ” |
| repeated dog ×3 | identical | identical |

Interpretation: the decoder does consume the visual cross caches (zeroing the vision changes the
caption; stale cat caches dominate the dog image and reproduce the cat caption), and the reference
path is deterministic across repeats. Real-CKKS repeats: the dog image was encrypted independently
three times (two 16-step runs + one 1-token run), with identical tokens/text on the two 16-step
runs; the airplane 1-token image was also encrypted three times, with token 64 on every run that
reached client decryption. A real-CKKS stale-cache swap was **not** run
because the evaluator intentionally discards the encoder's cache at the end of the phase; mismatch
is therefore evidenced at the approximation/reference level, while real CKKS covers multi-image
and zero-vision dependence.

## 5. Required tables

### 5.1 Stage table

“计入” means the stage ran inside the real-CKKS stage named in the same row but was not separately
timed/decrypted (the engine does not expose per-block plaintext on the server by design). Peak GPU
is the session peak: encoder 60.95 GB, decoder 79.4 GB.

| 阶段 | 是否完成 | 真实CKKS | 耗时 | 峰值显存 | 数值误差 |
|---|---|---|---|---|---|
| Patch Embedding | 是 | 是（编码器阶段内，未单独解密） | 计入 28.45 s | 60.95 GB | FP64 vs HF patch embedding rel_l2 7.05e-7（参考）；真实 CKKS 未单独解密 |
| ViT Block 0 | 是 | 是 | 计入 28.45 s | 60.95 GB | rel_l2 **5.89e-4**, max_abs 4.38e-3 |
| 完整 ViT (12 blocks) | 是 | 是 | **28.45 s** | 60.95 GB | 各 block rel_l2 5.89e-4–1.19e-3；xkv K 1.22e-3 / V 9.72e-4 |
| Cross KV Projection | 是 | 是（xkv stage 12） | 计入 28.45 s | 60.95 GB | **K rel_l2 1.222e-3**, **V 9.723e-4**；432 states |
| Encoder-Decoder Handoff | 是 | 是 | export 12.3 s + import 13.7 s | 60.95 → 79.4 GB | 432 个密文状态 4.85 GiB limbs 传输；xkv_metas 一致；无额外明文 |
| Decoder Block 0 | 是 | 是（整步内，未单独解密） | 计入每 token | 79.4 GB | 未单独解密；由整步 logits / token 结果覆盖 |
| 完整 GPT-2 (12 blocks) | 是 | 是 | fwd 中位 **2.33 s/token**（首 token 6.27 s） | 79.4 GB | 每步 logits vs FP64：KL 1.6e-10–0.037；见逐 token 表 |
| LM Head | 是 | 是 | 计入 fwd | 79.4 GB | **全部 50257 logits** 每步解密；KL 1.6e-10–0.037 |
| 密文 Argmax | 是 | 是 | argmax 中位 0.14 s | 79.4 GB | CutMax==logits argmax **16/16**；z_mass 0.506–1.001 |
| 4 Token 生成 | 是 | 是 | server 累计 14.17 s（导入后） | 79.4 GB | 前 4 token 与 FP64 一致 |
| 8 Token 生成 | 是 | 是 | server 累计 24.22 s | 79.4 GB | 前 8 token 与 FP64 一致 |
| 16 Token 生成 | 是 | 是 | server 累计 **44.39 s**；整轮 E2E **449 s** | 79.4 GB | **16/16 token 一致；文本一致；无分歧** |

The 4/8/16 rows are real prefixes of the same 16-step run (not separate runs); a dedicated 1-token
run (airplane 5477) also passed. 2-token prefix: server cumulative 9.05 s, both tokens match FP64.

### 5.2 Generated text comparison

| 测试图片编号 | 原生明文输出 (HF / FP64) | CKKS 输出 | Token 一致率 | 首次分歧位置 |
|---|---|---|---|---|
| calibration `coco_airplane_000000005477` | “a large jetliner sitting on top of an airport tarmac” (16 tokens) | “a” (1-token run) | 1/1 | 无（仅首 token 对比） |
| test `coco_dog_000000052891` | “a dog is playing with a frisbee on the beach ” (16 tokens) | **identical** (two independent CKKS encryptions) | **16/16** | 无 |
| test `coco_cat_000000051008` | “a cat is sitting on a laptop computer ” (16 tokens) | **identical** | **16/16** | 无 |
| test dog, **zero-vision ablation** | zero-row FP64: “a small white bird is flying through the air ” | **identical** (real CKKS) | **16/16** | 无 |

All captions come from the official model's own output; nothing is hardcoded. The test dog and cat
captions in particular are what both HF and FP64 produce for those images (test cat is “a cat is
sitting on a laptop computer”, not a human guess).
