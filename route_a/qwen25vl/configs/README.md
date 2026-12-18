# Qwen2.5-VL / Lingshu-32B config, plan and calibration drafts

These are **field checklists and command drafts** for building the Perseus
artifacts; no fitted coefficients are shipped.  Everything here follows the
shipped files as templates:

* decoder: `python/perseus/configs/model/approximation/llama31_8b_n32_ctx512/configs.json`
  (decode) and `llama31_8b_n32_cheb1e-5_kc256s/configs.json` (prefill);
  loader `examples/llama/config.py:60-72`; calibration driver
  `examples/llama/calibrate.py`, `examples/llama/tune.py`;
* vision: `configs/model/approximation/vit_base_224/configs.json`;
  loader `impl/config.py:362-374` (GPT-2-style keys: `norm`, `softmax`,
  `softgelu`); fit code `calibrate/approximations/{norm,softmax,gelu}.py`,
  `examples/vit/refit_norm.py`, `examples/bert/calib.py`, `examples/bert/thor_erf.py`;
* plans: `bootstrap_placements/vit_b16_224/PLAN_CMD.txt`,
  `bootstrap_placements/llama31_8b_prefill128/PLAN_CMD.txt`,
  `examples/llama/make_plan.sh`, `examples/llama/window_plans.py`.

> Reminder from the audit: `perseus-calibrate` has **no** Qwen/Llama adapter and
> rejects SiLU (`calibrate/discovery.py:41-49,83-89`; `export.ADAPTERS` lacks
> both, `export.py:277-289`).  The decoder is fitted with the **Llama scripts**
> (after extending `hf.py` to select the Qwen decoder), the vision tower needs a
> **new calibrator** reusing the same collectors/fits.

## 1. Vision tower: `qwen25vl_vision_n32/configs.json` (GPT-2 loader keys)

Top level (mirrors `vit_base_224`): `model`, `norm`, `softmax`, `softgelu`, `meta`.

```
model: {n_layers: 32, n_embd: 1280, n_head: 16, n_inner: 3456}
norm:
  transformer.h.{b}.ln_1   # norm1, RMSNorm(1280), eps 1e-6
  transformer.h.{b}.ln_2   # norm2
  # plus a merger ln_q site (e.g. transformer.ln_f or a dedicated site)
  fields: {method: remez, kind: rmsnorm, eps: 1e-6, center_scale, inv_out_scale,
           cheb_coeffs, cheb_lo, cheb_hi, cheb_nr_iters, data_lo, data_hi}
  # fit_norm (calibrate/approximations/norm.py:32-207) + refit_norm_cheb
  # (examples/vit/refit_norm.py:74-126; examples/llama/calibrate.py:93-109).
  # Ranges are image-conditioned (calibration set of synthetic 224x224 images).
softmax:
  transformer.h.{b}.attn
  fields: clip_lo, clip_hi, input_scale, n_squarings, refinement_iters, poly_coeffs,
          cheb_coeffs, cheb_a/b, init_alpha/beta, refine_alpha/beta, denom_floor,
          gs_iters_scaled, gs_iters_refine_scaled, per_step_refine_iters, sm_kc_r,
          delta0/1/2, decode_window: 0, calib_T
  # Fit separately for the 28 window blocks (bidirectional, 64 keys: calib_T=64,
  # kc_max=64) and the 4 full blocks 7/15/23/31 (bidirectional, 256 keys).
softgelu:  # vision MLP is SwiGLU (silu); same shape as llama `silu` entries
  transformer.h.{b}.mlp.act
  fields: {method: thor_composite, xmax, thor_p1, thor_p2, ...}  # fit_silu
meta: {name: qwen25vl_vision, T: 256, ...}
```

The merger's GELU is **exact erf** (`nn.GELU()`, qwen_ref:138-141), not tanh:
fit it with `examples/bert/thor_erf.py:25-51` (exact-erf target) or a Chebyshev
series, and run it as a separate stage (`_gelu_blocks`/`gelu_joint` pattern of
`examples/gpt2/prefill.py:197-212`).  Do not reuse the tanh GELU fit.

## 2. Decoder: `qwen25vl_32b_n32/configs.json` (Llama loader keys)

Top level (mirrors `llama31_8b_n32_ctx512`): `model`, `norm`, `silu`, `softmax`,
`meta`; prefill adds `cutmax` only if the prefill plan runs CutMax (it does not —
CutMax is a separate tail/argmax plan, see §3).

```
model: {name: "lingshu-medical-mllm/Lingshu-32B", n_layers: 64, n_embd: 5120,
        n_head: 40, n_kv_head: 8, n_inner: 27648, vocab: 152064,
        rope_inv_freq: <1D theta=1e6, 64 freqs, only for the text-only path>,
        rms_norm_eps: 1e-6, residual_rotation: null,
        mrope_section: [16, 24, 24], rope_theta: 1000000.0}
norm: {layers.{b}.ln1, layers.{b}.ln2 for b in 0..63, lnf: <final norm>}
silu: {layers.{b}.mlp.act for b in 0..63}        # fit_silu, as llama
softmax: {layers.{b}.attn for b in 0..63}        # fit_softmax_llama, kc up to prefill T
meta: {T: <prompt length>, ...}
```

For the **prefill** config use the Llama prefill recipe (ref_keys on the
sink key, `exp_mask_fold`, `kc_max = prompt T`, `single_cheb_coeffs` on the
SiLU sites); for **decode** use ctx-window configs (`kc_max` = context bound;
the window plan files are `*_w16/_w128/...`, `defaults.WINDOWS`).
`cutmax` is fitted separately (`configs/approximation/gpt2_cutmax.yaml` is the
only shipped template; `calibrate/approximations/cutmax.py:111-170,201-233`).

## 3. Plan / runtime drafts

### 3.1 Vision (32 blocks + merger; 256 tokens, fixed)

* capture: `--fake --structure-only` + `capture_mags` equivalent on the CPU twin
  for one 224x224 image; `PF_LAYOUT=blocked`, `PF_LINEAR=pcmm`,
  `PF_ATTN=` (blocked attention; **not** `ccmm` — see design §1.5),
  `PF_GQA=0`, `PF_NCH=512`, `PF_PCMM_WBITS=16`, `PF_LAST_QUERY=0`.
* runtime sketch: `FIDESLIB_BTS_SHIFT=1 FIDESLIB_SPRU=64 SM_DEN_RECIP=1
  FIDESLIB_BTS_REAL=1 GELU_FOLD=1 LN_CHEB=1 SM_GS_FIRST=1 SM_PERIODIC=1
  SM_FOLD=1 FIDESLIB_BTS_SPARSE_B=1 FIDESLIB_ROT_KEY_BAND=32 KV_LANES=1
  CHEB_BSGS=1 QKV_LANES=1 BTS_MAX_INPUT_LEVEL=50 SM_HRS_PACK=1
  IMPL_DEAD_OPS=1 LADDER_RADIX_BITS=3 PF_LINEAR=pcmm PF_ACT_FOLD=1
  PF_GELU_JOINT=1 PF_JOINT_FORCE=1 PF_LAYOUT=blocked SM_CHEB_GS=1
  PF_CCMM_MERGE=1 PF_SM_UNPACK_FOLD=1 PF_SM_R_REFRESH=1 PF_SILU_SINGLE=1`
  (start from the `vit_b16_224` `PLAN_CMD.txt` and drop `PF_ATTN_PACK/BSGS`,
  `PF_SM_HPACK`, `PF_QKV_PACK`, `PF_LAST_QUERY` for the first working run; add
  them back only after the window mode patch).
* PCMM band shifts: `PF_PCMM_CALIB=...` fake run -> `pcmm_calib.json`; the plan
  then needs `PF_PCMM_CALIB_IN=pcmm_calib.json` (`pcmm.py:336-356`).
* plan recipe: start from `vit_b16_224` (32 blocks is 2.67x; 2048 hidden 2x).

### 3.2 Decoder prefill (prompt T; image rows + public text rows)

* `PF_LAYOUT=blocked PF_LINEAR=pcmm PF_GQA=1 PF_NCH=512 PF_ATTN=`
  (blocked GQA attention; CCMM's `attention_ccmm` only supports the Llama
  127+1 geometry, `ccmm_attn.py:57-59`, so do **not** set `PF_ATTN=ccmm` first).
* capture: `run_prefill --fake --tokens <T> --capture graphs/qwen_prefill<T>`
  under the same runtime; `capture_mags_prefill` equivalent.
* recipe: copy the Llama prefill recipe (`make_plan.sh:57-84`), change
  `PLAN_SPARSE_BTS_OUT`/`PLAN_SPARSE_SLOTS`? (`tH = 4096` differs from Llama's
  256; the sparse route switches must be re-derived — see §4).
* runtime: Llama prefill line minus `PF_PAGED*`/`PF_ATTN=ccmm` and with the
  new bias/QKV switches of the port.

### 3.3 Tail / CutMax (5 real tiles) and feedback

* LM head: K = 5 real tiles of N = 32768 (3 paired complex tiles for logits);
  `lm_tiles` already emits 3 complex tiles (`examples/llama/weights.py:418-444`).
* CutMax: `cutmax_argmax` loops K real tiles (`examples/gpt2/head.py:136-236`);
  paired `cutmax_argmax_packed` is K=2 only (`head.py:248-412`), so use 5 real
  tiles (or extend the paired path).  New `cutmax` fit; `lm_centre=1`; a
  tail/argmax plan like `gpt2_tfhe_argmax_*`/`gpt2_decode` (GPT-2 `make_plan.sh`
  `argmax` branch is the template).
* feedback (generation): GPT-2 only today (`run_generate.py`,
  `head.py:433-459`); Qwen is untied (`tie_word_embeddings: false`) so build
  `fb_tiles` from `model.embed_tokens.weight`, not `lm_head.weight`; no `wpe`;
  add the `block_0_feedback` plan stage; K=5 real tiles are not supported by
  the packed K=2 feedback builder.

## 4. Sparse-route / plan switches to re-derive (not copy-paste)

`PLAN_SPARSE_BTS_OUT` / `SPARSE_BTS_SLOTS` are keyed on `tH = t * H` of the
runtime geometry.  Qwen **decoder**: `Dims.tH = (32768/8192) * 64 = 4 * 64 =
256`; blocked prefill's head-group sub-geometry is `t_block * hg = 64 * 4 = 256`
as well.  That happens to equal Llama-3.1-8B's `8 * 32 = 256`, so the decoder's
`256,1` sparse slots can be the starting point (`make_plan.sh:44-50` derives
`TH` from `W.llama_dims(hf.config()).tH`, which gives 256 for Qwen too).
**Vision**: `Dims.tH = (32768/2048) * 16 = 16 * 16 = 256` (blocked head group:
`64 * 4 = 256`), whereas the shipped ViT example uses `Dims.gpt2` with
`tH = 32 * 16 = 512` and a plan built around `512` — do **not** copy ViT's
`512`; review `PLAN_SPARSE_BTS_OUT`, `SPARSE_BTS_SLOTS`,
`FIDESLIB_BTS_SPARSE_B_MAX` (`<= 1024`) and `LADDER_RADIX_BITS` against 256.
This is a plan-tuning item, not a correctness blocker.

## 5. Vision runner commands (server) and placeholder boundary

`run_vision.py` (server-only; see design §8.2 for the full walkthrough):

```bash
# structure-only capture on the CPU fake twin: synthetic weights + cloned placeholder
# configs + PF_PCMM_SHIFT=0.  Nothing here is an accuracy result.
$P -m route_a.qwen25vl.run_vision --fake --capture $RUN/graphs/qwen_vis_l1 \
    --layers 1 --synthetic --placeholder-configs --structure-only --all-rot-steps
$P -m route_a.qwen25vl.run_vision --fake --capture $RUN/graphs/qwen_vis_l8 \
    --layers 8 --synthetic --placeholder-configs --structure-only --all-rot-steps
$P -m route_a.qwen25vl.run_vision --mags $RUN/graphs/qwen_vis_l8 --layers 8 \
    --synthetic --placeholder-configs

# real weights + fitted configs: capture with magnitudes + NumPy-reference comparison
# (do NOT pass --structure-only with --check; the runner disables it with a note)
$P -m route_a.qwen25vl.run_vision --fake --capture $RUN/graphs/qwen_vis_l8_real \
    --layers 8 --checkpoint $CKPT --configs $CFG_VISION --check

# planned compile / GPU run (lead)
$P -m route_a.qwen25vl.run_vision --plan bootstrap_placements/qwen_vision --layers 32 \
    --checkpoint $CKPT --configs $CFG_VISION --compile-only
$P -m route_a.qwen25vl.run_vision --plan bootstrap_placements/qwen_vision --layers 32 \
    --checkpoint $CKPT --configs $CFG_VISION --check
```

* `--all-rot-steps` is a **fake-only debug** aid (loads every rotation key; the
  capture's `rot_steps.json` then lists 32k keys — do not use it for the capture
  you plan from).  The real rotation set is `vision.py:vision_rot_steps`.
* Placeholder configs: `vision.py:placeholder_configs()` clones RMSNorm/SiLU/
  softmax from `llama31_8b_n32_cheb1e-5_kc256s` and the exact-erf GELU from
  `vit_base_224`; `meta.placeholder=true`.  These are NOT calibrated on Qwen
  vision activations.
* PCMM band shifts: for structure set `PF_PCMM_SHIFT=0` (fake ignores the shift);
  for any real run produce `pcmm_calib.json` with entries `emb` and
  `b{0..31}.{qkv,out,gate_up,down}` (fake pass with `PF_PCMM_CALIB=<json>`; then
  `PF_PCMM_CALIB_IN=<json>`), or pass `--set PF_PCMM_SHIFT=<value>` for a first
  trial.

## 6. Decoder-prefill PCMM pooling runtime (design §8.1)

`pcmm_pool.py:pooled_runtime()` adds the two SANA levers to a plan's runtime:

```
PC_PCMM_WEIGHTS_PER_PROGRAM=1   PC_STC_CACHE_PER_PROGRAM=1
```

* They must be in the **process env before `Session(...)`** (`pcmm.rs:165-240`
  reads the first at `PcmmPlan::fit`); a plan's `runtime=` line is exported by
  `env.plan_runtime`/`export_env` (`examples/gpt2/env.py:163-180`), and these
  keys are not in `LOAD_BEARING_ENV`, so no plan re-cut is needed.
* **No `--graphs`** (`session.rs:1799-1801`): pooled weights and CUDA graphs are
  mutually exclusive; `PC_STC_CACHE_PER_PROGRAM=1` is likewise eager-only
  (`sana/planned.py:547-572`).
* Driver: `PooledLlamaPlannedPrefill` (decoder) or `QwenVisionPlannedPrefill`
  (vision) uploads stage b's `Program.pcmm_linears` before `Program.run` and
  evicts the rest (`stage_weights`); with `PC_PCMM_WEIGHTS_PER_PROGRAM=0` they
  fall back to the all-resident upload.
* Verified precedent: `bootstrap_placements/sana_t2i768/PLAN_CMD.txt` runtime
  contains both switches; SANA T2I measured 267 s / 76.7 GiB on the same GPU
  (README.md:44).
* First check on the server: `run.sess.pcmm_stats()["pooled"] is True`,
  `run.sess.mem_report`, device free per block; 1 block → 8/16/32/64 layers.

## 7. What `route_a/calibrate.py` (plaintext, numpy) contributes

The concurrent `route_a/calibrate.py` fits intervals and Chebyshev degrees for
`rsqrt`, `sigmoid`/`silu`, `softmax`/`exp`, `gelu` from the native oracle's
per-layer/head summaries, checks holdout out-of-range values and reports a
depth budget.  Use it to decide **ranges and degrees** (`lo/hi`, `xmax`,
`tail_quantile`, margin), then let the Perseus fitters (`fit_norm`,
`fit_softmax_llama`, `fit_silu`, `fit_cutmax_section`) produce the exact JSON
coefficients the runtime parses.  Keep both outputs: the native calibration
summary is the evidence for the range choice, the Perseus configs.json is what
the plan/compiler binds.
