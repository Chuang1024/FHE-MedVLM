# HANDOFF — MedVeil-I2T (Perseus ViT-GPT2)

Updated: 2026-12-19 12:44 (Asia/Shanghai). Private server paths are intentionally written
here as `$WORK`; the real path is in the server-only `$WORK/private/HANDOFF_private.md`.

## Environment

- Single RTX PRO 6000 Blackwell 96 GB; 208 vCPU host, cgroup CPU quota 25 cores, cgroup memory
  120 GiB; 30 GB root + 50 GB `$WORK` (80 GB total). Driver 595.71.05; preinstalled CUDA 12.8.
- Perseus commit `fdf599841c78d27ac921aef655f67bef02f6ff79` (upstream untouched); CUDA Toolkit
  13.2 at `/usr/local/cuda-13.2`; Rust 1.99.1; Python 3.12; Perseus venv with torch 2.16.0+cpu,
  transformers 5.27.1, safetensors 0.8.0, scipy 1.18.1; `perseus._pc` built and verified with
  real GPU CKKS encrypt/square/rotate/decrypt (sum-of-squares matched).
- Perseus source/venv at `$WORK/perseus`; official model snapshot at
  `$WORK/weights/hf_vit_gpt2_dc68f91` (revision `dc68f91c06a1ba6f15268e5b9c13ae7a7c514084`;
  bin sha256 `2605a69b…`; converted `model.safetensors` sha256 `def53b3b…`; tied LM head true).
- Default LD_LIBRARY_PATH for `_pc`: `/usr/local/cuda-13.2/lib64`.

## Verified milestones

1. **Official reference / data (done, task-1)**: frozen 32/8/8 image split (manifest sha256
   `94ef20f3…`), 48 reference bundles in `$WORK/runs/ref/`; FP64 vs HF: encoder LN rel_l2
   ≤3.3e-5, logits mean 5.4e-7 / worst step 1.5e-5, top1 48/48; FP64 greedy == HF fixed-16 on
   48/48; EOS at steps 8–15, so 16 steps always suffice. Airplane 5477 caption:
   `a large jetliner sitting on top of an airport tarmac`.
2. **Weights mapping / preprocessing (done)**: `weights.py`; HF ViTImageProcessor pixels match
   within 6e-8; encoder_ref rel_l2 1.16e-6; decoder_ref rel_l2 3.2e-7 vs HF (airplane).
3. **Fake ViT encoder (done)**: 12 blocks + xkv; PF_NCH=1024, PF_LAST_QUERY=0; on airplane
   5477: blocks rel_l2 4.5e-4–9.2e-4; final 197×768 affine output rel_l2 7.3e-4; xkv K rel_l2
   6.5e-4 / V 6.0e-4 over 2.42M real-key slots; 12 layers × (4 K + 32 V) = 432 states.
4. **Fake GPT-2 decoder (done)**: 16/16 tokens identical to FP64 on airplane 5477 with the
   final fitted config (all 50257 logits, CutMax==argmax, z_mass 0.9998–1.0, KL 2.4e-9–1.1e-3,
   rel_l2 1.7e-3–3.8e-2); EOS at pos 13 kept and steps 14–15 continued.
5. **Calibrated configs (done)**: `configs/encoder_configs.json` (25 norm, 12 softmax,
   12 erf-GELU; GELU deg ≤191, one best-effort 9e-4 at h.6) and
   `configs/decoder_configs.json` (37 norm, 24 softmax incl. SM_CHEB_GS design, 12 gelu_new,
   refit CutMax 50257, lnf_fold=0). Fitted on frozen calibration split.
6. **Frozen encoder capture (done)**: `$WORK/plans/graphs/vitgpt2_encoder_197` (block_0..12,
   capture_config chain preset n32a4, 197 keys, 256 rows, 580k nodes); magnitude fill with
   1 calibration image running.

## In progress / next actions

- Finish `--capture-mags` (1 image, upstream safety margin 2) -> build encoder plan
  (`scripts/build_plans.sh encoder`; Whisper encoder recipe + PF_NCH=1024 + PF_LAST_QUERY=0,
  `PLAN_MAG_SAFETY_STEPS` = blk11.attn:8 + blk0..10.attn.softmax:4). `rd=` pass may be skipped
  for the first working plan (`SKIP_RD=1`).
- Capture decoder graph (`$WORK/runs/graphs/vitgpt2_decoder`, entry 26:2, pos 0, runtime template
  `whisper_base_en_dec_500`, cross_metas from encoder plan) -> build decoder plan
  (`vitgpt2_decoder`; blocks + argmax + feedback) -> compile-only.
- Real CKKS: encoder real run -> export xkv limbs -> decoder real 1-token and 16-step runs.
- Client/evaluator isolated two-process run (serving-dev), multi-image test, ablations, metrics,
  docs/results, final commit/push.

## Known constraints / facts

- Upstream ViT plan `vit_b16_224` uses PF_LAST_QUERY=1 and cannot be reused; our graph has
  PF_LAST_QUERY=0 and an xkv stage.
- `PF_NCH=1024` aligns blocked prefill output blocks (t=32, nch=1024) with GPT-2 decode
  cross-cache buckets (dims.t=32, hid=1024).
- GPT-2 cross attention Q = `crossattention.q_attn`; K/V = `crossattention.c_attn`
  (2×768); store exposes `xattn.q`, `xattn.kv`; LN `ln_cross_attn` as `ln_x`.
- Plan/capture chain preset MUST both be `n32a4`; encoder capture now sets CHAIN_PRESET=n32a4;
  decoder capture uses the Whisper decoder runtime template (n32a4).
- cgroup CPU quota is 25 cores; avoid concurrent heavy calibration/capture/decoder jobs.
