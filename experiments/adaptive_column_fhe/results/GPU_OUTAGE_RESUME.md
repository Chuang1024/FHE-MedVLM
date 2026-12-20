# GPU outage resume note (round 40, 2026-12-20)

## Current blocker

GPU node `connect.westd.seetacloud.com:19959` has been unreachable (TCP timeout / connection
refused) for goal rounds 38, 39, 40. CPU node and CPU-side reference work remain available.
The 32-block plan (`qwen_vision_l32_kv1`) and a 32-block fake `--out` L2 run were running
when the node disappeared; their results were not retrieved. 16/32 real CKKS remains the
farthest verified chain.

## Verified state

- 16-block real CKKS Lingshu vision: 16 programs, 65 PCMM linears, 153 rot keys, 70.9 GB,
  run 95.0 s, **true L2 0.218%** (max/refmax 0.212%); single-process planned run.
- block17 is correct: reference block17 on fake16 matches fake17 to rel_l2 0.0715%.
  True L2: fake16 0.286%, 18-block fake 0.427%. Earlier "rel L2" for 17/24/32 were
  max/refmax; see `error_metric_correction.json`.
- CPU 32-block vision+merger reference is ready: 39.4 s, `ref32_window.npy` (256x1280),
  `ref32_tokens_raster.npy` (64x5120), hashes in `vision_l32_reference.json`; scripts
  `scripts/cpu_ref32.py`.
- No merger/decoder/LM head/152064 first token yet. Complete real-CKKS E2E remains
  ViT-GPT2 only (first token 64="a").

## When GPU returns

1. Inspect partials:
   - `/root/autodl-tmp/medveil-qwen/runs/l32_v2/logs/make_plan_l32.log`
   - `/root/autodl-tmp/medveil-vitgpt2/perseus/bootstrap_placements/qwen_vision_l32_kv1/`
   - `/root/autodl-tmp/medveil-qwen/runs/l32_l2/logs/l32_l2.log`
   - `/root/autodl-tmp/medveil-qwen/runs/l32_l2/l32_v2_hidden.npy`
2. If plan incomplete: rerun `bash /root/autodl-tmp/medveil-qwen/start_plan_l32.sh`
   (`KV_ENTRY_LEVEL=28 KV_ENTRY_DEG=1`); after `block_31_placement.json` exists:
   `bash /root/autodl-tmp/medveil-qwen/finish_l32_plan.sh` (replaces block0 with
   `vision_block0_plan.json`, copies `pcmm_calib_l32_v2.json`).
3. Try `bash /root/autodl-tmp/medveil-qwen/run_l32_planned.sh`; watch memory (16 blocks
   used 70.9 GB of 96 GB; 32 blocks may OOM). If OOM, split stages or reduce resident
   PCMM/plaintext caches, keeping the ciphertext chain continuous.
4. If l32 fake `--out` finished, compute true L2 against `ref32_window.npy`; otherwise
   rerun with `run_l32_l2.sh`.
5. Next after 32-block vision: merger → 64-layer decoder → LM head 152064 → first token
   compare with plaintext `"The"`; two-process client/evaluator isolation.

## Commands/scripts on the GPU node

- `start_plan_l32.sh`, `finish_l32_plan.sh`, `run_l32_planned.sh`, `run_l32_l2.sh`,
  `run_l32_fake.sh` under `/root/autodl-tmp/medveil-qwen/`.
- `VISION_TAPS=16,17` support in `/root/autodl-tmp/medveil-vitgpt2/FHE-MedVLM/route_a/qwen25vl/run_vision.py`.
