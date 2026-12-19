# HANDOFF — MedVeil-I2T (Perseus ViT-GPT2)

Updated: 2026-12-19 (Asia/Shanghai), early construction.

## Environment

- Server: RTX PRO 6000 Blackwell 96 GB, 208 vCPU, cgroup memory 120 GiB, 30 GB root +
  50 GB `/root/autodl-tmp` (80 GB total). Driver 595.71.05, CUDA runtime 12.8 preinstalled.
- Perseus fixed commit: `fdf599841c78d27ac921aef655f67bef02f6ff79` (source under
  `/root/autodl-tmp/medveil-vitgpt2/perseus`, upstream untouched).
- CUDA Toolkit 13.2 installed at `/usr/local/cuda-13.2`; Rust 1.99.1 at `/root/.cargo`;
  uv 0.14.0; Python 3.12.3; Perseus venv at `.../perseus/.venv`.
- Official model at `.../weights/hf_vit_gpt2_dc68f91` revision
  `dc68f91c06a1ba6f15268e5b9c13ae7a7c514084`, verified sha256.
- Private work root: `/root/autodl-tmp/medveil-vitgpt2` (weights, datasets, keys, graphs,
  plans, runs, logs — never committed).

## Implemented / verified

- `weights.py`: official mapping, preprocessing, float64 references, cross-KV layout and
  cache reference helpers. (Pending first execution once torch/safetensors are ready.)
- Reference, encoder, decoder, calibration and client/evaluator work in progress by the team.

## Next actions

1. Finish venv/Perseus Rust build; verify `_pc` real CKKS GPU op.
2. Run native/FP64 references; freeze 32/8/8 image sets.
3. Fake-validate ViT encoder + xkv hand-off, then GPT-2 cross-attention decode/generation.
4. Recalibrate LayerNorm/softmax/GELU/CutMax on target activations; build captures and plans.
5. Real CKKS: ViT -> cross KV -> first token (full 50257 logits) -> 16 encrypted steps.
6. Split client/evaluator processes, run test images & ablations, measure memory/time.
7. Commit/push `experiment/perseus-vit-gpt2`; fill `RESULTS.md`.

## Known facts to preserve

- Upstream `examples/whisper/run_asr.py` + `run_encoder.py` already implement encrypted
  encoder→cross-KV→decoder generation and are the primary engineering template.
- Upstream ViT plan `vit_b16_224` uses `PF_LAST_QUERY=1`; must not be reused for our encoder.
- ViT-GPT2 decoder cross attention stores Q in `crossattention.q_attn` and K/V in
  `crossattention.c_attn` (2*768 outputs); Perseus store exposes `xattn.q`, `xattn.kv`.
- `PF_NCH=1024` aligns blocked prefill output blocks (t=32, nch=1024) with GPT-2 decode
  cross-cache buckets (dims.t=32, hid=1024). Verify in fake before planning.
