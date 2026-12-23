# Qwen decoder progress / handoff — 2026-12-23

## Current result

**64-layer Qwen2.5-VL decoder fake alignment completed** (real Lingshu-32B weights, Qwen configs, mRoPE/GQA/QKV bias, Perseus fake runtime):

- 64 blocks × ~58 s; total **3692.7 s**; output 91×5120.
- pre-final-norm hidden vs HF: max_abs **354.67**, rel L2 **24.3%**, ref max 1800, Perseus max 1665.95.
- plaintext LM head on Perseus hidden: **first token 785 = "The"**, matching HF reference **785 = "The"**; top5 `[785, 1636, 32, 18184, 52204]`; logits rel L2 **3.20%**.
- This is **fake decoder + plaintext LM head**, not FHE; hidden L2 24.3% still needs improvement.

## What was required to get there

1. **Qwen RMSNorm**: Chebyshev `fit_norm` failed on Qwen's dynamic range (`[8.42e-06, 1.61]` at 1e-5); rational Remez 3/1 + Goldschmidt gs18 + Newton nr8 fitted with `ms` floor 0.1; 129 norm configs.
2. **Qwen softmax**: captured pre-softmax layer-0 scores (max ~51.25) and all 64 layers' scores; fitted 64 softmax configs (`clip` ranges e.g. `[-28.78, 69.72]` layer 0).
3. **Qwen SiLU**: fixed explosion (`block1 hid_max 5.7e73`) by fitting SiLU xmax from `gate_absmax` (safety 1.5) per layer instead of Llama placeholder act configs.
4. **Perseus adapter**: custom `qwen_block` (QKV bias via `_bias_blocks`, GQA, mRoPE, SwiGLU), fake runtime with enough rotation keys; `decoder_onfly` builds each block's PCMM linears (~48–60 s/block, ~19.4 GB transient).

## What is NOT done

- **Planned FHE decoder**: no Qwen planned prefill driver, graph capture, plan, compile or run.
- **FHE LM head 152064**: LM head is plaintext in this milestone.
- **FHE merger** (256→64, 1280→5120) and image-row handoff; vision 32/32 real CKKS output is not yet joined to decoder.
- **Client final decrypt / first token / two-process isolation**.
- Accuracy tuning: hidden L2 24.3% is large; deep-layer configs may need improvement before trusting full FHE logits.

## Evidence

- `results/decoder_64_fake_alignment_20261223.json`
- `work/route_a/handoff_decoder_calib_20261223/` (logs, dummy hidden, logits, scores rows, configs)
- GPU: `/root/autodl-tmp/medveil-a32/decoder_configs_qwen_softmax_all.pkl`, `/root/medveil-a32/logs/qwen_decoder_64_fake2.log`
- HEAD `67a2777`; scripts under `experiments/adaptive_column_fhe/scripts/`.

## Farthest continuous real-CKKS chain

Lingshu vision 32/32 blocks; true L2 2.10% (max/refmax 3.99%); run 221.9 s, 78.8 GB.
First token is still only a proxy (FHE32 vision + plaintext merger + exact HF decoder → "The").
