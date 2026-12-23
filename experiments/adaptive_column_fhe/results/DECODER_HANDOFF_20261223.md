# Qwen decoder progress / handoff — 2026-12-23

## Latest FHE status (added 2026-12-23, later than the fake milestone below)

- **1-layer planned FHE is numerically validated**:
  - plan `qwen_dec1_prefill`; 1 program, 570 bootstraps, 4 PCMM linears;
  - setup ~136 s, forward 10.81 s, total 63.8 GB;
  - hidden 90x5120 vs HF layer0: rel L2 **2.16%**, max_abs 2.616, FHE max 74.92 vs HF 75.0.
- **2-layer planned FHE is NOT valid**:
  - capture/plan for 2 layers; planner treats extra non-entry `anon_*` hidden carries as K/V cache reads (degree 2);
  - with `PLAN_NO_CACHE_SIDE=1`, 2-layer plan compiles cleanly and runs (2 programs, 1140 bts, 21.56 s, 65.5 GB);
  - but hidden 90x5120 vs HF layer1 is wrong: FHE max 2605.6 vs HF 73.0, rel L2 69.2.
  - Patch attempts (forcing 108 degree pins to 1, keep_going) compile/run but also produce invalid hidden (rel L2 ~69). Do not trust 2-layer results.
- **Conclusion**: only 1/64 planned FHE is a valid real-CKKS Qwen decoder layer. Multi-layer needs correct handling of multiple grouped hidden inputs/outputs and planner entry/exit degree/refresh semantics; likely also `PLAN_ENVELOPE_STRICT` / `PLAN_ENTRY_MAP` or a Qwen-specific planned driver. FHE LM head, FHE merger, and first token remain undone.
- Farthest validated real-CKKS chain: vision 32/32 blocks (true L2 2.10%) + Qwen decoder **1/64** (rel L2 2.16%). First-token evidence is still fake decoder 64/64 + plaintext LM head -> `"The"`.

## 64-layer fake milestone (earlier)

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
