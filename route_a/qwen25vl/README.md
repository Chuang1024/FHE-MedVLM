# `route_a.qwen25vl` — Qwen2.5-VL / Lingshu-32B → Perseus mapping scaffold

Pure-NumPy research scaffold for the Route A design
([`../../../design_qwen25vl_perseus.md`](../../../design_qwen25vl_perseus.md)).
It is **not** imported by the existing `route_a` demo/test code and does not
modify it.  No torch, no Perseus import, no network, no checkpoint access.

What is verified here (**35 unit tests**, ~10 s; the server-only Perseus adapters
are syntax-checked only):

| module | content | verified against |
|---|---|---|
| `spec.py` | Lingshu-32B vision/decoder specs from `lingshu_meta/config.json`; padded Perseus geometries (`VisionGeometry`, `DecoderGeometry`); `Blocks`/`Dims` feasibility for GQA G=5, padded heads 80→128, MLP blocks 54 | config.json; `impl/layout.py`, `impl/blocked.py`, `examples/llama/arch.py` rules |
| `positions.py` | HF `get_window_index` + window order/coords/merge groups for 224×224 (4 windows × 64 patches), compact 4-slice merger layout, mRoPE position ids (`get_rope_index`), decode position rule (`idx + rope_delta`), 2D vision RoPE angles, mRoPE angles | transformers 4.51.3 Qwen2.5-VL source (`work/route_a/tmp/qwen_ref/modeling_qwen2_5_vl.py`) re-derived independently in tests |
| `rope.py` | split-half 80→128 head map `phi`; HF `(cos, sin)` → Perseus `(cos, sin')`; `TableRope`/`MropeRope` duck-typed `Rope` objects (`lane_cs`, `slot_vecs`) that plug into `impl/prefill.rope_lanes` and `impl/attention.rope_step_masks` **without Perseus changes** | Perseus `Rope`/`rope_lanes`/`rope_step_masks` semantics; HF rotate_half emulation |
| `mapping.py` | Perseus rearrangement mirrors; vision QKV/O/MLP (biases, split-half heads, blocked order, 1/xmax gate fold); 4-slice merger plan; decoder QKV/O/MLP with GQA G=5, expanded KV, biases (prefill blocked + decode interleaved); LM-head folding/tiles; blocked bias vector | `impl/layout.py`, `impl/blocked.py`, `examples/llama/weights.block_matrices`, `examples/gpt2/weights.block_matrices`, `examples/gpt2/prefill` |
| `manifest.py` | all 1161 tensors with shapes/roles | `lingshu_meta/model.safetensors.index.json`: names exact, 33,452,718,336 params, 66,905,436,672 B = `total_size` = HF API |
| `cost.py` | padded MACs, ciphertext counts, LM-head tiles, extrapolations from published PRO 6000 numbers (clearly labelled estimates) | geometry + README baselines |
| `handoff.py` | encrypted row-scatter plan from the merger's 64 tokens to the decoder's image rows `p..p+63` (masked lane rotations), window 4-call fallback plan; simulation test for p ∈ {0,1,7,20,30,45,63,64,90} | blocked slot simulation |
| `vision_ref.py` | pure-NumPy vision-tower reference (stem, window order, 2D RoPE, RMSNorm, SwiGLU, window/full attention, 2x2 merger, raster restore); synthetic or real `visual.*` weights; CLI | `tests/test_qwen25vl_vision_ref.py`: window locality, full mixing, window order, merger grouping/raster, determinism |
| `vision.py` | **server-only**: `QwenVisionPrefill(ImplModel)` on blocked layout — stem PCMM, RMSNorm, QKV/out/gate_up/down PCMM + biases (ViT convention), 2D RoPE table, **window blocks as 4×T=64 bidirectional calls + re-join** (`_window_attention`), fullatt 256 via `blocked.attention_blocked`; `vision_rot_steps`; `placeholder_configs()` | syntax-checked (`py_compile`); Perseus APIs audited, not executed locally |
| `vision_planned.py` | **server-only**: `QwenVisionPlannedPrefill(EncoderPlannedPrefill)` with SANA's pooled PCMM `planes`/`stage_weights`/`setup`/`run` | syntax-checked |
| `run_vision.py` | **server-only** CLI: `--fake --capture` (CPU fake recording), `--mags`, `--plan [--compile-only]`, `--check` vs `vision_ref`, `--layers`, `--synthetic/--checkpoint/--configs`, `--placeholder-configs` | syntax-checked; first run is on the server |
| `pcmm_pool.py` | **server-only** decoder-prefill patch: `PooledLlamaPlannedPrefill` (`LlamaPlannedPrefill` + per-stage PCMM upload/evict) and `pooled_runtime()`; the no-Perseus-patch answer to `PC_PCMM_WEIGHTS_PER_PROGRAM=1` (design §8.1) | syntax-checked; copy of SANA's proven driver pattern |
| `configs/README.md` | config/plan field checklists, runner commands and pooling runtime drafts | shipped Llama/ViT plan + config templates |

```bash
cd work/route_a/repo
python -m unittest -v route_a.qwen25vl.tests.test_qwen25vl route_a.qwen25vl.tests.test_qwen25vl_vision_ref
python -m route_a.qwen25vl.spec              # print specs/geometries
python -m route_a.qwen25vl.cost              # derived cost table
python -m route_a.qwen25vl.manifest          # checkpoint index verification
python -m route_a.qwen25vl.handoff           # example scatter plan (image_pos=20)
python -m route_a.qwen25vl.vision_ref --synthetic --layers 2 --taps   # reference vision tower
```

**Server-only files** (`vision.py`, `vision_planned.py`, `run_vision.py`,
`pcmm_pool.py`) import `perseus` (and thus need the compiled `_pc` + Linux
`resource`); on the Windows workstation they were only `py_compile`-checked.
The intended first server run is `run_vision.py --fake --capture ... --layers 1`;
see design §8.2 for commands, placeholders, expected first-run issues and the
list of data that must come from the native oracle/calibration (synthetic
weights and cloned configs are marked PLACEHOLDER and must never be reported as
accuracy).

Conventions worth remembering:

* Vision residual layout: real channels `0..1279`, zeros `1280..2047`; blocked
  channel blocks `Kh = 3` (1536).  Attention Q/K/V/O channels are head-blocked
  with 128-wide padded heads and the 80 real dims in split-half order
  `phi = [0..39, 64..103]`, so Perseus's `rotate(x, N/2)` pairs `d` with `d+40`
  like HF.  Residual stays in standard order, so RMSNorm/MLP/embeddings are
  unaffected.
* Decoder: `hid=8192, H=64, H_real=40, head_real=128, E=32768, E_real=27648,
  t=64` (blocked prefill), `G=5` (`Ka=10, Kkv=2`), `E_p=27648` (54 MLP blocks;
  do **not** set `LLAMA_MLP_SPLIT`).  Decode expands K/V to 40 heads
  (`LLAMA_GQA` cannot represent G=5 with padded heads); prefill uses `PF_GQA=1`.
* mRoPE: HF's mixed axes (`dims 0..31` temporal, `32..63` height, `64..79`
  height, `80..127` width) are not a standard rotation; the Perseus table must
  permit different cos/sin for the two halves.  `MropeRope` does; tests prove
  equality with HF's `apply_multimodal_rotary_pos_emb`.
* Image rows: the image block `p..p+63` usually straddles 64-token chunks;
  `handoff.image_scatter_plan` moves the merger outputs there with masked
  `lane_rotate` steps.  `verify_scatter` checks every row exactly once.

Not in this scaffold (must be written on the server against Perseus):
the Perseus **merger** stage and image-row handoff wiring (references/plans
exist in `vision_ref.py`, `mapping.vision_merger_matrices`,
`handoff.image_scatter_plan`), the production `Chunks.window` patch (the
4×T=64 fallback is implemented instead), the Qwen decoder `Arch`/`hf.py`
wrapper and `weights.py` bias/mRoPE wiring, the CutMax/tail/feedback stage, the
decoder block-wise coeff streaming, and the vision/decoder calibration fitters.
`pcmm_pool.py` + design §8.1 cover the prefill PCMM pooling driver (no Perseus
patch); `vision_planned.py` is the same pattern for the vision tower.
