# Encrypted ViT encoder (ViT-GPT-2) — verified results

Date 2026-12-19. Perseus `fdf599841c78d27ac921aef655f67bef02f6ff79`; ViT-GPT-2 revision
`dc68f91c06a1ba6f15268e5b9c13ae7a7c514084` (checkpoint sha256 `2605a69b...a91553e6`); final encoder configs
`configs/encoder_configs.json` sha256 `dab0fb86...e73b0a1`; frozen manifest sha256 `94ef20f3...525ffd`.
Machine-readable copy: `results/encoder_results.json`.

## Geometry

`Dims.gpt2()`: N=32768, hid=1024 (dim 768), H=16 (12 real), E=4096 (3072 real), t=32, d_head=64.
`PF_NCH=1024` -> one channel block (K=1, 1024 channels x 32 lanes); `PF_LAST_QUERY=0`.
197 real keys are padded to 256 rows (two 128-token pages, copies of the last rows) = 4 chunk pairs = 4 K pairs.
The `xkv` stage (stage 12) = final LayerNorm + 12 decoder layers' K/V projections as one PCMM (24 output blocks,
1024 channels each, decode head order); each chunk pair's 2l/2l+1 output blocks are layer l's K/V pair, and
`impl.cross_attention.fill_cache` writes 12 `ComplexKVCache`s: **4 K + 32 V buckets per layer = 36 states, 432 total**
in `cache_cts` order. Real-key slots only: 2,420,736 K and 2,420,736 V per run.

## Capture and plan (CPU, final configs)

- `plans/graphs/vitgpt2_encoder_197`: calibration pass 87.0 s; structure-only capture 87.8 s; 1-image magnitude fill
  (max over the airplane image, batched FFTs, 8 threads; 606k-style fill over 577,211 kernel nodes) ~14 min, 0 nodes
  left without magnitudes. Graph: 13 stages, 577,211 kernel nodes (block_0..11: 45,890..50,103 each; block_12: 6,516).
  PCMM calibration: 50 linears (embed, 12x qkv/out/up/down, xkv); identical to `runs/pcmm/enc_calib.json`.
  `pcmm_stamps.json` and `mags_env.json` in the graph dir.
- Plan `plans/vitgpt2_encoder` (13 placements): block 0 sequential recipe; blocks 1..11 parallel with fixed entry
  32/d1 and the ViT safety list (`blk11.attn:8`, `blk0..blk10.attn.softmax:4`); block 12 (xkv) separate; `FAST_PLAN=1`
  (`PLAN_RAISE_SEARCH=0`), no `rd` pass. Exits: blocks 0..11 at (32,1), block 12 at (28,2) (chain binds).
  Placements per block: 162,106,114,74,106,80,72,70,70,72,121,118,2; worst predicted per-site rel. err per block
  0.25%, 0.79%, 0.25%, 0.24%, 0.52%, 0.25%, 0.26%, 0.25%, 0.25%, 0.25%, 0.72%, 0.48%, 0.009%.
- compile-only: record 31.9 s, compile 34.7 s, 13 stages, 1,806 bts, 480 registers; `xkv_metas.json` = 432 states,
  all level 28: 48 K at (28,1), 384 V at (28,2); contract validated at load.

## Real CKKS encoder (RTX PRO 6000, airplane 5477)

`--plan plans/vitgpt2_encoder --image calibration/coco_airplane_000000005477.jpg --check --check-tol 0.05 --profile`
rc=0. 13 stages, 1,806 bts, 480 regs, 50 PCMM linears, 80 rotation keys, 796 distinct (value, level) plaintexts,
60.95 GB device (34.89 GB free). Setup 170.0 s plan-side: record 33.3 s + compile 34.4 s + session 16.5 s
(keygen 6.9 s). **Wall 28.45 s/image.**

| stage | rel_l2 vs FP64 | max_abs | \|x\| |
|---|---|---|---|
| block 0 | 5.89e-4 | 4.38e-3 | 21.1 |
| block 1 | 7.16e-4 | 4.66e-3 | 22.4 |
| block 2 | 7.87e-4 | 5.82e-3 | 21.5 |
| block 3 | 9.17e-4 | 7.74e-2 | 35.1 |
| block 4 | 1.15e-3 | 2.36e-1 | 186 |
| block 5 | 1.19e-3 | 1.56 | 721 |
| block 6 | 9.52e-4 | 1.88 | 1.18e3 |
| block 7 | 9.40e-4 | 1.91 | 1.22e3 |
| block 8 | 9.41e-4 | 1.93 | 1.25e3 |
| block 9 | 9.41e-4 | 1.98 | 1.31e3 |
| block 10 | 9.72e-4 | 1.96 | 1.31e3 |
| block 11 | 1.06e-3 | 1.96 | 1.35e3 |
| xkv K (432-state K slots) | 1.222e-3 | 4.34e-3 | 1.92 |
| xkv V (432-state V slots) | 9.723e-4 | 1.57e-3 | 0.951 |

The planned `--check` compares blocks and the xkv K/V slots (which include `ln_f` + the K/V projection), i.e. the
final LayerNorm is validated through them. The separate 197x768 affine-LN diagnostic is fake-only.

## Fake (numpy) checks, final configs, airplane 5477

`--fake --check` rel_l2 vs FP64: embed 8.65e-5; blocks 5.23e-4 .. 1.01e-3 (max_abs 0.0028 .. 1.43 on |x| 21..1350);
**final 197x768 affine LN output 9.601e-4 rel_l2, max_abs 2.05e-3, rmse 2.39e-4** (norm-only rows 9.686e-4);
xkv K 9.581e-4 (max 4.07e-3), V 7.851e-4 (max 1.59e-3); wall 64 s, 2,309 bts. Check PASS (tol 1%).

Placeholder `vit_base_224` runs (A/B): EuroSAT final 8.92e-4; validation dog `coco_dog_000000053529` 1.205e-3
(K 9.30e-4 / V 1.05e-3; identical on native-ref `cross_kv_fp64`), airplane 7.28e-4 (K 6.46e-4 / V 5.97e-4).
Fake caches saved as `<stem>.xkv.npy` (432, 32768) complex (e.g. `runs/enc_fake/caches_finalcfg/coco_airplane_000000005477.xkv.npy`).

## Tests

`pytest experiments/perseus_vit_gpt2/tests/test_encoder.py -q` -> **6 passed in 79.91 s**:
- geometry constants; `cross_kv_matrices` layout (24 blocks, decode head order, padded 1024) == `weights.cross_kv`;
- `decode_pairs` chunk-pair slot layout (head-interleaved features at `r*32 + lane`, real = group 2c, imag = 2c+1);
- `fill_cache` n=197 == `weights.cross_cache_ref` (4 K buckets + 32 V buckets, 201,728 real-key slots per kind);
- xkv block layout end to end for 12 layers (`cross_kv_matrices` -> chunk-pair pairs -> `fill_cache` -> `cross_cache_ref`),
  and padding rows cannot change real-key slots (V's padding-only blocks are excluded by `real_slot_mask`);
- end-to-end fake encoder subprocess on frozen validation dog with final configs: 12 block reports, final < 1%,
  xkv 12 layers (4 K, 32 V), saved `.xkv.npy` (432, 32768).

## Notes / caveats

- No `VIT_MASSIVE` residual scaling: blocks 5..11 carry ranges up to ~1.35e3; the fitted LN/softmax/GELU configs and
  the plan's raise-drop safety list handle them (worst real block rel_l2 1.19e-3).
- `PF_NCH=1024` makes t=32 < d_head=64: attention unrolls ~20k qkt + ~21k softmax_v leaf nodes per block (577k
  kernel nodes total), so capture-mags cost is dominated by per-node FFTs (~0.4 ms/node with the threaded
  `node_stats_batch`; the shipped scipy batching/workers path was 1.6-1.8 ms/node). Planner: ~2 min/block with
  min-cut, `PLAN_RAISE_SEARCH=0`; the `rd` pass would double it (skipped for the first working plan).
- `PF_NCH=1024` is required for the direct xkv-block -> decode-K-bucket mapping; a layout conversion would be needed
  for any other nch.
- Block-12 xkv `--check`: `planned --check` reports xkv slots against `weights.cross_cache_ref` (2,420,736 real-key
  slots per kind); padding-only V lanes (the g=7 imaginary block and lanes past key 196) are don't-care and masked by
  the decoder's q.K^T / softmax masks.
