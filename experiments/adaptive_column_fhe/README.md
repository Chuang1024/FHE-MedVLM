# Adaptive column-packed CKKS for Lingshu-32B vision block 0

This directory is the continuation of the interrupted **Route A** work on
single-GPU Lingshu-32B FHE inference.  It adds a self-contained experiment on
the vision block-0 FFN: column packing, hybrid packing, range-sorted
per-package SiLU approximation and chunked Down accumulation, evaluated with
**real official weights, real visual activations and real Perseus GPU CKKS**.
It also reaches a partial encrypted image → patch-embed → window order → norm1 → QKV → 2-D RoPE → QKᵀ chain (encrypted Q', K', V and full 64×64 window score matrices), still before softmax/AV/projection/residual.

The two older `route_a` projections (`patch`, `k0`) are unchanged; their GPU
baseline was re-validated on the new machine (see [Baseline](#baseline)).

## 1 · Status (2026-12-18)

| Stage | Status | Evidence |
|---|---|---|
| Handoff of interrupted session | recovered locally; old server was shut down and unreachable | `work/route_a/handoff_20261218/` (private), old GPU JSONs preserved |
| Environment rebuild | CUDA 13.2, Rust 1.99.1, uv, Perseus `fdf59984` built on a fresh RTX PRO 6000 96 GB | `route_a/check.py --perseus` pass; `route_a` unit tests pass |
| `route_a` GPU baseline | `FULL=1` reproduced: patch and k0, bf16/coeff16/int8, 6/6 pass | `baseline_full.log`; CKKS max error ≤ 4.9e-12 |
| Official vision block-0 activation capture | 24 images (16/4/4) + fresh 4-image holdout2 with official processor and HF 4.51.3 vision tower | `capture_block0_v1/`, `capture_holdout2_v1/` (private) |
| Full block-0 FFN CKKS replay | **done** for B/C/D/Dsafe; client encrypts real X, evaluator runs norm2+Gate+Up+SiLU+Down+residual, client decrypts only Y | this README, `results/summary.json` |
| Encrypted image → block 0 | **partial**: official pixel_values → patch embed → server-side window permutation → norm1 → QKV → 2-D RoPE → **QKᵀ window scores**; stops before window softmax/AV/proj/residual | `block0_partial.py`, `block0_rope.py`, `block0_qk.py` |
| Pure-column zero-rotation control | **done** with real CKKS; `[1,3,7,9]×5 + [2,4,8,10]×6 = [17,39,83,105]` | `pure_column.py` |
| Full block 0 (attention+FFN+residual), Perseus blocked/PCMM path | **real CKKS/GPU, planned run**: real weights + fitted configs + plan; 160 executed bootstrap steps; 9 images match HF `block_out` to 0.34–0.76% rel L2 (0.023–0.166% vs `vision_ref`); single-process planned run, block 0 only | `results/vision_block0_gpu_results.json`, `vision_block0_plan.json`, `vision_block0_configs.json`, `vision_block0_fake_results.json` |
| Vision blocks 0..6 (7 blocks), real CKKS | **done on 8 images**: planned GPU, 1229 bootstrap steps; val/test/holdout2 vs `vision_ref` rel L2 0.000208–0.00137; 38 s run, 49.2 GB | `results/vision_multi_block_gpu_results.json` |
| Vision blocks 0..3 (4 blocks), real CKKS | **done**: 739 bootstraps; val rel L2 0.00025; 22 s run, 47.7 GB | same |
| Vision blocks 0..1 (2 blocks), real CKKS | **done on 5 images**: rel L2 0.00019–0.00072; 363 bootstraps; 11 s run | same |
| Vision blocks 0..7 incl. full-attention block 7 | **REAL CKKS/GPU done on 4 images**: no_batch compile; 1465 boots; val/test/holdout2 rel 0.000344–0.00134; 48 s, 66.4 GB | `vision_multi_block_gpu_results.json` |
| Vision blocks 0..7 fake | 3 images (1.72e-4/2.03e-4/2.68e-4); superseded by the real run | `vision_l8_fake_results.json` |
| All 32 vision blocks: calibration capture | **done** (24 images, 342 s; manifest `results/vision_l32_capture_manifest.json`) | per-block stats |
| 32-block norm/SiLU/softmax config fit | **blocks 0..16 fit; block 17 degrades (SiLU gmax 87, err 2e-3); block 18 fails** (norm dynamic range [1.9e-7,0.153], deg31 cannot meet 2e-4) | `results/vision_l32_fit_probe.json` |
| 32-block vision tower / merger / decoder / LM head / full-vocab first token | **not reached** | blockers in §7 |

The farthest continuous ciphertext chain is: **official image preprocessing →
encrypted pixel_values → patch projection → server-side window permutation →
norm1 → QKV → 2-D RoPE → QKᵀ/√80 window scores**, returning 16 encrypted
head-score packs (full 64×64 score matrices per window in a compact diagonal
layout).  Independently, the complete block-0 FFN replay from encrypted norm2
input to encrypted Y is verified.  The full-vocabulary first token was **not**
produced.

## 2 · Geometry, layout and circuit

Fixed public geometry (`spec.py`): `M=256` visual patch tokens, `Perseus n32`
real slots `S=32768`, hence `P=S/M=128` columns per ciphertext; input 1280 =
10 packs, hidden 3456 = 27 packs, output 1280 = 10 packs, with **no padding**
in the FFN.  Slot `l*M+t` holds token `t`, feature `l` of a pack.  The three
linears contain exactly `10·27·128 + 10·27·128 + 27·10·128 = 103680`
ciphertext × plaintext diagonal products.

- **Linear kernel (BSGS, b=8).**  `R_k` rotates left by `k*M` slots
  (`np.roll(x, -k*M)`), so `R_r(X_i)[lM+t] = X[t, i*P + (l+r) mod P]`.
  With `D[o,i,r,l] = W[oP+l, iP + (l+r) mod P]` repeated over `M` rows,
  `Y_o = Σ_{i,r} D[o,i,r] ⊙ R_r(X_i)`.  Writing `r=g·b+j`, the host
  pre-rotates the diagonal by `-g·b` (a free plaintext permutation), the
  device caches `R_j(X_i)` and evaluates
  `Σ_g R_{g·b}( Σ_{i,j} R_{-g·b}(D) ⊙ R_j(X_i) )`.
  `layout.py` verifies the direction, pack boundaries and padding against an
  impulse, an asymmetric matrix and a random dense matrix; the task-book
  `[1,3,7,9]×5 + [2,4,8,10]×6` example is an exact unit test.
- **Window permutation (server-side, on ciphertext).**  Processor order and
  window order differ only by a permutation of the 16 blocks of 16 rows (two
  adjacent block-bit swaps).  Two masked block-swap stages (4 slot rotations
  at ±16 and ±32, 6 masked plaintext multiplies, 4 adds per ciphertext) map
  the 10 patch packs to window order; `tests/test_rope.py` checks every row
  against `window_plan().patch_order` exactly.
- **2-D RoPE.**  QKV output is packed as 48 per-head packs (16 Q + 16 K + 16 V,
  80 real dims + 48 zero columns; the 1280→2048 padded output mapping is folded
  into the public QKV weight matrix, 61440 ct×pt).  `rotate_half` on an 80-dim
  head is two column shifts (40 and 88 columns) plus public sign masks; cos/sin
  are public per-token vectors shared by all heads.  RoPE costs 2 rotations +
  4 ct×pt per Q/K pack.  The 26-key rotation set adds steps 16, 32, 32736 and
  32752 to the 22 BSGS steps.
- **QKᵀ window scores.**  For each head and each relative window offset
  r∈[-63,63], the evaluator shifts K by r rows, multiplies Q⊙K_r, sums over
  the 128 feature columns with `rotate_and_sum(M, P*M)`, scales by 1/√80 and
  masks valid same-window rows into column r+63 of that head's score pack.
  The result is 16 ciphertexts (one per head) holding all 4 windows × 64×64
  scores in diagonal form.  It needs all ±1..±63 row-shift rotation keys:
  **148 rotation keys + 1 relin** (bundle 12.95 GB, keygen 28.2 s, setup 27.4 s,
  arena 50.1 GB, peak GPU 50.73 GB).  Per image QKᵀ is 2032 ct×ct + 16240
  rotations + 2032 masked ct×pt and takes ~2.1 s; scores leave at level 42.
- **RMSNorm.**  Square each pack, reduce columns with
  `rotate_and_sum(M, P*M)` (7 rotations per pack), sum the 10 packs, evaluate a
  fitted Chebyshev rsqrt on the variance sum (the interval is scaled by 1280 so
  `1/1280` and `eps=1e-6` are absorbed into the affine map), then multiply each
  X pack by `r`.  `gamma` is folded into the Gate/Up input columns.
  FFN norm2: degree 28, no Newton, measured relative rsqrt error 2.9e-5.
  Norm1 (partial chain): degree 44 + one Newton step, fit interval
  `[0.00374, 1.0439]`, measured relative error ≤ 9.1e-6 across calibration,
  validation, test and holdout2.
- **SiLU.**  `SiLU(x) = x/2 + Q(x²) = x·(1/2 + (x/R)·P((x/R)²))`; `P` is a
  per-package Chebyshev series on `[0,1]`, total degree candidates
  `2,4,6,8,10,12,14,16,20,24,28,32`.  The `1/R` is folded into Gate/Up rows and
  biases and `R²` into Down columns, so no ciphertext scalar 1/R product is
  needed.  Hidden channels are optionally sorted by their maximum |Gate| over
  the planning split (calibration+validation) so each 128-channel package has a
  tight range.
- **Chunked Down.**  Gate/Up/SiLU·Up are computed for `T` hidden packages at a
  time (`T=27` default, `T=1/9` swept); a chunk's hidden baby rotations are
  cached, accumulated into all 10 Down output packs, and then released.  Bias
  `bd` and residual `X` are added once at the end.
- **Level budget.**  n32 has `level_limit=44`; final Y levels are 40 (B) and
  42 (C/D), so **no reactive bootstrap fired**.  Counts per image (C):
  103680 ct×pt, 1289 rotations (70 RMSNorm + 70 input-baby + 810 Gate/Up
  giant + 189 Down baby + 150 Down giant), 312 ct×ct, 240 ct×scalar.

## 3 · Model data and activation dataset

- Model: `lingshu-medical-mllm/Lingshu-32B`, HF revision
  `36b98277cacb60db86f34b75ce0540b1ea35183c` (immutable).
- Metadata SHA-256: config `57495afd…`, preprocessor `549c1580…`, index
  `c4702e2a…`; tokenizer `vocab.json`, `merges.txt`, `chat_template.json` read
  at the same revision.  Only `visual.*` tensors were fetched (first block +
  patch = 13 BF16 tensors, 42,691,597 B; all 390 visual tensors, 1.33 GB, for
  reference completeness).  No 66.9 GB full checkpoint was downloaded.
- The official HF 4.51.3 vision tower (only `visual.*`, block 0) was run on
  GPU in a separate environment; hooks captured window-order `block_in`,
  `norm1/norm2` inputs/outputs, QKV, attention-output projection, MLP
  gate/up/down and block output.  The pure-NumPy `vision_ref` cross-check
  differs by 0.25 % relative L2 (BF16 arithmetic vs FP64).
- Images: deterministic synthetic families (color blocks, checkerboard,
  gradient, geometry, random RGB) from `route_a.native.GENERATORS`:
  calibration 16, validation 4, test 4 (split fixed before fitting), plus a
  fresh holdout2 of 4 images (`geometry_400`, `random_rgb_401`, `gradient_402`,
  `checkerboard_403`).  No patient data; public question
  "Describe the visible colors briefly.".
- Native BF16 vs exact FP64: `F` rel L2 ≈ 2.4e-3, `Y` rel L2 ≈ 2.5e-3
  (validation/test/holdout2) — this is the BF16 arithmetic floor.

## 4 · Plans and accuracy (exact plaintext mirror and real CKKS)

Frozen validation gates: `F` rel L2 ≤ 2e-3, `F` max abs ≤ 0.10, per-image `Y`
rel L2 ≤ 5e-3 (the task's exploratory 1 % gate is reported separately), all
finite.  `B` = hybrid column packing, original channel order, uniform SiLU
degree; `C` = original order, per-package greedy degree; `D` = range-sorted
order, per-package greedy degree; `Dsafe` = range-sorted order, radius =
planning max × 1.25, minimum degree 12.  `D0` (range-sorted, uniform degree 16)
is a plaintext control.

| plan | deg sum / max | val F rel L2 | val Y rel L2 | test_v1 F / Y | test_v1 max Y/img | holdout2 F / Y | holdout2 max Y/img |
|---|---|---|---|---|---|---|---|
| B | 378 / 14 | 1.434e-3 | 1.131e-3 | 2.875e-3 / 2.227e-3 | 0.261 % | 5.966e-2 / 4.705e-2 | **5.58 %** |
| C | 422 / 28 | 1.561e-3 | 1.232e-3 | 2.123e-3 / 1.645e-3 | 0.176 % | 7.764e-2 / 6.123e-2 | **7.26 %** |
| D | 158 / 24 | 1.970e-3 | 1.554e-3 | 6.542e-3 / 5.068e-3 | **1.233 %** | 9.943e-3 / 7.841e-3 | **2.07 %** |
| Dsafe | 336 / 24 | 4.481e-4 | 3.536e-4 | 2.183e-3 / 1.691e-3 | 0.467 % | 2.845e-3 / 2.244e-3 | **0.606 %** |

Interpretation:

- **Range coverage dominates polynomial degree.**  `D`/`Dsafe` sort channels so
  most packages have tight ranges; on unseen images, however, per-package
  maxima can exceed the planning radius.  Original-order `B`/`C` fail holdout2
  on `random_rgb_401` (only 3 packages exceed their radius by ≤ 19 %, yet
  degree-14/28 extrapolation gives 5.6–7.3 % Y error).  `D` fails test
  `geometry_300` (24 packages out of range, up to 2.11×) and holdout2
  `geometry_400` (up to 2.11×).  The 25 % safety radius and minimum degree 12
  (`Dsafe`) keep holdout2 within the 1 % exploratory gate even though
  `geometry_400` still exceeds the radius by up to 1.72×.
- `Dsafe` was defined **after** inspecting test_v1, so test_v1 for `Dsafe` is
  not an independent result; the fresh holdout2 is the independent check.
- Real CKKS matches the exact plaintext mirror to ~1e-7 relative for every run
  (e.g. C geometry_300: mirror Y 9.518793e-4, local CKKS 9.518793e-4, isolated
  CKKS 9.518793e-4; CKKS noise is negligible compared with the approximation
  error).  All outputs are finite.

### FFN CKKS runs (isolated client/evaluator)

| run | images | F rel L2 | F max abs | Y rel L2 | Y max abs | max Y/img | wall / e2e |
|---|---|---|---|---|---|---|---|
| B test_v1 | 4 | 2.875e-3 | 0.229 | 2.227e-3 | 0.229 | 0.261 % | 217.5 s / 212.6 s |
| C test_v1 | 4 | 2.123e-3 | 0.141 | 1.645e-3 | 0.141 | 0.176 % | 229.1 s / 223.0 s |
| D test_v1 | 4 | 6.542e-3 | 0.535 | 5.068e-3 | 0.535 | 1.233 % | 187.6 s / 180.5 s |
| B holdout2 | 4 | 5.966e-2 | 4.849 | 4.705e-2 | 4.849 | 5.58 % | 183.4 s / 178.5 s |
| C holdout2 | 4 | 7.764e-2 | 6.354 | 6.123e-2 | 6.354 | 7.26 % | 188.2 s / 183.7 s |
| D holdout2 | 4 | 9.943e-3 | 0.324 | 7.841e-3 | 0.324 | 2.07 % | 175.7 s / 171.1 s |
| Dsafe holdout2 | 4 | 2.845e-3 | 0.105 | 2.244e-3 | 0.105 | 0.606 % | 176.9 s / 172.3 s |
| C test_v1, T=1 | 4 | 2.123e-3 | 0.141 | 1.645e-3 | 0.141 | 0.176 % | **136.9 s / 132.3 s** |
| Dsafe holdout2, T=1 | 4 | 2.845e-3 | 0.105 | 2.244e-3 | 0.105 | 0.606 % | **141.2 s / 136.4 s** |

(CKKS `F`/`Y` errors equal the plaintext-mirror values; the table is filled
from the run JSONs.  All four plans met the frozen **validation** gates.
On held-out data the primary exploratory gate — per-image `Y` rel L2 ≤ 1 % —
is met by B/C on test_v1 (max 0.261 % / 0.176 %) and by Dsafe on test_v1
(seen; max 0.467 %) and on holdout2 (max 0.606 %).  It is not met by B/C on
holdout2 (5.6 % / 7.3 %) or by D on either split (1.23 % / 2.07 %); Dsafe is
the only variant that passes the per-image Y gate on the fresh holdout.  The stricter F metrics frozen at
validation (`F` rel L2 ≤ 2e-3, `F` max abs ≤ 0.10) are slightly exceeded on
unseen splits: B/C test F 2.1–2.9e-3, Dsafe test_seen F 2.18e-3/max 0.246 and
holdout2 F 2.85e-3/max 0.105.  For scale, native BF16 holdout2 `F` is
2.43e-3 / max 0.115; Dsafe is at the native-BF16 accuracy scale.  The
per-image Y gate is the exploratory gate this work is judged against; the F
targets are reported as a stricter validation-frozen diagnostic, not hidden.)

Timing detail (isolated; keygen 4.3–6.4 s, session setup 4.7–5.0 s): under
the fixed T=27 schedule per-image compute is 39–57 s (first image 5–7 s
colder); under T=1 it is 29–32 s.  Client encryption 0.6–1.4 s (10 × 28.3 MB
ciphertexts = 283 MB), import 0.03–0.15 s, export 0.04 s (10 × ~6.3 MB Y
ciphertexts = 63 MB), client decryption 0.17–0.21 s.  Stage breakdown for C
test at T=27: RMSNorm 0.69 s, Gate+Up 109.7 s, SiLU 0.39 s, Down 96.9 s for
4 images; at T=1 the 4-image totals are RMSNorm 0.33 s, Gate+Up 86.8 s,
SiLU 0.10 s, Down 31.5 s.  These are real GPU runs; no bootstrap was used.
The T=27 labels in the main B/C/D tables are the fixed comparison schedule;
the T=1 runs above are the latency-tuned versions with identical accuracy.

### Schedule sweep and repeats

| config | images | F/Y rel L2 | compute | wall | rotations | peak GPU | notes |
|---|---|---|---|---|---|---|---|
| C, b=8, T=27 | geometry_300 | 9.519e-4 / 9.519e-4 | 45.2 s | 58.3 s | 1289 | 25.76 GB | isolated; local mirror 44.8 s |
| C, b=8, T=27 repeats 1/2/3 | geometry_300 | 9.519e-4 each | 45.12 / 44.59 / 44.13 s (median 44.59) | 58.39 / 58.38 / 57.84 s (median 58.38) | 1289 | 25.76 GB | warm; e2e 53.58 / 53.62 / 53.14 s; keygen 4.51 / 4.47 / 4.47 s; setup 4.66 / 4.84 / 5.05 s |
| C, b=8, T=1 | test_v1 (4 images) | 2.123e-3 / 1.645e-3 | 29.8 s/image (118.7 s total) | 136.9 s/4 img | 5189/image | 25.76 GB | same accuracy as T=27 |
| Dsafe, b=8, T=1 | holdout2 (4 images) | 2.845e-3 / 2.244e-3 | 30.3 s/image (121.2 s total) | 141.2 s/4 img | 5189/image | 25.76 GB | same accuracy as T=27 |
| D, b=8, T=1 | geometry_300 | 2.125e-2 / 1.233e-2 | 29.9 s | 43.0 s | 5189 | 25.76 GB | same output as T=27; Down 8.18 s |
| D, b=8, T=9 | geometry_300 | 2.125e-2 / 1.233e-2 | 32.0 s | 44.8 s | 1589 | 25.76 GB | Down 9.24 s |
| D, b=8, T=27 | geometry_300 | 2.125e-2 / 1.233e-2 | 45.5 s | — | 1289 | 25.76 GB | D test first image; Down ~19 s |
| D, b=16, T=27 | geometry_300 | 2.125e-2 / 1.233e-2 | 70.5 s | 84.1 s | 1073 | 42.67 GB | pool 1024; 160-term batches slower |

T=1 is both the lowest-memory schedule (only 8 Down baby ciphertexts live)
and the fastest here: the T=27 216-term `mult_pt_sum` batches are less
efficient than eight-term batches, and the extra 3900 giant rotations cost
only ~1.3 s.  T does not change the result (F/Y identical to 6 digits; counts
of ct×pt and levels unchanged).  b=16 reduces rotations (1073 vs 1289) but
needs 160-term Gate/Up batches and an arena of 42.1 GB (pool 1024), and is
much slower; b=8 is the better baby-step choice.  The main B/C/D tables above
use the fixed b=8, T=27 schedule; a latency-tuned run uses b=8, T=1.  Keygen
4.3–6.4 s, setup 4.7–5.0 s; all timings are synchronized; long single runs
are raw values, no multiply-by-layers extrapolation.

### Pure-column control (real CKKS)

`pure_column.py` runs the task-book example with real Perseus CKKS:
`X[:,0]=[1,3,7,9]`, `X[:,1]=[2,4,8,10]`, `W[j,:]=[5,6]` →
`[17,39,83,105]`.  Both a **broadcast plaintext vector** (`mult_pt`, coefficient
on every row) and a **true scalar multiply** (`mult(ct, c)`) were measured:
max absolute error 4.69e-13 for both; **0 rotations**, 4 ct×pt (and 4
ct×scalar), 0 ct×ct; the key bundle contains only the relinearization key
(rot_keys_loaded=[]; keygen 0.29 s, setup 0.92 s).  On the same 256-row problem,
hybrid P=128 BSGS takes 128 ct×pt + 22 rotations, max error 1.50e-9 (keygen
6.19 s); the pure-column kernel is 4 ct×pt and zero rotations.  This answers
the backend question: the kernel uses **broadcast plaintext multiplication**
(`mult_pt`), not a scalar multiply; Perseus also offers true scalar
`multScalar`, but real weight rows vary by row and require the plaintext-vector
path.

### Partial encrypted image chain

`block0_partial.py` encrypts the official processor `pixel_values` (256×1176)
as 10 ciphertexts and computes patch projection → RMSNorm(norm1, degree 44 +
Newton) → QKV linear+bias (30 output packs), returning encrypted QKV.  It is
token-wise and order-agnostic; the client converts the native window-order
taps to processor order with the public `patch_order` for comparison.

`block0_rope.py` extends this with patch projection → **server-side window
permutation** → norm1 → QKV in 48 per-head packs → **2-D RoPE** on Q and K,
returning 48 encrypted packs (Q' 16, K' 16, V 16).  `block0_qk.py` then
computes **QKᵀ/√80 window scores** for all 16 heads and returns 16 encrypted
score packs in the diagonal layout above.  Native references are converted to
window order with the same public permutation.  Softmax/AV/projection/residual
are not computed.

| run | patch / norm1 / QKV vs exact | Q / K / V vs exact | Q / K / V vs native | wall; levels; counts |
|---|---|---|---|---|
| `block0_partial`, plaintext mirror, 4 test | 0 / 4.2e-7 / 3.7e-7 | — | QKV 2.881e-3 | 51210 ct×pt, 810 rot/img |
| `block0_partial`, CKKS isolated, 4 test | — | — | QKV **3.70e-7** vs exact / 2.881e-3 vs native | 82.6 s; levels 34 |
| `block0_rope`, plaintext mirror, 4 test | 0 / 4.2e-7 / 3.7e-7 | 3.7/3.7/3.0e-7 | Q 2.854e-3, K 2.781e-3, V 4.383e-3 | 74438 ct×pt, 1184 rot/img |
| `block0_rope`, CKKS local diagnostic, 1 val | 1.4e-11 / 3.85e-7 / 3.2e-7 | 3.1/3.2/3.8e-7 | Q 2.393e-3, K 2.390e-3, V 3.068e-3 | 37.4 s; window 4 → norm1 34 → QKV 38 → out 40 |
| `block0_rope`, CKKS isolated, 4 test | — | **3.7/3.7/3.0e-7** | Q 2.854e-3, K 2.781e-3, V 4.383e-3 | **111.3 s**; 20.7–22.2 s/img; out level 40 |
| `block0_rope`, CKKS isolated, 4 holdout2 | — | 4.6/4.8/3.5e-7 | Q 2.813e-3, K 2.766e-3, V 4.364e-3 | 107.7 s; 19.9–20.7 s/img |
| `block0_qk`, plaintext mirror, 1 val | — | — | scores **1.161e-5** vs exact / 2.585e-3 vs native | 6.2 s |
| `block0_qk`, CKKS local diagnostic, 1 val | — | — | scores **1.161e-5** vs exact / 2.585e-3 vs native | 82.6 s; scores level 42 |
| `block0_qk`, CKKS isolated, 4 test | — | — | scores **1.25e-5** vs exact (max abs 1.75e-3) / 2.997e-3 vs native | 154.6 s; 21.8–24.0 s/img; scores level 42 |
| `block0_qk`, CKKS isolated, 4 holdout2 | — | — | scores **2.02e-5** vs exact (max abs 1.60e-3) / 2.998e-3 vs native | 158.5 s; 22.0–23.5 s/img; scores level 42 |

`block0_rope` per-image budget: 74438 ct×pt (patch 12800, window 60, gamma 10,
QKV 61440, RoPE 128), 1184 rotations (window 40, RMSNorm 70, QKV baby+giant
860, RoPE 64, patch 220), 66 ct×ct, 48 add_pt.  Candidate-level timings for
4 test images: patch 16.8 s, window 0.13 s, norm1 0.27 s, QKV 68.5 s, RoPE
0.10 s; client encrypt 0.60–0.75 s, decrypt 0.64–0.78 s; keygen 5.29 s,
session setup 5.56 s, 26 rotation keys + relin (27 keys), bundle 2.37 GB,
arena 25.96 GB, peak GPU 26.55 GB.  CKKS Q/K/V error vs exact is ~4e-7; the
0.24–0.44 % difference from native is the BF16 arithmetic floor
(native Q/K vs exact 2.81e-3).  Window permutation and RoPE are negligible in
time (0.23 s combined for 4 images).

`block0_qk` uses the degree-32 norm1 plan so the levels fit: window 4 → norm1
32 → QKV 36 → Q/K/V 38 → QKᵀ 40 → masked/accumulated scores **42** (< 44).
Holdout2 agrees: scores vs exact 2.02e-5 (2.998e-3 vs native), 158.5 s wall.
Per image: 17424 rotations (16240 for QKᵀ), 2086 ct×ct (2032 for QKᵀ), 76470
ct×pt; QKᵀ itself takes 2.1 s.  Isolated 4-image test: wall 154.6 s, compute
21.8–24.0 s/img, QKᵀ 8.3 s total; keygen 27.2 s, setup 26.6 s, arena 50.1 GB,
peak GPU 50.73 GB, bundle 12.95 GB (148 rotation keys + relin); output 16
score ciphertexts = 83.9 MB; client decrypt 0.28 s.  Scores match exact FP64
to **1.25e-5** relative (max abs 1.75e-3 on a max score of 10.1) and native
BF16 to 3.00e-3.  The remaining image-chain blocker is **window softmax**
(see §7 and the softmax probe).

### Alternate Perseus blocked/PCMM path: real-CKKS full block 0 (planned run)

The previous-session blocked/PCMM scaffold was repaired (four bugs: `fullatt`,
residual block grouping `B.K`→`B.Kh`, `TableRope.vision`, window-attention
join) and calibrated for vision block 0:

- **Configs fitted** on the 16 calibration images (`scripts/fit_vision_block0.py`):
  RMSNorm inverse-sqrt fits (error 8.0e-6 / 7.4e-6), SiLU THOR fit (gmax 9.094,
  max error 3.9e-7), window softmax THOR fit (clip [-17.39, 16.49], d1/d2=4/4,
  gs 10, refine [9,9]), saved as `results/vision_block0_configs.json`.
  PCMM band shifts were calibrated from a fake pass
  (`results/pcmm_calib_block0.json`: emb 1.72, qkv 2.27, out 4.40, gate_up
  5.27, down 15.92).
- **Plan**: `make_plan.sh` on the real-weight graph produced 1 block with
  **230 placements** (158 placements + 2 hints + 70 deliberate), bts_level 36,
  max_level 50, saved as `results/vision_block0_plan.json`.
- **Real CKKS/GPU planned run** (`run_vision.py --plan ... --layers 1`),
  real weights, real patch rows, window attention + FFN + residual:

| image | split | rel L2 vs HF block_out | max abs | rel L2 vs vision_ref |
|---|---|---|---|---|
| color_blocks_200 | validation | 0.00357 | 0.061 | 0.00057 |
| geometry_300 | test | 0.00344 | 0.061 | 0.00043 |
| random_rgb_301 | test | 0.00341 | 0.088 | 0.00028 |
| gradient_302 | test | 0.00756 | 0.103 | 0.00161 |
| color_blocks_303 | test | 0.00367 | 0.069 | 0.00058 |
| geometry_400 | holdout2 | 0.00340 | 0.068 | 0.00044 |
| random_rgb_401 | holdout2 | 0.00344 | 0.114 | 0.00023 |
| gradient_402 | holdout2 | 0.00751 | 0.091 | 0.00166 |
| checkerboard_403 | holdout2 | 0.00339 | 0.056 | 0.00031 |

Seven of nine images are 0.34–0.37% relative L2; the two gradient images are
0.75%.  CKKS vs `vision_ref` is 0.023–0.166%.  **This is a real CKKS/GPU
result with real bootstraps**: 160 single bootstrap steps executed (plan had
230 placements), 0 complex pairs/batches; compile ~11 s (record 4.5 + compile
6.5), session ~18 s (keygen ~12), planned run **5.4–5.5 s per image**;
1 program, 6 registers, 533 plaintext keys (417 distinct), 5 PCMM linears,
153 rotation keys, arena total **46.13 GB**.  It is a **single-process planned
run** (Perseus example style; client secret and evaluator in one process), not
the two-process functional isolation used for the column-packed FFN, and it
covers **block 0 only**.  Before this planned run, the same configs/weights
matched HF `block_out` to 0.33–0.76% on the CPU fake twin
(`results/vision_block0_fake_results.json`).

### Blocks 0..7 extension (round 6)

- Captured per-layer calibration stats for blocks 0..7 (`capture_layers.py`, 24
  images, 83.7 s) and fitted norm/SiLU/softmax configs per block
  (`fit_vision_layers.py`): window blocks T=64, full-attention block 7 T=256
  (clip [-34.36, 43.80]); `results/vision_l8_configs.json`.
- Real weights + fitted configs, CPU fake twin, 8 blocks (including full-attn
  block 7): 386.3 s, 512 rotation keys;
  hidden vs `vision_ref` **max abs 0.00708, rel L2 1.72e-4** (|ref|max 41.2).
  PCMM calib for all 8 blocks in `results/pcmm_calib_l8.json`.
- `make_plan.sh` produced 8 block plans: 1991 bootstraps total; placements
  [158,194,174,190,192,160,144,230]; exits level 28, exit degrees
  [1,2,2,2,2,2,2,2].
- **Planned 8-block GPU compile failed** at block_1:
  `[plan_deg_error] v_22 expected deg 2 actual 1` (60 errors).  Deeper
  diagnosis: `v_22` is the early node `mult_i(anon_20112)` in `blk1.ln_1`
  (graph shadow deg 1); re-planning block_1 alone with
  `FIRST_ENTRY_LEVEL=28 FIRST_ENTRY_DEG=1` still pins `v_22` at deg 2, so this
  is a planner-vs-runtime anonymous-input degree mismatch, not just the
  block_0 exit degree.  Removing the PCMM calib/shift or passing the full
  capture env did not fix it; `BTS_OUT_DEG=2` breaks block_0 (29864 errors).
  Also `make_plan` warned that block 7 has 52 variables predicted past the
  envelope without a placed/hinted refresh.  No 8-block GPU result is claimed;
  see `results/vision_l8_plan_notes.txt` for the diagnosis and next steps.

### Multi-block planned GPU: blocks 0..6 in real CKKS (round 9)

Two bugs blocked multi-block planned runs; both are fixed:

1. **Planner KV-entry degree**: non-entry anonymous inputs were treated as
   KV-cache entries (degree 2). Setting `KV_ENTRY_LEVEL=28 KV_ENTRY_DEG=1`
   makes block 1..7 anonymous inputs deg 1; block 0 keeps the old plan because
   its other anonymous inputs are patch-embed outputs at level 32. Use a mixed
   plan dir (block0 old + block1..7 KV-fixed).
2. **PCMM linear naming**: `QwenVisionPlannedPrefill.linears()` keyed linears
   by bare roles, so block 1 overwrote block 0 and the session declared only
   the last block's linears (`b0.qkv not declared`). Keying by `lin.name` fixes it.

Real CKKS/GPU planned results (all vs `vision_ref`, single-process plans):

| blocks | images | rel L2 | bootstrap steps | run | memory |
|---|---|---|---|---|---|
| 0..1 | 5 (val + 4 test) | 0.00019–0.00072 | 363 | 11.2 s | 46.9 GB |
| 0..3 | validation | 0.000247 | 739 | 22.3 s | 47.7 GB |
| 0..6 | 8 images: validation / 4 test / 3 holdout2 | 0.000250 / 0.000356–0.00137 / 0.000208–0.000990 | 1229 | 38.0 s | 49.2 GB |

8-block plan (1983 bootstraps, exits all 28/1) compiles, but **session setup
OOMs**: plan needs 118.7 GB, device has 101.4 GB free; `replay.slab` alone is
71.3 GB. Trying `VISION_SCHEDULE=program` (capture order, fewer live
ciphertexts than the default `siblings`) gave the same result: slab 68.1 GB,
total needed 118.8 GB. The slab is intrinsic to the block7 full-attention
program. Full-attention block 7 is therefore still covered only by the CPU fake
8-block forward (rel 1.72e-4), not by real CKKS. The 8-block plan also warns
block 7 has 52 vars predicted past the envelope. Reducing `--pt-rows 4
--stc-cache 2` also leaves the slab at 67,977 MB (total 113.2 GB, OOM), so
those knobs do not help. Next memory options: stage split (run 0..6, hand off
ciphertexts, then block7 alone), chunk heads/keys in block7, `PF_ATTN_PACK`/
`PF_ATTN_BSGS` attention packing replan, or a larger/multi-GPU device.
A direct `PF_ATTN_PACK=3` fake capture was attempted and fails at block7 with
`KeyError: no rotation key for 32000`; packed attention needs rotation steps
outside `vision_rot_steps` (base BSGS + RoPE + 26), so it requires an extended
rotation scope/plan before evaluation.

The 8-block fake (CPU twin, includes full-attention block 7) was extended to
three images: validation color_blocks_200 1.72e-4, holdout2 geometry_400
2.03e-4, test gradient_302 2.68e-4 vs `vision_ref` (each ~380–386 s, 512
rotation keys). This validates the full-attention block 7 wiring on unseen
images, but it is **fake arithmetic**, not CKKS.

### 8-block real CKKS (including full-attention block 7): `no_batch` (round 14)

The 8-block plan compiled but session setup OOM'd with the default batched
compile (118.7 GB needed vs 101.4 GB free; `replay.slab` 71.3 GB). Compiling
with **`no_batch=True`** (`QwenVisionPlannedPrefill.prepare`, batched refresh
siblings no longer kept live) drops `replay.slab` to **21.2 GB** and the session
to **66.4 GB**; the run executes **1465 single bootstrap steps** (0 batches).

| blocks | images | rel L2 vs vision_ref | boots | run | memory |
|---|---|---|---|---|---|
| 0..7 (full tower) | 4: val + 2 test + holdout2 | 0.000344 / 0.000399, 0.00134 / 0.000357 | 1465 | 48.4 s | 66.4 GB |

- compile 87 s, setup 44.6 s; 48 registers, 33 PCMM linears, 4908 PT keys
  (1256 distinct), 153 rotation keys.
- Full-attention block 7 is now real CKKS (previously fake-only).  Blocks 8..31,
  merger, decoder, LM head and full-vocab first token remain.

### All-32-block capture and deep-block outlier finding (round 8)

- Captured per-layer calibration stats for **all 32 blocks** (`capture_layers.py
  --layers 32`, 24 images, 342 s; manifest
  `results/vision_l32_capture_manifest.json`).
- Fitting blocks 0..16 works with the same Chebyshev configs as block 0
  (block 7/15 full-attention T=256; norm err 6e-6..1e-5; SiLU gmax 4.2..15.1).
- **Block 17** needs relaxed norm targets (1.9e-5/4.8e-5) and has **SiLU
  gmax 87.0** (fit err 2.0e-3); **block 18** fails: no degree-31 Chebyshev norm
  chain meets 2e-4 on normalized range [1.9e-7, 0.153]; relaxing the target
  all the way to 1e-2 still fails, and even **degree 95** cannot meet 1e-3 or
  1e-2.  Block17 norm can be fitted at deg60/39 (target 1e-3, err ~9e-4) but
  its SiLU gmax is 87 (fit err 2e-3); block18 SiLU gmax is only 7.78, so the
  unresolved issue there is the RMSNorm dynamic range, not SiLU.
`norm_blocked` only supports a global `cfg.epsilon` term before the
inverse-sqrt polynomial (no per-token/per-channel range-reduction hook);
raising it enough to narrow block18's range would corrupt normal tokens.
The fix therefore requires model-level range reduction or a different
norm approximation, not a config change.
- Cause: genuine deep-block outlier tokens/channels. `gate_absmax_17` reaches
  92.5 (`gradient_202`), 87.0 (`color_blocks_101`); block-18 `norm1_in` mean
  square spans 0.55..112466, absmax 11648. A single per-block range does not
  cover this; per-token/per-channel range handling (or clipping/normalization)
  is needed before 32-block configs/plans. No 32-layer config file was written
  and no 32-block CKKS run exists.

## 5 · Security parameters and boundary

This work uses the upstream Perseus `n32` chain at commit
`fdf599841c78d27ac921aef655f67bef02f6ff79` (`pc-core/src/params.rs`
`ChainSpec::n32`, `Security::Classic128`, OpenFHE-compatible parameter
generation):

- ring degree `N=65536` (`logN=16`); slots `S=32768` as a real payload
  (`complex_payload=True`; no complex two-payload reuse in these experiments);
- 54 Q primes (27 composite levels × 2), each 26.50–28.00 bits, `logQ ≈
  1453.7` bits; 9 special primes, 27.94–27.98 bits, `logP ≈ 251.65` bits;
- `scaling_bits=54`, `first_mod_bits=56`, `composite_degree=2`,
  `num_levels=27`, `dnum=6`, `special_bits=28`;
- secret: uniform ternary main key; sparse `h`-weight encapsulation key for
  export/encapsulation; FFN keys: 1 relin + 22 rotation keys (steps 256…30720,
  multiples of `M=256`); the window/RoPE chain adds steps 16, 32, 32736, 32752
  (26 rotation keys, bundle 2.37 GB); the QKᵀ chain adds all ±1..±63 row shifts
  (148 rotation keys + relin = 149 keys, bundle 12.95 GB, arena 50.1 GB); no
  conjugation key;
- bootstrapping: configured `auto_bts_level=44`; **0 bootstraps executed**
  (final levels 40–42 < 44); no debug refresh;
- security basis: upstream `ChainSpec::n32` declares Classical 128-bit
  security with an OpenFHE-compatible chain; **not independently audited**;
  the source of truth is the pinned Perseus commit.  If an external review is
  required, re-check the parameter generation against the HE-standard table
  before deployment.
- isolation: two processes under one OS account and filesystem.  The evaluator
  receives public weights, public plan, the evaluation bundle (no secret key)
  and ciphertext frames; the client keeps the secret key and plaintext image
  activations.  This is **functional isolation only**, not a security boundary.
  The client secret is stored only in the private run directory for recovery;
  it is never passed to the evaluator.
- No attribute heads, labels, prompts derived from labels, training, or medical
  evaluation were used; only synthetic images and the fixed public question.

## 6 · Reproduce

Environment (one-time, outside the repo; see `HANDOFF.md` for the exact
version pins): CUDA 13.2, Rust 1.99.1, Python 3.12, Perseus pinned commit with
`maturin develop --release`, and a separate Transformers 4.51.3 venv for
native capture.  Set `PERSEUS_DIR`, `CAPTURE`, `WEIGHTS`, `PLAN`, `OUT`,
`SOURCE`.

```bash
# 0. tests (CPU mirror; Perseus' NumpyOps)
PERSEUS_DIR=... bash experiments/adaptive_column_fhe/run_tests.sh

# 1. fetch official weights at the pinned revision (block0+patch or all visual.*)
python experiments/adaptive_column_fhe/scripts/fetch_tensors.py \
  --out "$WEIGHTS" --preset block0
python experiments/adaptive_column_fhe/scripts/fetch_tensors.py \
  --out "$WEIGHTS" --preset visual

# 2. capture official block-0 activations (run in the Transformers 4.51.3 env)
"$REF_PY" -m experiments.adaptive_column_fhe.vision_capture \
  --weights "$WEIGHTS" --out "$CAPTURE" --set main --layers 1
"$REF_PY" -m experiments.adaptive_column_fhe.vision_capture \
  --weights "$WEIGHTS" --out "$CAPTURE_H2" --set holdout2 --layers 1

# 3. freeze the public plan (calibration+validation only; test untouched)
python -m experiments.adaptive_column_fhe.plan --capture "$CAPTURE" \
  --weights "$WEIGHTS" --out "$PLAN_V2"
python experiments/adaptive_column_fhe/scripts/make_plan_v3.py \
  --capture "$CAPTURE" --weights "$WEIGHTS" --base-plan "$PLAN_V2" --out "$PLAN"
python experiments/adaptive_column_fhe/scripts/make_block0_plan.py \
  --capture "$CAPTURE" --capture-holdout "$CAPTURE_H2" --out "$PLAN0"

# 4. full FFN replay (client/evaluator in separate processes)
CAPTURE=... WEIGHTS=... PLAN=.../plan_v3_public.json OUT=.../ffn_C \
  VARIANT=C MODE=isolated PERSEUS_DIR=... \
  bash experiments/adaptive_column_fhe/run_ffn.sh

# 5. partial image -> patch -> norm1 -> QKV
CAPTURE=... WEIGHTS=... PLAN=.../plan_block0_partial.json OUT=.../block0 \
  MODE=isolated PERSEUS_DIR=... \
  bash experiments/adaptive_column_fhe/run_block0_partial.sh

# 6. partial image -> patch -> window order -> norm1 -> QKV -> 2-D RoPE
CAPTURE=... WEIGHTS=... PLAN=.../plan_block0_partial.json OUT=.../rope \
  MODE=isolated PERSEUS_DIR=... \
  bash experiments/adaptive_column_fhe/run_block0_rope.sh

# 7. partial image -> ... -> RoPE -> QK^T window scores (d32 norm1 plan)
CAPTURE=... WEIGHTS=... PLAN=.../plan_block0_partial_d32.json OUT=.../qk \
  MODE=isolated PERSEUS_DIR=... \
  bash experiments/adaptive_column_fhe/run_block0_qk.sh

# 8. alternate blocked/PCMM path: fit block0 configs, then fake-twin full block0
PERSEUS_DIR=... python experiments/adaptive_column_fhe/scripts/fit_vision_block0.py \
  --capture "$CAPTURE" --weights "$WEIGHTS" --out "$OUT/vision_block0_configs.json"
# then (server, Perseus venv) run_vision.py --fake --layers 1 --checkpoint "$WEIGHTS" \
#   --configs "$OUT/vision_block0_configs.json" --patch-rows ... --out ...
# see results/alternate_blocked_path.txt and results/vision_block0_fake_results.json

# 8. zero-rotation pure-column control
OUT=.../pure PERSEUS_DIR=... bash experiments/adaptive_column_fhe/run_pure_column.sh
```

`results/plan_v3_public.json` and `results/plan_block0_partial.json` contain the
frozen coefficients, ordering, degrees and RMSNorm plans; `results/summary.json`
contains all aggregate metrics and operation counts.  Private run directories
(activations, decrypted outputs, client secret, key bundle, logs) are intentionally
outside Git.

### Recovery / key-and-bundle reuse check

Two fresh isolated processes were run on `geometry_300` with C, b=8, T=27: the
first generated keys (`recovery_C_src`, wall 58.8 s); the second reused the
saved `client_secret.bin` and `work/eval.pckb` (`recovery_C_reuse`, wall 54.6 s,
keygen skipped).  The decrypted Y arrays differ by `max_abs` 3.87e-10 and
`rel_l2` 8.48e-11 (CKKS encryption randomness only); F difference is 3.87e-10
max.  This validates recovery of compatible client key + evaluation bundle in
new processes and re-execution from the client-encrypted input.  **No
mid-circuit ciphertext checkpoint is claimed**; the recompute boundary is the
encrypted input (~30–58 s per image).

## 7 · What is not done / next blockers

1. **Full vision block 0.**  The image chain now reaches encrypted QKᵀ window
   scores; the next operator is **window softmax** (64-token windows), then AV,
   output projection and residual.  The QKᵀ scores leave at **level 42** with
   the d32 norm1 plan, only two levels before `level_limit=44`; the eager
   Perseus `FheOps` has **no bootstrap routes** (`crates/pc-py/src/fhe.rs`
   lines 9 and 408-442): a reactive refresh raises `NotImplementedError`, and
   `debug_refresh` is prohibited plaintext refresh.  So softmax cannot be
   appended in the current eager column-packed harness without a planned
   `Program.run` replay or a different attention/prefill layout.
   The softmax feasibility probe (`results/softmax_probe.txt`) shows why a
   simple polynomial is not enough:
   - per-head shifted scores span [-19.52, 0.25]; row-shifted scores span
     [-18.20, 0]; row max spans [-1.44, 11.70]; D = Σ exp(s-rowmax) ∈ [1, 62.6].
     A per-head global shift makes some row denominators near 0, so a
     **row-max reduction** is required (a 64-way max circuit).
   - exp needs degree ≥16 (~7.4e-6 probability error) or ≥20 (~2.2e-8);
     even with exact row max, a degree-20 Chebyshev 1/D on [1,64] has 13%
     relative error, and combined exp20/inv12 gives **28% attention-output
     error**.  Newton reciprocal from a constant initial guess needs ~10
     iterations (~40 levels) at this D range.
   - Easy row shifts were also tested (`results/softmax_shift_probe.txt`):
     self-score shift gives D up to 4.9e7, row-mean shift up to 1.6e5, so both
     are rejected; even exact row max + exp24/inv16 Chebyshev still leaves
     12.2% attention-output error.  A row-max reduction plus Newton or planned
     bootstrap reciprocal is required.
   - AV is another ct×ct pass, then output projection + residual; there is no
     level budget for this sequence without bootstrap.
   - The alternate blocked/PCMM path now has a **full block-0 fake-twin
     result** with real weights, fitted configs and PCMM calibration
     (`results/vision_block0_fake_results.json`): 0.33–0.76% rel L2 vs HF
     `block_out` on 8 test/holdout images.  This is CPU fake arithmetic, not
     CKKS/GPU; plan compile + planned bootstrap remain.  The 8-block structural
     capture (including full-attention block 7) also succeeds.
   Real-CKKS planned GPU now reaches the **full 8-block vision prefix
   (blocks 0..7, including full-attention block 7)**: 1465 bootstrap steps,
   0.000344–0.00134 vs `vision_ref`, 48 s, 66.4 GB, using `no_batch` compile
   (slab 71.3 → 21.2 GB).  Blocks 8..31 need outlier-aware configs
   (block 17/18), then merger/image-row handoff and decoder.
2. **32-block vision tower + merger** (`route_a/qwen25vl/vision_ref.py` is a
   verified plaintext reference; all 390 `visual.*` tensors are cached).
   Block 0 is calibrated/planned/run in CKKS; blocks 0..7 are captured, fitted
   and fake-validated, with an 8-block plan; the 8-block planned GPU compile is
   blocked at the block0→block1 entry-degree mismatch.  All 32 blocks are now
   captured; naive per-block config fitting works for 0..16 but hits deep-block
   outliers at 17/18 (SiLU |x| ~92, RMS dynamic range ~2e5), so outlier-aware
   range handling is needed before 32-block configs/plans; merger and
   image-row handoff follow.
3. **64-layer language prefill + LM head + all 152064 logits.**  The full
   checkpoint is 66.9 GB and does not fit the 50 GB data disk; a complete run
   would also need PCMM/streaming weights, 64 decoder layers and a full-vocab
   head.  No partial-layer result is reported as a full-vocab first token.
4. **Mid-circuit ciphertext checkpoint/resume** is not implemented: the FFN run
   is short (~30–57 s/image), the window/RoPE chain ~20 s/image and QKᵀ
   ~23 s/image, so the documented recovery policy is to re-enter from the
   client-encrypted input with the saved client key/bundle (or fresh keys).
   No claim of resumed ciphertext state is made.


## Blocked after round 17

The experiment is blocked before blocks 8..31 / merger / decoder / full-vocab
first token:

- **RMSNorm dynamic range (blocks 17..31)**: Perseus `blocked.norm_blocked` has
  no per-token/per-channel range-reduction hook (only a global `epsilon`), and
  block18's normalized range [1.9e-7, 0.153] cannot be fitted by the Chebyshev
  + Newton chain even at degree 95 for target 1e-2.  A model-level range
  reduction or different norm approximation is required; config tuning cannot
  fix it.
- **Decoder/LM weights**: the complete Lingshu-32B decoder is ~66.9 GB while the
  data disk has ~40 GB free; LM head/152064 logits and full-vocab first token
  were therefore never run.
- **Column-packed chain**: still stops at encrypted QK^T; eager Perseus has no
  bootstrap route and planned softmax/AV is not implemented.

The farthest **real CKKS/GPU** chain is the 8-block vision prefix (blocks 0..7,
including full-attention block 7): 1465 single bootstrap steps, 48.4 s, 66.4 GB,
4 images rel L2 0.000344-0.00134 vs `vision_ref`; block 0 matches HF `block_out`
at 0.34-0.76% on 9 images.  All code, plans, configs, tests, results, and
reproduction notes are in this directory and `work/route_a/handoff_final_20261218/`.


### Deep-block RMSNorm resolved at fit level with Perseus rational norm (round 22)

- Captured all 32 vision blocks on the CPU node from the full Lingshu-32B weights
  (24 synthetic images, 491 s) and fitted blocks 0..15 configs (including full-attention
  blocks 7 and 15).
- Tested Perseus' existing **Rational Remez + Goldschmidt** norm fitter
  (`calibrate/approximations/norm.py`, 3/1 rational + Newton) on the actual per-token
  statistic values:
  - defaults (`gs_iters=12`, `nr_iters=3`) fail on blocks 18–20 (rel error p50 0.11–0.21,
    max 0.45) although they fit blocks 15–17 and 31;
  - running to the config's maximum iterations (**`gs_iters=18`, `nr_iters=8`**) fits
    **all blocks 18..31 to ~1e-16 relative error** on the actual tokens, across full and
    quantile-clipped bands. No new math is needed.
- This resolves the deep RMSNorm blocker at the fitting level; remaining:
  wire the rational branch into blocked RMSNorm (or route Qwen vision through the
  existing rational norm path), fit blocks 0..31, handle block17 SiLU gmax 87, then
  capture/plan 16→32 blocks on GPU.
- Details: `results/vision_rational_norm_probe.json`.



### Rational norm runtime branch verified in blocked RMSNorm (round 24)

- Implemented the rational Remez (3/1) + Goldschmidt + Newton branch in Perseus
  `blocked.norm_blocked` (`results/blocked_rmsnorm_rational.patch`); RMS V is
  converted to the fitter's z-domain with `W = V/dr`; Newton uses `nr_iters`.
- Verified on Perseus' numpy fake (N=4096, hid=256, dim=192, T=64):
  blocked rational RMSNorm vs exact (2·ios·x/sqrt(ms+eps), matching the Chebyshev
  convention) gives **max_abs 2.13e-14, rel_l2 1.80e-16**.
- Test: `scripts/test_blocked_rational.py`; result: `results/vision_rational_norm_runtime.json`.
- Still to do: fit rational configs for blocks 16..31 (softmax score rows for
  16..31 need transfer/capture), transfer visual weights/configs to GPU, capture/plan
  16 then 32 blocks; block17/31 SiLU and decoder/full-vocab remain.



### 16-block Lingshu vision fake twin completed (round 25)

- Visual weights fetched directly on the new GPU node (`fetch_tensors.py --preset visual`:
  390 tensors, 1.3 GB, ~3.5 min); whole-file CPU→GPU transfer was ~0.1 MB/s and abandoned.
- 16-block fake capture with real weights and fitted configs:
  **16 blocks, 512 rotation keys, 775.7 s**; hidden (window order) vs vision_ref:
  max abs 0.12, **rel L2 0.00202** (0.202%). This is ~12x worse than the 8-block fake
  (1.72e-4); block15 full attention/softmax or accumulated approximations need checking
  before any accuracy claim.
- PCMM calibration recorded (`results/vision_l16_fake_results.json`, local
  `handoff_lingshu_l16_20261220/pcmm_calib_l16.json`).
- 16-block plan started with `make_plan.sh` and `KV_ENTRY_LEVEL=28 KV_ENTRY_DEG=1`;
  block0 must still be replaced by a default-KV block0 plan. No 16-block real-CKKS yet.



### Full 32-block config fitted (round 26)

- ision_l32_configs.json now contains blocks 0..15 (Chebyshev) + blocks 16..31
  (rational Remez 3/1 + Goldschmidt gs18/nr8, SiLU d1=63/d2=27, softmax fitted per
  layer; T=256 for blocks 23 and 31).  Parse-validated via load_configs.
- Known caveats: block17 SiLU 1.7e-3, block31 SiLU 5.2e-5; some deep softmax clips
  are wide; merger still placeholders; no 32-block capture/plan/CKKS yet.


### 16-block real-CKKS Lingshu vision completed (round 27)

- 16 blocks (0..15, including full-attention block 7 and block 15) ran in **real CKKS/GPU**:
  16 programs, 96 registers, 9596 plaintext keys, 65 PCMM linears, 153 rotation keys;
  compile 136 s (record 68.9 + compile 66.8), session setup 69.7 s (keygen 10.2 s),
  run 95.0 s, total memory 70.9 GB (replay.slab 21.3 GB).
- hidden (256x1280) vs vision_ref: max abs **0.126**, rel L2 **0.00212 (0.212%)**,
  consistent with the 16-block fake (0.00202).  Single-process planned run; block0 uses
  the old default-KV plan, blocks1..15 use KV_ENTRY_LEVEL=28/DEG=1; pcmm_calib_l16.
- Still only 16/32 vision blocks; 0.212% error is ~1.5x worst 8-block real-CKKS and
  needs investigation; no merger/decoder/LM/first token.


### 32-block fake capture: accuracy degrades sharply (round 28)

- 32-block fake with real weights + ision_l32_configs.json: 1635.1 s, 512 rotation
  keys; hidden vs vision_ref max abs 1.1e3, **rel L2 0.0434 (4.34%)** (ref max 2.54e4).
- This is much worse than 16-block fake (0.00202) / 16-block real CKKS (0.00212) and is
  not yet usable as an accuracy result. Likely contributors: block17 SiLU (1.7e-3),
  block31 SiLU (5.2e-5), wide deep softmax clips, or the rational norm runtime branch
  with real gamma/out_scale.  No 32-block plan/CKKS yet; 32-block memory unknown.


### Deep-block SiLU fit sensitivity; improved configs (round 29)

- it_silu(gmax, safety, d1, d2) is very sensitive to safety at large gmax.
  With safety=1.5/d1=63/d2=27 (32-block config): block17 err 1.73e-3, block31 5.23e-5.
  With **safety=1.0, d1=95, d2=43**: block17 **6.12e-6**, block31 **1.23e-6**, all
  blocks 16..31 <=9.3e-8 except block17.  ision_l32_configs_v2.json uses this for
  blocks 16..31; a 32-block fake rerun is in progress to see whether the 4.34% error
  drops.  Caveat: higher d1/d2 may increase circuit degree/plan cost.


### 32-block fake v2: SiLU fix halves error to 2.37% (round 29)

- With deep SiLU safety=1.0/d1=95/d2=43, 32-block fake error drops from 4.34% to
  **2.37%** (max abs 1.1e3 -> 601; 1754.8 s).  Still not usable: remaining suspects
  are deep softmax approximations (wide clips), block23/31 full-attention, rational
  norm at real deep scale, and accumulation (ref max 2.54e4).  No 32-block plan/CKKS.


### Deep softmax approximation is accurate on actual rows (round 30)

- Evaluated fitted softmax configs on 500 actual score rows per block:
  max abs probability error <= 7.22e-6 across all 32 blocks (p99 <= 1e-6); deep blocks
  16..31 max 5.82e-7..7.22e-6.  Wide deep clips are not causing the 2.37% error.
- Remaining suspects: rational norm runtime at real deep scales/gamma folding,
  block23/31 full-attention, and accumulation (ref max 2.54e4).  A 24-block prefix
  fake run is bracketing these.


### 24-block bracket: error already 1.96% by block23 (round 30)

- 24-block prefix fake (v2 config): 1258.1 s, hidden vs vision_ref max 231 / **rel 1.96%**
  (ref max 1.17e4).  Error grows 0.202% (16 blocks) -> 1.96% (24 blocks); 32 blocks only
  adds 1.96% -> 2.37%, so blocks 16..23 dominate and blocks24..31 are not the main cause.
- Deep softmax is accurate (<=7.2e-6 on actual rows) and deep SiLU <=6.1e-6, so remaining
  suspects are rational norm runtime at real deep scales/gamma folding, block23 full
  attention, or accumulation.  A 23-block prefix run (excludes block23) is running.


### Rational norm runtime validated on real block18 inputs (round 31)

- Real block18 norm1/norm2 inputs from the 32-block capture: blocked rational RMSNorm
  (N=8192, hid=dim=1280, T=32) vs exact 2*ios*x/sqrt(ms+eps): **n1 rel 1.66e-16,
  n2 rel 1.53e-16**.  Rational-norm runtime is not the 24/32-block error source.
- Remaining suspects for 1.96%/2.37%: block23 (or block17) attention/full-attention,
  softmax tails outside the 500 sampled rows, or accumulation.  A 23-block prefix
  (blocks 0..22, excludes block23 full-attention) is running.


### 23-block bracket: block23 full-attention is not the cause (round 32)

- 23-block prefix (blocks 0..22, no block23): 1159.5 s, hidden vs vision_ref max 231,
  **rel 1.96%** — identical to 24-block (max 231, 1.96%).  Adding block23 full-attention
  changes nothing, so the 0.2% -> 1.96% growth occurs in blocks16..22.
- With rational norm, deep softmax, and SiLU all cleared, an 18-block prefix (blocks
  0..17) is running to test whether block16/17 (notably block17 wide-gmax SiLU/attention)
  causes the jump or whether blocks18..22 do.


### 18-block bracket: error jumps by block17 (round 33)

- 18-block prefix (blocks 0..17): 891.0 s, hidden vs vision_ref max 231, **rel 1.97%** —
  same as 23/24 blocks (1.96%).  Since 16 blocks is 0.202%, almost all error growth
  happens in **block16 or block17**; blocks18..31 add only 1.97% -> 2.37%.
- Block23 full-attention ruled out; rational norm/softmax/SiLU fit errors all tiny.
  Prime suspect is block17 (wide gmax 86.5 SiLU); higher-degree SiLU fits cannot get
  below 6.1e-6.  A 17-block prefix (blocks 0..16) is running to separate block16 vs 17.


### Rational norm exact on real block16/17/18 inputs (round 34)

- Real block16/17/18 norm1/norm2 inputs (first calibration image, 32 tokens), same
  Perseus fake harness: all rel L2 1.54e-16..1.73e-16.  The rational norm runtime is
  therefore cleared for the exact blocks where the error jumps; remaining block16/17
  candidates are block17 wide-gmax SiLU (6.12e-6 absolute fit error, irreducible by
  degree) or an attention/RoPE issue.  17-block prefix (blocks 0..16) is running.


### 17-block bracket: block17 is the error jump (round 34)

- 17-block prefix (blocks 0..16): 837.7 s, hidden max 3.01 / **rel 0.397%** (ref max 758).
- 18-block prefix (adds block17): max 231 / **rel 1.97%** (ref max 1.17e4).
- So block16 adds only 0.2% -> 0.397%; **block17 is the dominant jump**.  Norm is exact
  on real block16/17/18 (rel 1.5-1.7e-16); deep softmax accurate; block17 SiLU 6.12e-6.
  Remaining block17 suspects: SiLU runtime/out-of-band gate behavior (xmax=86.5),
  rational norm extrapolation if fake inputs leave the fitted band, or attention/RoPE.


### Block17 diagnostics; out-of-band SiLU test (round 35)

- 17-block prefix: rel 0.397% (ref max 758); adding block17 jumps to 1.97% (ref max
  1.17e4).  Block17 HF calibration ranges: gate max 86.5, norm1 ms up to 485, attention
  scores -17.7..32.5 (clip [-32.8,47.5] has margin).  Rational norm exact on real
  block16/17/18 inputs; deep softmax accurate on all rows; SiLU v2 fit 6.12e-6.
- Running test: 18-block prefix with block17 SiLU safety=1.5,d1=95,d2=43
  (xmax=129.75, fit err 3.70e-4) to test whether fake block17 gate exceeds v2's
  xmax=86.5 and extrapolates.  If the error drops, tune safety; otherwise inspect
  block17 norm band / attention with fake inputs.


### Block17 SiLU safety sweep: safety=1.5 cuts 1.97% -> 1.73% (round 36)

- Block17 SiLU v2 (safety=1.0, xmax=86.5, fit 6.12e-6): 18-block rel 1.97%.
- safety=1.5 (xmax=129.75, fit 3.70e-4): 18-block rel **1.73%** (max 203).
  So part of the block17 jump is out-of-band gate extrapolation; yet 1.73% remains.
- Higher degree at safety 1.2/1.5 does not improve fit (up to 191/95); safety=1.2
  (xmax=103.8, fit 2.44e-5) is running to see whether 103.8 covers the fake gate max.


### Block17 v4: safety=1.2 gives 1.75%; remaining ~1.74% is not SiLU fit (round 36)

- Block17 SiLU safety=1.2 (xmax=103.8, fit 2.44e-5): 18-block rel **1.75%**
  (max 205), essentially same as safety=1.5 (1.73%) and both better than safety=1.0
  (1.97%).  Since fit errors differ 15x but results match, the remaining ~1.74% is not
  block17 SiLU fit quality; v2 was out-of-range at xmax=86.5, while v3/v4 cover the
  fake gate range.
- 17-block prefix: 0.397% at ref max 758; block17 raises ref max to 1.17e4 (15x).
  Leading hypothesis: block17 amplifies the earlier 0.4% error (or has an attention/
  norm-band effect).  Next: save fake block16 hidden and compare reference block17 on
  it against fake block17 output.


## ERROR-METRIC CORRECTION (round 37): log `rel` was max/refmax, not L2

- `run_vision._compare` prints `rel = max|err| / |ref|max`. Earlier notes labelled
  17/18/23/24/32-block values as "rel L2"; they are **max-relative** errors, not L2.
- Measured true L2: 16-block real CKKS **0.218%**; fake16 **0.286%**; 18-block fake
  **0.427%**.  True L2 for 24/32 blocks was not measured (logs only give max/refmax
  1.96% / 2.37%).
- **Block17 is NOT a bug**: applying reference block17 to fake16 reproduces fake17 to
  **rel_l2 0.0715%** (max abs 11.9).  Inherited block16 error is 0.286% L2; block17
  amplifies it to 0.427% L2.  The apparent "0.2% -> 1.97% jump" is mostly the
  max-relative metric on exploding deep outliers (ref max 1.17e4 at block17/18).
- Details: `results/error_metric_correction.json`; taps run
  `handoff_lingshu_l32_20261220/l18_taps*`.  A 32-block plan (`qwen_vision_l32_kv1`,
  KV_ENTRY_LEVEL=28/DEG=1) was started after this correction; block0 must still be
  replaced by a default-KV block0 plan, and 32-block memory is untested.


## Round 38: block17 cleared (taps), true L2 metrics, GPU node outage

- Taps analysis: reference block17 on fake16 reproduces fake17 to rel_l2 **0.0715%**
  (max 11.9).  Block17 is correct; error inherits block16 (0.286% L2) and is amplified
  to 0.427% L2 at 18 blocks.  The earlier max-relative 0.2% -> 1.97% is mostly the
  exploding outlier (ref max 59 -> 758 -> 1.17e4), not an L2 jump.
- True L2: 16-block real CKKS 0.218%, fake16 0.286%, 18-block fake 0.427%.
  True 24/32-block L2 not measured yet.
- 32-block plan and a 32-block fake --out L2 run were in progress when the GPU node
  became unreachable (SSH port 19959 connection refused/timeouts; CPU node reachable).
  No 32-block results were captured; 16-block real CKKS remains the farthest chain.
- Details: results/vision_block17_taps_analysis.json, error_metric_correction.json.


## Round 39: CPU 32-block reference; GPU node still unreachable

- GPU node still unreachable (SSH port 19959 timeouts/refused); 32-block plan and
  32-block fake L2 run were interrupted and no results were captured.
- While waiting, computed the CPU-only 32-block vision + merger reference:
  39.4 s; 
ef32_window (256x1280), 
ef32_tokens_raster (64x5120, decoder input);
  hashes in 
esults/vision_l32_reference.json; scripts scripts/cpu_ref32.py.
  This gives a ready 32-block/merger validation target for when GPU returns.
- True L2 remains: 16-block real CKKS 0.218%, fake16 0.286%, 18-block fake 0.427%;
  24/32-block true L2 not measured.  Farthest real CKKS chain remains 16/32 vision.


## Round 40: GPU outage persists (3rd consecutive round); goal blocked

- GPU node still unreachable (SSH 19959); 32-block plan/L2 interrupted.  Added
  results/GPU_OUTAGE_RESUME.md and resume scripts (start_plan_l32, finish_l32_plan,
  run_l32_planned, run_l32_l2).  CPU 32-block+merger reference and 16-block real CKKS
  (true L2 0.218%) remain archived.  Goal marked blocked on the unreachable GPU node.


## Round 41 migration: new westb GPU, Perseus rebuilt, 32-block true L2

- Migrated the experiment to the new westb RTX PRO 6000 VM (fresh image):
  installed CUDA 13.2 (4.35 GB) and Rust 1.99.1, built Perseus from source
  (maturin develop --release, perseus._pc ok), uploaded repo at a9badd1,
  Perseus source + blocked rational-norm patch, configs and ref32; fetched
  visual.* (390 tensors, 1.3 GB) directly from hf-mirror.
- 32-block fake capture with vision_l32_configs_v2: 1620.6 s, 512 rotation keys.
  hidden vs vision_ref: max_abs 601.13, max/refmax 2.3698%, **true L2 1.4424%**
  (ref max 25366.2).  This is the first true-L2 measurement for 32 blocks; the
  earlier 2.37% was max/refmax.
- 32-block plan (qwen_vision_l32_kv1, KV_ENTRY_LEVEL=28, KV_ENTRY_DEG=1) is
  running on the new VM.  Block17 remains cleared by taps (reference block17 on
  fake16 matches fake17 to 0.0715% L2); error is inherited/amplified.
- 32-block real CKKS and its memory are still untested (16 blocks used 70.9 GB).


## Round 42: 32/32 Lingshu vision blocks in REAL CKKS on new westb VM

- After migrating to the new westb RTX PRO 6000 VM (CUDA 13.2 + Rust 1.99.1 +
  Perseus built from source; visual.* fetched from hf-mirror), the 32-block fake
  (1620.6 s; true L2 1.44%) and 32-block plan (qwen_vision_l32_kv1) completed.
- **32-block real CKKS planned run completed** (blocks 0..31 incl. full-attention
  7,15,23,31): 32 programs, 192 registers, 19112 plaintext keys, 129 PCMM linears,
  153 rotation keys; compile 258 s, session setup 102.1 s, run **221.9 s**,
  total memory **78.8 GB** (79.3 GB GPU) — fits 96 GB, no stage split needed.
- hidden vs vision_ref: max_abs 1010.9, max/refmax 3.99%, **true L2 2.10%**
  (fake32 true L2 1.44%; 16-block real L2 0.218%).  Single-process planned run.
- **Still not done**: merger, 64-layer Qwen decoder, LM head 152064, first token,
  two-process isolation.  Farthest continuous real-CKKS chain is now **32/32
  vision blocks** (still before merger/decoder).


## Round 44: FHE32 vision + plaintext merger + exact decoder gives first token 'The'

- Plaintext merger applied to the FHE32 real-CKKS hidden: image tokens vs
  ref32_tokens_raster max_abs 2.14, max/refmax 2.90%, rel_l2 2.46%.
- Exact HF decoder (visual replaced by these FHE32 image tokens, CPU):
  **first token 785 = The** (top5: The, Color, A, RGB, the), identical to the
  fake32 tokens and the plaintext visual reference.  This validates the vision
  accuracy for first-token selection; it is a proxy, not an FHE merger/decoder.
- FHE merger and 64-layer decoder/LM head are still unimplemented; full Lingshu
  FHE first token remains unachieved.  Full decoder weights are transferring to
  the new westb VM (~2 GB / 66.9 GB at last check; ~3–7 MB/s).
