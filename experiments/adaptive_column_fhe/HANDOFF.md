# HANDOFF · Route A / adaptive column-packed CKKS (Lingshu-32B)

Updated: 2026-12-18 (Asia/Shanghai), second milestone.  Branch: `route-a/pro6000`.
**Latest verified code commit: `85fc0e27d141e9de4c5db846660281d9bbada336`**
(pushed to `origin/route-a/pro6000`).  Commits after it add only
documentation; `git log` shows the exact HEAD.  The repository is
`https://github.com/Chuang1024/FHE-MedVLM`.

## 1 · What the previous session left

- Checked out `route-a/pro6000` at `4679b9aac4ffd84ca8bb36da0f7365a346a47577`
  (the public `main` at handoff time) with uncommitted work:
  `route_a/native.py` (+2198 lines), `route_a/run.sh` (PERSEUS_REV marker),
  `route_a/streaming.py`, `route_a/calibrate.py`, `route_a/bench_streaming.py`,
  `route_a/qwen25vl/` and `route_a/test_native.py` / `test_streaming.py`.
- The old GPU instance (RTX PRO 6000, `sm_120`, CUDA 13.2) was shut down and
  its SSH endpoint was unreachable at handoff.  Only the local checkout, the
  Perseus source, small weight slices, and the previous session's transcript
  (which contains the old run JSONs) survived.
- **What was actually verified before the interruption:** the two independent
  projections (`patch` and `k0`), all three plaintext modes (`bf16`,
  `coeff16`, `int8`), both smoke (16 channels) and `FULL=1` (all output
  channels) on the old GPU.  Old `FULL` CKKS errors were ≤ 3.9e-12.  There was
  **no** GPU FFN, vision block, image-to-block-0 or end-to-end result.
- Preserved private handoff: `work/route_a/handoff_20261218/` (old HEAD,
  branches, status, reflog, worktree.patch 227 KB, old GPU JSONs, design notes).
  The old GPU JSONs are also embedded in `results/summary.json` under
  `baseline_route_a.old_gpu_full`.

## 2 · What was done on the new instance

New instance: RTX PRO 6000 Blackwell Server Edition (96 GB, driver 595.71.05,
CUDA runtime 12.8 preinstalled, 120 GiB cgroup RAM, 50 GB data + 30 GB root
disk).  Old instance data was not present.

1. Rebuilt the environment from scratch: CUDA Toolkit 13.2 (runfile), Rust
   1.99.1 via rsproxy, uv 0.14, Python 3.12 (miniconda), Perseus pinned
   `fdf599841c78d27ac921aef655f67bef02f6ff79` (source archive with
   `PERSEUS_REV`, `maturin develop --release`), and a separate Transformers
   4.51.3 reference venv.  `route_a/check.py --perseus` and the `route_a`
   unit tests pass.
2. Verified the official checkpoint: HF revision
   `36b98277cacb60db86f34b75ce0540b1ea35183c`; metadata SHA-256 match; fetched
   only `visual.*` tensors by HTTP Range (13 block-0+patch tensors = 42.7 MB;
   all 390 visual tensors = 1.33 GB).  The 66.9 GB full checkpoint was not
   downloaded.
3. Reproduced `route_a` `FULL=1` on the new GPU: 6/6 cases pass; patch CKKS
   max error ≤ 4.9e-12, k0 ≤ 3.4e-12 (new logs under
   `runs/baseline_*`; aggregate in `results/summary.json`).
4. Captured real vision block-0 activations with the official HF 4.51.3 vision
   tower: 16 calibration / 4 validation / 4 test synthetic images, plus a fresh
   4-image holdout2.  The pure-NumPy reference differs from HF BF16 by 0.25 %
   relative L2 (expected BF16 rounding).
5. Implemented and ran the **complete block-0 FFN in real CKKS**: client
   encrypts real X (10 column-packed ciphertexts), evaluator runs RMSNorm
   (`norm2`), Gate, Up, per-package fitted SiLU, Down (chunked, range-sorted
   channels) and residual, client decrypts only the 10 Y packs.  Variants
   B/C/D/Dsafe and both test splits are in the README/results.
6. Implemented a **partial encrypted image chain**: official processor
   `pixel_values` → encrypted patch projection → RMSNorm (`norm1`, degree 44 +
   Newton) → QKV linear+bias.  This was later extended by step 8.
7. Verified the **zero-rotation pure-column kernel** with real CKKS:
   `[1,3,7,9]×5 + [2,4,8,10]×6 = [17,39,83,105]`, max error 4.69e-13,
   0 rotations, 4 ct×pt.
8. Extended the image chain with a **server-side encrypted window permutation**
   (2-stage masked block-bit swap; 4 row rotations + 6 masked ct×pt per pack)
   and **2-D RoPE** on 16 heads (48 per-head packs, 40/88-column shifts), giving
   encrypted Q', K', V.  Verified on validation, test and holdout2; Q/K/V vs
   exact ~4e-7, vs native BF16 0.24–0.44 %.
9. Implemented the **QKᵀ/√80 window-score operator** on top of it: 148 rotation
   keys (±1..±63 row shifts), 16 head-score ciphertexts in a diagonal layout
   covering full 4×64×64 scores, plus the d32 norm1 plan to stay below the
   level limit (scores at level 42).  Scores match exact FP64 to 1.25e-5
   (test) and 2.02e-5 (holdout2), native BF16 to 3.0e-3; 4 test images
   isolated, 154.6 s wall, 21.8–24.0 s/image; holdout2 158.5 s, peak GPU
   50.73 GB.  The chain now stops before **window softmax**.
10. Repaired the alternate blocked/PCMM vision scaffold and calibrated it for
    full block 0: fixed `VISION.fullatt`, residual block grouping `B.K`→`B.Kh`,
    `TableRope.vision(plan)`, window-attention join, and local-weight loading.
    Fitted norm/SiLU/window-softmax configs on the 16 calibration images and
    recorded PCMM band shifts (`results/vision_block0_configs.json`,
    `results/pcmm_calib_block0.json`).  With **real weights and real patch
    rows** the CPU **fake twin** full block 0 matched HF `block_out` to
    0.33–0.76%.
11. **Planned the graph and ran block 0 in real CKKS/GPU**:
    `make_plan.sh` produced 230 placements (bts_level 36, max_level 50;
    `results/vision_block0_plan.json`).  The planned GPU run (`run_vision.py
    --plan bootstrap_placements/qwen_vision_probe --layers 1`) executed **160
    single bootstrap steps** and matched HF `block_out` at **0.34–0.76% rel L2**
    on 9 images (0.023–0.166% vs `vision_ref`): test geometry_300 0.00344,
    random_rgb_301 0.00341, gradient_302 0.00756, color_blocks_303 0.00367;
    holdout2 geometry_400 0.00340, random_rgb_401 0.00344, gradient_402
    0.00751, checkerboard_403 0.00339; validation color_blocks_200 0.00357.
    Compile ~11 s, session ~18 s (keygen ~12), planned run 5.4–5.5 s/image;
    153 rotation keys, total memory 46.13 GB.  Caveats: single-process planned
    run, block 0 only.
12. Extended to **blocks 0..7**: captured per-layer calibration stats
    (`capture_layers.py`, 24 images, 83.7 s), fitted norm/SiLU/softmax configs
    per block (`fit_vision_layers.py`; block 7 full attention T=256),
    fake-validated 8 blocks with real weights (386.3 s; hidden vs `vision_ref`
    rel 1.72e-4, max abs 0.00708) and recorded PCMM calib
    (`results/pcmm_calib_l8.json`).  `make_plan.sh` produced an 8-block plan
    (1991 bootstraps; placements [158,194,174,190,192,160,144,230]; exits
    level 28, degrees [1,2,2,2,2,2,2,2]).  **Planned 8-block GPU compile
    failed at block_1**: `[plan_deg_error] v_22 expected deg 2 actual 1`
    (60 errors).  `v_22` is the early node `mult_i(anon_20112)` in
    `blk1.ln_1`; re-planning block_1 with FIRST_ENTRY_DEG=1 still pins it at
    deg 2, so this is a planner-vs-runtime anonymous-input degree mismatch,
    not just the block0 exit.  Removing PCMM calib/shift0 or passing full
    capture env did not help; BTS_OUT_DEG=2 breaks block0.  Block7 also had
    52 vars predicted past the envelope.  No 8-block GPU result.
13. Captured calibration stats for **all 32 vision blocks** (342 s) and probed
    config fitting.  Blocks 0..16 fit as before; block 17 needs relaxed norm
    targets (1.9e-5/4.8e-5) and has SiLU gmax 87.0 (fit err 2e-3); block 18
    fails (norm dynamic range [1.9e-7,0.153], deg31 cannot meet 2e-4).
    Deep-block outliers are real (gate_absmax_17 92.5; block18 norm1 ms
    0.55..112466, absmax 11648).  No 32-layer config file; no 32-block CKKS
    run.  See `results/vision_l32_fit_probe.json`.
14. **Fixed two multi-block bugs and ran blocks 0..6 in real CKKS/GPU**:
    (a) planner treated non-entry anonymous inputs as KV-cache entries
    (deg 2); `KV_ENTRY_LEVEL=28 KV_ENTRY_DEG=1` fixes blocks 1..7, while
    block 0 keeps the old plan (its extra anon inputs are patch-embed outputs
    at level 32); (b) `QwenVisionPlannedPrefill.linears()` keyed PCMM weights
    by bare roles, so block 1 overwrote block 0 (`b0.qkv not declared`); keyed
    by `lin.name`.  Results: 2 blocks (5 images) 0.00019–0.00072 rel L2, 363
    bootstraps; 4 blocks (val) 0.000247, 739 bootstraps; **7 blocks (0..6)**
    0.000250 val / 0.000356 test / 0.000990 holdout2, 1229 bootstraps, 38 s
    run, 49.2 GB.  8-block plan (1983 bootstraps) compiles but session setup
    OOMs: 118.7 GB needed vs 101.4 GB free (replay.slab 71.3 GB), so
    full-attention block 7 is still fake-only.  See
    `results/vision_multi_block_gpu_results.json`.
15. Extended 7-block (0..6) real-CKKS evaluation to 5 images: validation
    color_blocks_200 0.000250; test geometry_300 0.000356, gradient_302 0.00137;
    holdout2 checkerboard_403 0.000365, random_rgb_401 0.000990.  Tried
    `VISION_SCHEDULE=program` to reduce the 8-block slab: replay.slab 68.1 GB,
    total 118.8 GB needed vs 101.4 GB free — still OOM (the block7
    full-attention program needs the slab).  Need stage split / chunked block7
    or a larger device before real-CKKS full-attention block 7.
16. Completed 7-block (0..6) real-CKKS evaluation on all 8 test/holdout/val
    images: validation 0.000250; test random_rgb_301 0.00132, geometry_300
    0.000356, gradient_302 0.00137, color_blocks_303 0.000976; holdout2
    geometry_400 0.000208, random_rgb_401 0.000990, checkerboard_403 0.000365.
    Extended the 8-block fake (full-attention block 7) to 3 images:
    color_blocks_200 1.72e-4, geometry_400 2.03e-4, gradient_302 2.68e-4 vs
    vision_ref (380–386 s each).  Still fake, not CKKS; block7 real-CKKS
    remains memory-blocked.
17. Round-12 negative result: 8-block memory is not tunable with the current
    knobs — `--pt-rows 4 --stc-cache 2` still gives replay.slab 67,977 MB
    (total 113.2 GB, OOM), and `program` schedule gives 68,103 MB.  The
    71 GB slab belongs to the block7 full-attention program; stage split,
    head/key chunking or PF_ATTN_PACK/BSGS replan are required.  For blocks
    17/18, relaxing the norm fit target all the way to 1e-2 still fails on
    block18's [1.9e-7, 0.153] range, so outlier-aware range handling (not
    target tuning) is required.
18. Tried packed attention (`PF_ATTN_PACK=3`) for 8-block capture: it fails at
    block7 with `KeyError: no rotation key for 32000`; the packed path needs
    rotation steps outside `vision_rot_steps`.  Packing therefore needs an
    extended rotation key scope/plan; not evaluated further.
19. **Fixed the 8-block OOM with `no_batch=True` and ran full-attention block 7
    in real CKKS**: compiling block programs without refresh batching drops
    `replay.slab` from 71.3 GB to 21.2 GB (total 66.4 GB).  8 blocks (0..7)
    now run in 48.4 s with 1465 single bootstrap steps (0 batches), 48
    registers, 33 PCMM linears, 4908 PT keys (1256 distinct), 153 rotation
    keys; rel L2 vs vision_ref: val color_blocks_200 0.000344, test
    geometry_300 0.000399, gradient_302 0.00134, holdout2 checkerboard_403
    0.000357.  Self-contained in `QwenVisionPlannedPrefill.prepare` (no
    server Perseus patch needed).  Blocks 8..31, merger, decoder, LM head and
    full-vocab first token remain.
20. Deep-block norm probe: block17 norm fits at deg 60/39 (target 1e-3, err
    ~9e-4) but its SiLU gmax is 87; block18 SiLU gmax is only 7.78 while its
    RMSNorm range [1.9e-7, 0.153] fails even at degree 95 for targets 1e-3 and
    1e-2.  This is an RMSNorm dynamic-range problem, not target tuning or
    SiLU; per-token/per-channel range reduction is needed.
21. Checked `perseus.impl.blocked.norm_blocked`: it only adds a global
    `cfg.epsilon * c^2` to V before the inverse-sqrt polynomial; there is no
    per-token/per-channel range-reduction hook.  Raising the global epsilon
    enough to narrow block18's [1.9e-7, 0.153] range would need eps comparable
    to ms_max/100, corrupting normal tokens.  So blocks 17..31 need a
    model-level range-reduction/norm change, not config tuning; 8-block real
    CKKS remains the farthest result.

## 3 · Stage table (trusted state)

| Stage | Trusted state | Evidence | Next command |
|---|---|---|---|
| Handoff preserved | local private handoff; old server unavailable | `work/route_a/handoff_20261218/` | — |
| Environment | rebuilt; Perseus pinned; `_pc` built | `route_a/check.py --perseus` pass; unit tests | `PERSEUS_DIR=... bash experiments/adaptive_column_fhe/run_tests.sh` |
| `route_a` GPU projections | **verified** `FULL=1` 6/6 | `baseline_full.log`; CKKS ≤ 4.9e-12 | `FULL=1 bash route_a/run.sh` |
| Real block-0 activations | **verified** 24 + 4 images, official HF 4.51.3 | `capture_block0_v1/`, `capture_holdout2_v1/` | `vision_capture.py` (ref venv) |
| Block-0 FFN CKKS (B/C/D/Dsafe) | **verified**; client→evaluator→client; F/Y metrics | `results/summary.json`, `ffn` section | `bash experiments/adaptive_column_fhe/run_ffn.sh` |
| Image → patch → norm1 → QKV | **verified** plaintext mirror; CKKS runs in `block0_*` | `block0_partial.py`; `results/summary.json` | `bash experiments/adaptive_column_fhe/run_block0_partial.sh` |
| Image → patch → window → norm1 → QKV → RoPE | **verified** real CKKS on validation/test/holdout2 (encrypted Q',K',V); stops before attention | `block0_rope.py`; `results/summary.json` `block0_rope` | `bash experiments/adaptive_column_fhe/run_block0_rope.sh` |
| Image → … → RoPE → QKᵀ window scores | **verified** real CKKS on validation/test; full 64×64 per-window scores, 16 head packs at level 42; stops before softmax | `block0_qk.py`; `results/summary.json` `block0_qk`; `softmax_probe.txt` | `bash experiments/adaptive_column_fhe/run_block0_qk.sh` |
| Pure-column zero-rotation | **verified** real CKKS | `pure_column.py`; `pure_column.json` | `bash experiments/adaptive_column_fhe/run_pure_column.sh` |
| Full block 0 (attention+FFN+residual), blocked/PCMM path | **real CKKS/GPU planned run verified**: 9 images 0.34–0.76% vs HF block_out; 160 bootstraps; single-process, block0 only | `vision_block0_gpu_results.json`, `vision_block0_plan.json`, `vision_block0_configs.json` | extend to blocks 1..31 / merger / decoder |
| Vision blocks 0..6 | **real CKKS/GPU planned run verified**: val/test/holdout2 0.00025/0.00036/0.00099 vs vision_ref; 1229 bootstraps; 38 s; 49.2 GB | `vision_multi_block_gpu_results.json` | block7 memory + blocks 8..31 |
| Vision blocks 0..7 (full attention) | **REAL CKKS/GPU**: no_batch compile; 1465 boots; 4 images 0.000344–0.00134 vs vision_ref; 48 s; 66.4 GB | `vision_multi_block_gpu_results.json` | blocks 8..31 / merger / decoder |
| Column-packed full block 0 in real CKKS | **not implemented** (column chain stops at QKᵀ scores) | `HANDOFF` §4 | planned/bootstrap softmax+AV |
| 32-block vision tower / merger | not reached (plaintext reference exists) | `route_a/qwen25vl/vision_ref.py`; all `visual.*` cached | see §4 |
| Decoder prefill / LM head / full-vocab first token | **not reached** | — | see §4 |

## 4 · Farthest chain and the first blocker

- Longest continuous **image-driven** ciphertext chain: **image →
  official processor → encrypted pixel_values → patch projection → server-side
  window permutation → norm1 → QKV → 2-D RoPE → QKᵀ/√80 window scores**,
  ending at 16 encrypted head-score packs (partial block 0).  Not a complete
  block 0.
- Longest continuous **model-block** ciphertext chain: **encrypted X →
  norm2 → Gate → Up → SiLU → Down → residual → encrypted Y** (complete block-0
  FFN replay), with real official weights and real captured visual activations.
- On the alternate Perseus blocked/PCMM path, **full block 0** (attention +
  FFN + residual) now runs in **real CKKS/GPU** (planned run, 160 executed
  bootstrap steps), matching HF `block_out` to 0.34–0.76% rel L2 on 9 images
  (single-process planned run; block 0 only).  The CPU fake twin gave the same
  accuracy range before planning.
- **32-block blocker:** deep-block outliers (block 17 SiLU gmax 87–92; block 18
  RMS range ~2e5) exceed the single per-block Chebyshev range; need
  per-token/per-channel scaling or clipping/split range.  Also the 8-block
  planner/runtime `v_22` degree mismatch above.
- **Column-packed chain blocker:** window softmax (64-token windows), then AV,
  output projection and first residual; window permutation, 2-D RoPE and QKᵀ
  are done.  For the **same block 0**, the alternate blocked/PCMM path now has
  a real CKKS/GPU planned result (160 bootstraps, 0.34–0.76% vs HF), so the
  research comparison can proceed on that path while the column chain remains
  a QKᵀ-only demonstration.
- **Softmax/level blockers (measured):**
  1. *Level*: QKᵀ scores leave at **level 42** (d32 norm1 plan: window 4 →
     norm1 32 → QKV 36 → Q/K/V 38 → QK 40 → masked scores 42), only 2 levels
     before `level_limit=44`.  The eager Perseus `FheOps` has **no bootstrap
     routes** (`fhe.rs` lines 9, 408-442): reactive refresh raises
     `NotImplementedError`; only prohibited `debug_refresh` or a planned
     `Program.run` replay can refresh.
  2. *Score range*: per-head shifted scores span [-19.52, 0.25]; row-shifted
     scores [-18.20, 0]; row max [-1.44, 11.70]; D=Σexp(s−rowmax) ∈ [1, 62.6].
     A per-head shift makes some row denominators near 0, so a 64-way row-max
     reduction is needed.
  3. *Polynomial cost*: exp needs degree ≥16 (~7.4e-6 probability error) or
     ≥20 (~2.2e-8); 1/D on [1,64] still has 13% error at Chebyshev degree 20;
     combined exp20/inv12 gives 28% attention-output error.  Newton reciprocal
     from a constant guess needs ~10 iterations (~40 levels) at this D range.
  4. AV is another ct×ct pass, then output projection + residual; no level
     budget remains without bootstrap.
  5. Easy shifts were tested (`results/softmax_shift_probe.txt`): self-score
     shift gives D up to 4.9e7, row mean up to 1.6e5, so both are rejected;
     exact row max + exp24/inv16 still leaves 12.2% attention-output error.
     A row-max reduction plus Newton or planned-bootstrap reciprocal is needed.
  6. The alternate blocked/PCMM path now has a **real CKKS/GPU planned block-0
     result**: 160 bootstraps executed; hidden matches HF `block_out` at
     0.34–0.37% (seven images) and 0.75% (two gradient images); single-process
     planned run, block 0 only.  Before planning, the CPU fake twin matched at
     the same 0.33–0.76% range.  Next: configs/plans for blocks 1..31, merger,
     decoder.
- **Next command (minimal):** add a planned/prefill bootstrap path (or wire
  `route_a/qwen25vl/vision.py`'s blocked/PCMM attention, now structurally
  working in fake mode but uncalibrated) plus a row-max/exp/reciprocal circuit;
  test softmax+AV against
  `route_a/qwen25vl/vision_ref._attn` before attempting `block_out`.  Do not
  claim full block 0 until `attn_proj_out` and `block_out` match the captured
  taps.

## 5 · Accuracy, timing, memory (details in README)

- Native BF16 vs exact FP64: F/Y relative L2 ≈ 2.4e-3 / 2.5e-3.
- Test_v1 (seen): B F/Y 2.875e-3 / 2.227e-3 (pass); C 2.123e-3 / 1.645e-3
  (pass); D 6.542e-3 / 5.068e-3 with one image 1.233 % (fails exploratory 1 %
  gate); Dsafe 2.183e-3 / 1.691e-3 (pass, but defined after seeing test).
- Fresh holdout2: B 5.97e-2 / 4.71e-2 (fails), C 7.76e-2 / 6.12e-2 (fails),
  D 9.94e-3 / 7.84e-3 with one image 2.07 % (fails), **Dsafe 2.845e-3 /
  2.244e-3, max per-image 0.606 % (passes the exploratory 1 % Y gate)**.
  The stricter validation-frozen F diagnostics are slightly exceeded on
  unseen splits (Dsafe holdout2 F rel 2.85e-3 and max 0.105 vs frozen
  2e-3 / 0.10; native BF16 holdout2 F is 2.43e-3 / max 0.115, so Dsafe is at
  the native-BF16 accuracy scale).  Range coverage dominates degree: B/C fail
  when 3 packages exceed the planning radius by ≤ 19 %; D fails when 24
  packages exceed it by up to 2.11×.
- FFN per image: 39–57 s compute under the fixed T=27 schedule, **29–32 s
  under T=1**; 4-image isolated wall 183–229 s at T=27 and 137–141 s at T=1.
  C repeats on geometry_300: compute 45.12 / 44.59 / 44.13 s (median 44.59),
  wall 58.39 / 58.38 / 57.84 s (median 58.38), e2e 53.58 / 53.62 / 53.14 s;
  Y identical 9.519e-4 each.  T sweep (D, geometry_300): T=1 29.9 s compute,
  43.0 s wall, 5189 rotations; T=9 32.0 s, 44.8 s, 1589 rotations; T=27
  45.5 s; all same F/Y.  b=16 T=27: 70.5 s compute, 84.1 s wall, 42.67 GB
  peak, 1073 rotations; slower due to 160-term batches.  Keygen 4.3–6.4 s,
  session setup 4.7–5.0 s.  Peak GPU memory 25.76 GB (of 101.98 GB);
  arena 25.17 GB; bundle 2.02 GB; RSS ≈ 1 GB/process.
- Pure column: 4 ct×pt, 0 rotations, max error 4.69e-13; hybrid same data:
  128 ct×pt + 22 rotations, max error 1.50e-9.
- CKKS noise vs exact plaintext mirror: ~1e-7 relative; real outputs are finite
  and match mirror metrics.
- Partial image→QKV (isolated, 4 test images): QKV vs exact 3.70e-7 (max
  2.07e-5), vs native 2.881e-3 (native vs exact 2.882e-3, i.e. the BF16 floor);
  local diagnostic on validation: patch vs exact 1.4e-11, norm1 3.85e-7,
  QKV 3.17e-7; 82.6 s wall for 4 test images, 28.0 s for the single-image
  diagnostic; levels patch 0 → norm1 30 → QKV 34; 51210 ct×pt + 810
  rotations per image; peak GPU 25.76 GB.
- Window+RoPE chain (isolated, 4 test images): Q/K/V vs exact 3.69e-7 / 3.71e-7
  / 3.03e-7; vs native BF16 Q 2.854e-3, K 2.781e-3, V 4.383e-3 (native Q/K vs
  exact 2.814e-3); window permutation vs native patch 2.665e-3; norm1 vs native
  3.935e-3; QKV vs native 2.881e-3.  111.3 s wall, 20.7–22.2 s/image; 74438
  ct×pt, 1184 rotations, 66 ct×ct per image; levels window 4 → norm1 34 → QKV
  38 → out 40; 26 rotation keys + relin (27 keys), bundle 2.37 GB, keygen
  5.29 s, setup 5.56 s, arena 25.96 GB, peak GPU 26.55 GB.  Holdout2: 107.7 s,
  Q/K/V vs exact 4.6e-7/4.8e-7/3.5e-7, vs native 2.813e-3/2.766e-3/4.364e-3.
  Window+RoPE time is 0.23 s for 4 images; QKV dominates.
- QKᵀ chain (d32 norm1; isolated, 4 test images): scores vs exact 1.25e-5
  (max abs 1.75e-3 on max target 10.1) and vs native 3.00e-3; 154.6 s wall,
  21.8–24.0 s/image; per image 17424 rotations (16240 QKᵀ), 2086 ct×ct
  (2032 QKᵀ), 76470 ct×pt; QKᵀ 2.1 s; levels window 4 → norm1 32 → QKV 36 →
  Q/K/V 38 → scores 42; 148 rotation keys + relin (149 keys), bundle 12.95 GB,
  keygen 27.2 s, setup 26.6 s, arena 50.1 GB, peak GPU 50.73 GB; output 16
  score ciphertexts 83.9 MB, decrypt 0.28 s.  Local diagnostic on validation
  agrees (scores vs exact 1.161e-5, vs native 2.585e-3; wall 82.6 s).
  Holdout2: scores vs exact 2.02e-5 (max abs 1.60e-3), vs native 2.998e-3;
  158.5 s wall, 22.0–23.5 s/image.
- Multi-block real CKKS (`results/vision_multi_block_gpu_results.json`):
  2 blocks on 5 images 0.00019–0.00072; 4 blocks val 0.000247; 7 blocks
  (0..6) val 0.000250 / test 0.000356 / holdout2 0.000990; 363/739/1229
  bootstraps; run 11.2/22.3/38.0 s; memory 46.9/47.7/49.2 GB.  8-block plan
  compiles but OOMs at setup (118.7 GB vs 101.4 GB free).
- Blocks 0..7 fake (`results/vision_l8_fake_results.json`): per-layer config fit
  (norm max err 6–9e-6; SiLU gmax 4.19–9.13; softmax T=64 except block7 T=256),
  fake 8-block forward with real weights 386.3 s, hidden vs vision_ref
  max_abs 0.00708 / rel 1.72e-4; plan 1991 bootstraps, exits level 28 deg
  [1,2,2,2,2,2,2,2]; planned GPU compile fails at block_1
  `plan_deg_error v_22 expected deg 2 actual 1`.
- Blocked/PCMM **real CKKS/GPU full block 0** (`results/vision_block0_gpu_results.json`,
  plan `results/vision_block0_plan.json`): 9 images, rel L2 vs HF block_out:
  color_blocks_200 0.00357; test geometry_300 0.00344, random_rgb_301 0.00341,
  gradient_302 0.00756, color_blocks_303 0.00367; holdout2 geometry_400
  0.00340, random_rgb_401 0.00344, gradient_402 0.00751, checkerboard_403
  0.00339.  vs vision_ref 0.00023–0.00166.  160 single bootstrap steps
  executed; compile 11 s, session 18 s (keygen 12), run 5.4–5.5 s/image;
  153 rotation keys, total 46.13 GB, 230 placements.  Config fit: norm
  8.0e-6/7.4e-6, SiLU max err 3.9e-7, softmax clip [-17.39,16.49] d1/d2=4/4
  gs10; PCMM calib emb 1.72 / qkv 2.27 / out 4.40 / gate_up 5.27 / down 15.92.
  Single-process planned run; block 0 only.  Fake-twin results are in
  `vision_block0_fake_results.json` (0.33–0.76%).
- Softmax probe (`results/softmax_probe.txt`): per-head shifted score range
  [-19.52,0.25], row-shifted [-18.20,0], row max [-1.44,11.70], D_row
  [1.0,62.59]; exp deg16/20 probability error 7.4e-6/2.2e-8; 1/D on [1,64]
  degree 20 rel error 0.131; combined exp20/inv12 attention output rel L2
  0.283.  Shift probe (`results/softmax_shift_probe.txt`): self-score shift
  gives D up to 4.9e7, row-mean up to 1.6e5 (rejected); even exact row max +
  exp24/inv16 leaves 12.2% attention-output error.  Full attention is not a
  small polynomial extension.

## 6 · Checkpoints, recovery, recomputation boundary

- Private run dirs contain `results.json`, `summary.json`, the evaluation
  bundle (`work/eval.pckb`) and the client secret (`client_secret.bin`).  The
  evaluator never receives the secret or plaintext X.
- **No mid-circuit ciphertext checkpoint is claimed.**  A full FFN image takes
  ~30–57 s, so the recovery boundary is the client-encrypted input: re-run the
  same command with the saved client key/bundle (or fresh keys) and the same
  public plan.  The plan, weights metadata, capture hashes and code commit are
  frozen and sufficient to reproduce; only ciphertext state is not serialized.
  Do not describe a rerun as resumed computation.
- Key/bundle reuse was actually tested: `recovery_C_src` (fresh keys, wall
  58.84 s) vs `recovery_C_reuse` (fresh processes, saved client secret +
  `work/eval.pckb`, wall 54.63 s, keygen skipped).  Decrypted Y differs by
  max_abs 3.87e-10, rel_l2 8.48e-11 (CKKS randomness only); F max_abs 3.87e-10.
  The reused secret and bundle are byte-identical to the saved ones; no
  plaintext activation was re-injected.
- No reactive bootstrap: final Y levels 40 (B) / 42 (C/D) < `level_limit=44`.
- If the client secret is lost, regenerate keys/bundle (keygen ~4–6 s) and
  recompute from scratch; results are deterministic up to CKKS randomness
  (measured differences are ~1e-12 / below approximation error).
- Disk: regenerable evaluation bundles from earlier runs were cleaned; data
  disk was 47 GB free after cleanup.  A rope keygen bundle is ~2.4 GB and a
  QKᵀ keygen bundle is ~12.95 GB, so the QKᵀ runs were cleaned after their
  results were extracted; the attention stage must keep doing this.  Weights
  cache ~1.4 GB; no ciphertext/plaintext dump was written outside private run
  dirs.

## 7 · Environment variables and commands

```bash
export PERSEUS_DIR=/path/to/perseus            # pinned fdf59984, .venv built
export CAPTURE=/path/to/capture_block0_v1      # private (outside Git)
export CAPTURE_H2=/path/to/capture_holdout2_v1
export WEIGHTS=/path/to/weights                # meta/ + tensors/ + manifest.json
export PLAN=$PWD/experiments/adaptive_column_fhe/results/plan_v3_public.json
export PLAN0=$PWD/experiments/adaptive_column_fhe/results/plan_block0_partial.json
export OUT=/path/to/fresh/run_dir
export SOURCE=hf                               # or modelscope; pinned HF revision for fetch
export CUDA_VISIBLE_DEVICES=0
```

- Single-command FFN: `bash experiments/adaptive_column_fhe/run_ffn.sh`
  (`MODE=isolated`, `VARIANT=C`, `B=8`, `T=27`).
- Partial image chain: `bash experiments/adaptive_column_fhe/run_block0_partial.sh`.
- Window+RoPE chain: `bash experiments/adaptive_column_fhe/run_block0_rope.sh`.
- QKᵀ score chain: `bash experiments/adaptive_column_fhe/run_block0_qk.sh`
  (must use `results/plan_block0_partial_d32.json`).
- Vision block0 config fit: `python experiments/adaptive_column_fhe/scripts/fit_vision_block0.py --capture ... --weights ... --out ...`.
- Fake-twin full block0: `run_vision.py --fake --layers 1 --checkpoint "$WEIGHTS" --configs ... --patch-rows ...` (see `results/alternate_blocked_path.txt`).
- Planned real-CKKS block0: `make_plan.sh` on the fake graph, then
  `run_vision.py --plan bootstrap_placements/qwen_vision_probe --layers 1 ...`;
  exact commands, runtime flags and plan details are in
  `results/vision_block0_plan_notes.txt`.
- Pure column: `bash experiments/adaptive_column_fhe/run_pure_column.sh`.
- Tests: `bash experiments/adaptive_column_fhe/run_tests.sh` (28 tests).
- Weight fetch: `python experiments/adaptive_column_fhe/scripts/fetch_tensors.py --out "$WEIGHTS" --preset visual`.
- Plan build: `plan.py` → `scripts/make_plan_v3.py` → `scripts/make_block0_plan.py`
  (all now take explicit `--capture/--weights/--out` arguments).
- Public results: `experiments/adaptive_column_fhe/results/summary.json`; full
  private logs/JSONs were kept outside Git.

## 8 · Unfinished / next steps in priority order

1. Get full-attention block 7 (and 8 blocks) under the GPU memory budget:
   8-block plan compiles but needs 118.7 GB vs 101.4 GB free (replay.slab
   71.3 GB); options are reducing plaintext/register slab, splitting stage 7
   or using two GPUs.  Then blocks 8..31 need outlier-aware config fit
   (blocks 17/18), merger + image-row handoff, decoder and LM head.  The
   column-packed chain still needs planned/bootstrap softmax+AV.  Real-CKKS
   planned GPU now reaches blocks 0..6 (1229 bootstraps, 0.025–0.099% vs
   vision_ref).
2. Full 32-block vision tower + merger (plaintext reference and all visual
   weights ready); needs block-0 attention and per-block calibration.  The
   blocked/PCMM scaffold now runs fake structure capture for 1/8 blocks but
   still needs vision configs, PCMM calibration and plan compile.
3. Decoder prefill: 64 layers × (5120 hidden, 40Q/8KV, head 128, SwiGLU 27648),
   mRoPE [16,24,24], image-row handoff; the full 66.9 GB checkpoint does not
   fit the 50 GB data disk (needs striped/streamed weights and a new disk/stream
   budget).  LM head is 152064×5120 (3.38 GB shard 14) and would need row-tiled
   ciphertext output; no full-vocab first token is claimed.
4. Mid-circuit checkpoint/resume and 3-repeat warm timing for a formally
   isolated full FFN (only raw single runs + one local/one isolated pair are
   reported so far; schedule-sweep results are in the README).
5. Security review: confirm the upstream `n32` Classic128 claim independently
   and separate the client/GPU trust domains before any deployment; the current
   two-process harness is functional isolation only.

## 9 · Notes on the previous session's uncommitted work

The branch keeps the previous session's `native.py`, `streaming.py`,
`calibrate.py`, `bench_streaming.py` and `qwen25vl/` as public code; they were
not needed for the block-0 FFN results but were reviewed for secrets and are
part of the route-A toolchain.  `native.py` requires the full 66.9 GB model to
run; it was not executed here.  `route_a/qwen25vl/vision_ref.py` is a verified
plaintext vision reference (35 CPU tests pass locally).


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


## Round 22: deep RMSNorm solved at fit level with Perseus rational norm

- Full Lingshu-32B weights now on CPU node (63 GiB); 32-block capture done on CPU
  (24 synthetic images, 491 s); compact stats 83 MB.
- 16-block configs fitted on GPU (`vision_l16_configs.json`, blocks 0..15 incl.
  full-attention 7/15; norm errors 6.3e-6..9.8e-6, SiLU ≤5e-7).
- Rational Remez + Goldschmidt probe: default gs12/nr3 fails blocks 18–20
  (rel p50 .11–.21, max .45), but **gs18/nr8 fits blocks 18..31 to ~1e-16**
  on actual tokens.  So the deep norm blocker is a wiring/plan problem, not a
  missing algorithm.
- Next: wire rational norm into blocked RMSNorm; fit blocks 0..31; block17 SiLU
  gmax 87; capture/plan 16→32; merge/decoder/full-vocab.
- Plaintext Lingshu-32B first-token reference on synthetic color-block image:
  token 785 = `The` (CPU HF, forward 98.2 s).  Target for FHE comparison.
- Complete real-CKKS E2E still only ViT-GPT2 (first token 64 = `a`, 16-token
  caption PASS); Lingshu FHE remains at vision 0..7.


## Round 24: rational norm runtime branch verified

- `blocked.norm_blocked` now supports `method=remez` + `Ncoeffs/Dcoeffs` (rational
  3/1 seed + Goldschmidt + Newton), using `W = V/dr` for RMSNorm. Patch:
  `results/blocked_rmsnorm_rational.patch`; test: `scripts/test_blocked_rational.py`.
- Numpy-fake result: rel_l2 1.80e-16 vs exact (Cheb convention). This clears the
  runtime side of the deep-norm blocker; next: fit blocks 16..31 configs (softmax
  rows), transfer visual weights/configs to GPU, 16→32-block plan/GPU, merger/decoder.


## Round 25: 16-block fake twin, PCMM calib, plan started

- Direct fetch on GPU of visual.* (1.3 GB) succeeded in ~3.5 min; 16-block fake capture
  real weights/configs: 775.7 s, 512 rotation keys, hidden vs vision_ref rel 0.00202
  (0.202%; worse than 8-block 1.72e-4 — investigate), pcmm_calib_l16.json recorded.
- make_plan.sh started for qwen_vision_l16_kv1 (KV_ENTRY_LEVEL=28, KV_ENTRY_DEG=1);
  block0 needs a default-KV plan replacement.  No 16-block real-CKKS run yet.


## Round 26: full 32-block config fitted

- Blocks 16..31 rational norm/SiLU/softmax fitted from compact dark-block stats
  (82 MB transferred); combined with blocks 0..15 -> ision_l32_configs.json
  (65 norms/32 softmax/33 softgelu), parse-validated.  block17/31 SiLU caveats;
  wide deep softmax clips; no 32-block capture/plan/CKKS yet.


## Round 27: 16-block real-CKKS vision done

- Mixed plan (old block0 + KV-fixed 1..15), 16 programs compiled, 70.9 GB, run 95.0 s;
  hidden vs vision_ref max 0.126 / rel 0.00212, matching fake 0.00202.  Single-process,
  blocks 0..15 only.  Farthest continuous real-CKKS Lingshu chain is now 16/32 vision.


## Round 28: 32-block fake capture; accuracy blocker

- 32-block fake: 1635.1 s, hidden rel L2 0.0434 (ref max 2.54e4), far worse than
  16-block (0.00202); pcmm_calib_l32 recorded.  No 32-block plan/CKKS; localize deep
  error (block17/31 SiLU, deep softmax, rational norm gamma/out_scale) before decoder.


## Round 29: deep SiLU fit sensitivity

- safety=1.0,d1=95,d2=43 improves block17 SiLU from 1.73e-3 to 6.12e-6 and block31
  from 5.23e-5 to 1.23e-6; v2 config fitted, 32-block fake rerun started.


## Round 29 (cont.): 32-block fake v2 2.37%

- SiLU improvement halves 32-block fake error 4.34% -> 2.37% (max 601; 1754.8 s);
  still too large; localize deep softmax/full-attention/rational-norm next.


## Round 30: deep softmax accurate; 24-block bracket run

- Softmax approx on actual rows: all blocks <=7.22e-6 max abs; deep softmax not the
  2.37% cause.  24-block prefix fake (v2 config) started to bracket block23 vs 24..31.


## Round 30 (cont.): 24-block bracket 1.96%

- 24-block prefix (v2): rel 1.96% vs 0.202% at 16; blocks16..23 dominate; 32 blocks
  adds only to 2.37%.  Deep softmax accurate; 23-block prefix (no block23) running.


## Round 31: rational norm exact on real block18

- Real block18 norms: rational blocked RMSNorm rel 1.66e-16 / 1.53e-16 -> norm
  runtime cleared.  23-block prefix running to isolate block23 full-attention; 24-block
  error 1.96%, 32-block 2.37%.


## Round 32: block23 not cause; error in blocks16..22

- 23-block (no block23) = 24-block = rel 1.96%/max 231; block23 full-attention adds
  nothing. 18-block prefix running to split block16/17 vs 18..22.


## Round 33: error localized to block16/17

- 18-block prefix = 1.97% (same as 23/24); 16-block 0.202%; blocks18..31 negligible.
  17-block prefix running to split block16 vs block17; block17 wide-gmax SiLU prime
  suspect (fit 6.1e-6 max, cannot improve with degree).


## Round 34: norm exact on block16/17/18; 17-block prefix

- Real block16/17/18 norms: rational blocked RMSNorm rel 1.5-1.7e-16 -> cleared.
  17-block prefix (0..16) running to split block16 vs block17.


## Round 34 (cont.): block17 is the jump

- 17-block 0.397% (ref max 758) -> 18-block 1.97% (ref max 11700): block17 causes
  the jump.  Norm/softmax/SiLU fit all cleared; next instrument block17 input bands
  and test wider SiLU/norm variants on an 18-block prefix.


## Round 35: block17 diagnostics

- Block17 is the jump (0.397% -> 1.97%); HF ranges: gate max 86.5, norm1 ms max 485,
  scores -17.7..32.5 within clip.  Testing 18-block with block17 SiLU safety=1.5
  (xmax=129.75) to check out-of-band extrapolation.


## Round 36: block17 safety=1.5 -> 1.73%

- safety=1.5 (xmax=129.75, fit 3.70e-4) reduces 18-block error 1.97% -> 1.73%;
  safety=1.2 (xmax=103.8, fit 2.44e-5) running to check gate range coverage.


## Round 36: block17 safety=1.2 1.75%

- safety=1.2 (fit 2.44e-5) 18-block 1.75%, safety=1.5 1.73%, v2 out-of-range 1.97%.
  Remaining ~1.74% not SiLU fit; likely amplification of 17-block 0.4% error or
  attention/norm-band; next compare reference block17(fake16) vs fake18.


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
