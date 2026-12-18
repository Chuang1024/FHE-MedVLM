# HANDOFF · Route A / adaptive column-packed CKKS (Lingshu-32B)

Updated: 2026-12-18 (Asia/Shanghai), second milestone.  Branch: `route-a/pro6000`.
**Latest verified code commit: `bef77c48e718a893403ee2294cd7df3863638c83`**
(pushed to `origin/route-a/pro6000`; `git ls-remote` matched it at handoff).
The current remote HEAD adds only documentation commits on top of that code
SHA (this HANDOFF and the `route_a/README.md` pointer); `git log -3` shows
them.  The repository is `https://github.com/Chuang1024/FHE-MedVLM`.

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
   exact ~4e-7, vs native BF16 0.24–0.44 %.  The chain now stops before
   QKᵀ/softmax/AV/projection/residual.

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
| Pure-column zero-rotation | **verified** real CKKS | `pure_column.py`; `pure_column.json` | `bash experiments/adaptive_column_fhe/run_pure_column.sh` |
| Full vision block 0 (attention) | **not implemented** | `HANDOFF` §4 | see §4 |
| 32-block vision tower / merger | not reached (plaintext reference exists) | `route_a/qwen25vl/vision_ref.py`; all `visual.*` cached | see §4 |
| Decoder prefill / LM head / full-vocab first token | **not reached** | — | see §4 |

## 4 · Farthest chain and the first blocker

- Longest continuous **image-driven** ciphertext chain: **image →
  official processor → encrypted pixel_values → patch projection → server-side
  window permutation → norm1 → QKV → 2-D RoPE**, ending at encrypted Q', K', V
  (partial block 0).  Not a complete block 0.
- Longest continuous **model-block** ciphertext chain: **encrypted X →
  norm2 → Gate → Up → SiLU → Down → residual → encrypted Y** (complete block-0
  FFN replay), with real official weights and real captured visual activations.
- **First unimplemented operator:** window QKᵀ/√80 (64-token windows; full
  attention on blocks 7/15/23/31), followed by window softmax, AV, output
  projection and first residual.  The window permutation and 2-D RoPE are done
  and verified (steps 6/8 in §2 and the README).
- **Attention blockers established in this round:**
  1. *Level budget / bootstrap*: Q'/K' leave the chain at level 40 (V at 38);
     a QKᵀ product is at level 42, leaving 2 levels before `level_limit=44`
     while a softmax exp/reciprocal circuit needs ~10–20.  Probed shallower
     norm1 plans (degree 32/28/24 + one Newton): all end at norm1 32, QKV 36,
     Q'/K' 38, saving only 2 levels; Q/K/V vs exact 6.1e-6 / 3.0e-5 / 1.4e-4,
     vs native ~2.4e-3.  Window permutation itself costs 4 levels.  The eager
     Perseus `FheOps` has **no bootstrap routes** (`fhe.rs` lines 9, 408-442):
     reactive refresh raises NotImplementedError; only prohibited
     `debug_refresh` or a planned `Program.run` replay can refresh.  Real
     attention thus needs a planned/bootstrap-capable path or another layout.
  2. *Negative row shifts*: window offsets r=1..63 need either 63 extra rotation
     keys (S−r) or a reversal/second-pass gadget; the 26-key bundle has 16,
     32 and ±40/88 column shifts.
  3. *Nonlinear softmax*: exp and 1/denominator need calibration on the actual
     score range and a row-validity mask; AV can be built from diagonal terms
     `E_r ⊙ V` with shifts, but the level/accuracy budget must be tested.
- **Next command (minimal):** add `block0_attention.py` that computes QKᵀ
  diagonal scores on `NumpyOps` first and checks them against
  `route_a/qwen25vl/vision_ref._attn`; then run CKKS with a shallower norm1 plan
  or measured bootstrap.  Do not claim full block 0 until `attn_proj_out` and
  `block_out` match the captured taps.  The previous session's
  `route_a/qwen25vl/vision.py` scaffold targets Perseus' blocked/PCMM attention
  and was **not** validated on GPU; it is a fallback, not an executed result.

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
- Disk: regenerable 2 GB evaluation bundles from earlier runs were cleaned;
  data disk was 47 GB free after cleanup and ~2.4 GB is used per rope keygen
  bundle, so the attention stage must keep cleaning bundles.  Weights cache
  ~1.4 GB; no ciphertext/plaintext dump was written outside private run dirs.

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
- Pure column: `bash experiments/adaptive_column_fhe/run_pure_column.sh`.
- Tests: `bash experiments/adaptive_column_fhe/run_tests.sh` (26 tests).
- Weight fetch: `python experiments/adaptive_column_fhe/scripts/fetch_tensors.py --out "$WEIGHTS" --preset visual`.
- Plan build: `plan.py` → `scripts/make_plan_v3.py` → `scripts/make_block0_plan.py`
  (all now take explicit `--capture/--weights/--out` arguments).
- Public results: `experiments/adaptive_column_fhe/results/summary.json`; full
  private logs/JSONs were kept outside Git.

## 8 · Unfinished / next steps in priority order

1. QKᵀ/window softmax/AV/proj + first residual on top of the verified
   Q'/K'/V chain; compare against captured `attn_proj_out`/`block_out` per head
   and per window.  Resolve the level budget (shallower norm1 or real
   bootstrap) and negative row-shift keys first.
2. Full 32-block vision tower + merger (plaintext reference and all visual
   weights ready); needs block-0 attention and per-block calibration.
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
