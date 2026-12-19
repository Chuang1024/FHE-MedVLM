# HANDOFF — MedVeil-I2T (Perseus ViT-GPT2)

Updated: 2026-12-19 15:00 (Asia/Shanghai). All server-specific paths are written as `$WORK`
(private work root outside the repo); the real server path and SSH credentials are only in
the private server-side config, never in this repo.

## Status: COMPLETE — real-CKKS 16-step end-to-end verified

The experiment achieved the full target: encrypted image → 12-layer ViT → 197 encrypted
visual tokens → 12 cross-attention K/V caches → 12-layer GPT-2 (self + cross + MLP) → final LN
→ all 50257 encrypted logits → encrypted CutMax + encrypted embedding feedback → 16
autoregressive encrypted steps → client decrypts tokens/text. The evaluator is a separate
process with no secret and no image; no mid-run decryption; no server-side EOS stop.

Evidence and full numbers: `REPORT.md` (Chinese, 20 required answers + tables), `RESULTS.md`,
`results/serving_e2e.{json,md}`, `results/ablations.{json,md}`, `results/encoder_results.*`,
`results/approx_reference.*`, `results/native_ref_summary.*`, `docs/CALIBRATION.md`,
`docs/SERVING.md`, `docs/ENVIRONMENT.md`.

## Verified results (real CKKS, two processes, single RTX PRO 6000 96 GB)

| run | tokens / text | checks |
|---|---|---|
| test dog 52891, 16 tokens (`e2e_16tok_060711`) | 16/16 == FP64; “a dog is playing with a frisbee on the beach ”; EOS 13, steps 14–15 continue; wall 449 s | client 11/11; evaluator 8/8 |
| test dog repeat (`e2e_16tok_dog_repeat_063253`) | identical 16 tokens/text; independent encryption; wall 438 s | all pass |
| test cat 51008, 16 tokens (`e2e_16tok_cat_061636`) | 16/16 == FP64; “a cat is sitting on a laptop computer ”; EOS 9, steps 10–15 continue; wall 439 s | all pass |
| zero-vision test dog, 16 tokens (`e2e_16tok_zerovision_062509`) | 16/16 == zero-rows FP64; “a small white bird is flying through the air ”; wall 440 s | all pass |
| airplane 5477, 1 token (`e2e_1tok_055848`) | token 64 == FP64; “a”; KL 4.68e-5, rel_l2 1.32e-3; wall 395 s | all pass |
| dog 1 token (`e2e_1tok_dog_064138`) | token 64; “a”; KL 1.83e-5; wall 395 s | all pass |
| `run.sh` encrypted entry (`20261219_064853_t1`), dog 1 token | token 64; “a”; KL 1.77e-5; wall 393 s | all pass |

- Encoder real check: 13 stages (12 blocks + xkv), 1,806 bootstraps, 480 registers, 28.45 s,
  peak 60.95 GB; blocks rel_l2 5.89e-4–1.19e-3; xkv K 1.222e-3 / V 9.723e-4 (432 states:
  48 K @ (28,1) + 384 V @ (28,2)).
- Decoder: 16 programs, 432 fixed cross states, entry (26,2); per-token fwd median 2.33 s
  (first 5.95–6.27 s), argmax 0.14 s, feedback 0.04 s, server median 2.51 s/token.
- 16-step server decode: 44.39 s; 4-token 14.17 s; 8-token 24.22 s; 2-token 9.05 s.
- Peak GPU ~79.4 GB; free after decoder setup 17.46 GB; evaluator RSS 27.6 GB, client 5.1 GB,
  cgroup peak 51.8 GiB; disk work 27/50 GB, root 12/30 GB, /dev/shm 8.1 GiB.
- Key bundles: encoder 8.03 GiB (194 keys), decoder 8.39 GiB (200 keys); xkv limbs 4.85 GiB host.
- Tests: **62 passed, 2 skipped** (51 CPU: reference 10, calibration 17, encoder 6, decoder 18;
  serving 11 non-e2e; 2 real e2e gated) + 6 subtests. 7 real E2E runs all pass.

## Artifacts

- Repo: `experiments/perseus_vit_gpt2/` (branch `experiment/perseus-vit-gpt2`).
- Public sanitized results: `results/` (no images, weights, activations, ciphertexts, keys,
  paths or secrets).
- Private server artifacts (not committed): `$WORK/plans/graphs/vitgpt2_encoder_197`
  (577,211 kernel nodes over 13 stages), `$WORK/plans/vitgpt2_encoder`,
  `$WORK/runs/graphs/vitgpt2_decoder`, `$WORK/plans/vitgpt2_decoder`,
  `$WORK/runs/serving/e2e_*`, `$WORK/runs/ref`, `$WORK/weights/hf_vit_gpt2_dc68f91`,
  `$WORK/datasets/vitgpt2`, logs under `$WORK/logs/`.
- Plans are deterministic artifacts; rebuild with `scripts/build_plans.sh` (see
  `docs/ENVIRONMENT.md`, `docs/CALIBRATION.md`). Encoder plan was assembled from per-block
  parallel runs (blocks 1–11 with fixed entry 32/d1 + safety list; block 12 xkv); block 0 from
  the sequential recipe; `rd` pass skipped for the first working plan.
- Model: `nlpconnect/vit-gpt2-image-captioning` @ `dc68f91c…`; official weights unchanged.
- Data: frozen 32/8/8 (COCO mini500 + Places365; licenses in `data/manifest.json`); images
  private, never committed.

## Known limitations / next steps

- Real CKKS covered 3 distinct images (airplane 1-token, dog 16, cat 16 + dog zero-vision and
  repeats), not the whole 8-image test set (each E2E ~7.5 min exclusive GPU). Next: batch a
  loop of test images with cached bundles/compiled plans.
- Real stale-cross-cache mismatch was not run end to end (evaluator discards cache after the
  phase); mismatch/zero-vision effects are shown in the plaintext-approximation ablation, and
  real zero-vision + multi-image confirm visual dependence. Next: add an evaluator
  `--xkv-from` replay of saved limbs for a real mismatch run.
- Real per-block timings and decoder-block intermediate decryptions were not instrumented
  (by design, server does not expose intermediates). Next: add debug-only stage profiling.
- Calibration-domain caveat: clips fitted on 32 calibration images; validation 0 OOB; outliers
  beyond the clip extrapolate. Encoder GELU h.6 and decoder GELU h.3 are capped best-effort;
  decoder h.2 is deg-255 (approved exception); xattn has 1 benign val row outside seed band.
- `rd` re-plan and `PLAN_RAISE_SEARCH` were skipped for speed; plans are working but not
  bootstrap-optimal.
- Isolation is functional (same host/user), not a production sandbox; key bundle caching and
  plan/bundle reuse are not implemented.
- Single-GPU headroom: peak 79.4 GB of 96 GB; longer sequences or multiple images per batch
  need re-planning.

## Next command (GPU idle)

```bash
cd $WORK/FHE-MedVLM
bash experiments/perseus_vit_gpt2/run.sh \
  --image $WORK/datasets/vitgpt2/test/coco_dog_000000052891.jpg \
  --max-new-tokens 16 --backend perseus --encrypted
```

Or the exact tested form:

```bash
RUN_DIR=$WORK/runs/serving/repro_16tok TOKENS=16 \
  IMAGE=$WORK/datasets/vitgpt2/test/coco_dog_000000052891.jpg THREADS=32 \
  CLIENT_WORK_DIR=/dev/shm/vitgpt2_client_repro_16tok \
  bash experiments/perseus_vit_gpt2/scripts/run_e2e.sh
```
