# Final status — Lingshu-32B adaptive-column FHE experiment (2026-12-23, round 100)

## Validated real-CKKS milestones

1. **Lingshu vision 32/32 blocks (real CKKS)** — PASS
   - 32 programs, 192 registers, 19,112 plaintext keys, 129 PCMM linears, 153 rotation keys.
   - compile 258 s, setup 102.1 s, run 221.9 s, total memory 78.8 GB.
   - true L2 error 2.10%; max/refmax 3.99%.
2. **Qwen decoder 1/64 layers planned FHE** — PASS, numerically validated
   - plan `qwen_dec1_prefill`; 1 program, 570 bootstraps, 4 PCMM linears.
   - setup ~136 s, forward 10.81 s, total memory 63.8 GB.
   - hidden 90x5120 vs HF layer0: rel L2 **2.16%**, max_abs 2.616, max 74.92 vs 75.0.
   - matches fake 1-layer rel L2 2.13%.
3. **64-layer Qwen decoder fake** — PASS, first token matches
   - real Lingshu-32B weights; rational RMSNorm, Qwen softmax/SiLU all 64 layers; mRoPE, GQA5, QKV bias.
   - 64 blocks; 3692.7 s; pre-final-norm hidden rel L2 24.3% (high).
   - plaintext LM head: first token **785 = "The"**, matches HF; top5 `The/Color/A/RGB/Phot` identical; logits rel L2 3.20%.
   - 2-layer fake: rel L2 2.61% vs HF layer1.

## Not validated / failed

- **2-layer planned FHE**:
  - after `PLAN_NO_CACHE_SIDE=1` (extra grouped hidden carries are not K/V cache reads), 2-layer plan compiles cleanly and runs (2 programs, 1140 bts, 21.56 s, 65.5 GB);
  - hidden is invalid: max 2570–2605 vs HF layer1 73; rel L2 68–69.
  - tests that failed to fix: keep_going; forcing 108 degree pins; setting block0 exit_var to first group; PLAN_DELIB_DEG=1; PF_ROT_PRUNE=0.
- **4-layer planned FHE**: plan_deg_error at blocks 1–3 (108 errors/block); not resolved.
- **FHE LM head 152064**: not implemented (LM head is plaintext in fake validation).
- **FHE merger** (256→64, 1280→5120), image-row handoff: not implemented.
- **Client first token / two-process isolation**: not done.
- **No FHE first token**: first-token evidence is fake decoder + plaintext LM head → "The"; vision chain is 32/32 real CKKS.

## Round 102 update

- Confirmed the Program output order after setting block0 `exit_var` to the first group: `sc_blk0_12907..12916` (correct original order), but 2-layer FHE hidden is still invalid (max 2570, rel L2 68.4).
- Therefore block0 exit-vs-first output order is not the root cause; the remaining failure is in planned cross-block wiring/entry map for the 10 grouped hidden carries (block0 outputs vs block1 inputs), not in Qwen block1 math (2-layer fake rel L2 2.61%).
- 1-layer FHE hidden remains validated at rel L2 2.16%.

## Concrete blocking condition

Qwen decoder blocks carry **10 grouped hidden ciphertexts** between blocks (`anon_24561..24597`), unlike the single-exit case. The stock planned runner/plan path does not correctly wire these grouped carries for block1 (compile check can be satisfied, but block1 hidden explodes). Remaining work needs a Qwen-specific planned prefill wiring/entry-map (or Perseus planner fix) plus grouped-output mapping, then LM head and merger, then client isolation.

## Artifacts

- Repo scripts: `experiments/adaptive_column_fhe/scripts/` (`qwen_decoder_64_fake.py`, `fit_qwen_decoder_configs_rational.py`, `fit_qwen_softmax_all.py`, `capture_decoder_all_scores.py`, `qwen_run_prefill_capture.py`, `qwen_run_prefill_planned.py`, ...).
- Local artifacts: `work/route_a/handoff_decoder_calib_20261223/` (configs, scores, refs, logs, fake/FHE hidden).
- GPU: `/root/autodl-tmp/medveil-a32/` (models, decoder configs pkl, refs), `/root/medveil-a32/` (scripts, graphs, plans, logs), `/root/medveil-a32/perseus` (Perseus checkout with local planner patch `PLAN_NO_CACHE_SIDE`).
- Results: `results/decoder_64_fake_alignment_20261223.json`, `decoder_1layer_fhe_validation_20261223.json`, `decoder_2layer_fake_vs_fhe_20261223.json`, `DECODER_HANDOFF_20261223.md`, `PLANNED_DECODER_ROADMAP_20261223.md`.
- HEAD `84a9cfe` on branch `route-a/pro6000`; remote pushed.

## Next concrete steps

1. Trace block0 outputs → block1 inputs in planned runtime (actual slot mapping; Program output order vs grouped carries); compare FHE block0 output groups to block1 input groups.
2. Try Qwen-specific planned driver / explicit stage output map (`PLAN_ENVELOPE_STRICT`/`PLAN_ENTRY_MAP`) so all 10 carries enter block1 at correct level/degree/order.
3. Validate 2-layer hidden vs HF layer1, then extend to 4/64 with per-block PCMM streaming (~60 GB linears cannot be resident).
4. Implement FHE LM head (5 tiles, 152064 logits), FHE merger + handoff, client/evaluator isolation, final `"The"` first token.
