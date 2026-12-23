# Planned FHE Qwen decoder — next implementation roadmap (2026-12-23)

## Current state

- 64-layer Qwen decoder **fake** alignment completed:
  - real Lingshu-32B weights; rational RMSNorm, Qwen softmax (all 64 layers), Qwen SiLU (all 64 layers), QKV biases, GQA 5, mRoPE;
  - 3692.7 s; pre-final-norm hidden rel L2 24.3%; plaintext LM head gives first token `"The"`, matching HF.
- FHE chain still ends at **Lingshu vision 32/32 blocks** (true L2 2.10%, run 221.9 s, 78.8 GB).
- Resources ready: RTX PRO 6000 96 GB, cgroup 110 GiB, 14 shards, 45 GB data free, 55 GB /dev/shm.

## What planned FHE needs (not yet implemented)

1. **Qwen planned prefill driver**
   - Adapt `perseus.examples.llama.planned.LlamaPlannedPrefill` for a Qwen model:
     - QKV bias, GQA 5, mRoPE (MropeRope), Qwen rational norm/softmax/SiLU configs;
     - rows/image tokens as inputs (currently `LlamaPrefill.prefill` embeds token ids; Qwen needs image-token rows);
     - per-block PCMM streaming (`decoder_onfly.meta_linears`/`build_decoder_block` + upload/evict) so the 62 GB of decoder linears are not resident;
     - graph capture (fake) → `make_plan.sh` prefill recipe → plan dir → compile → session.
2. **Graph capture / plan**
   - 64-layer graph capture on CPU/fake; plan using the prefill recipe (bootstrap levels, PCMM raises, GQA/CCMM attention);
   - prior design estimate: GPU ~78–82 GiB, host with streaming maybe 25–45 GiB transient; our cgroup 110 GiB may fit, but must be measured.
3. **FHE LM head 152064**
   - final RMSNorm gamma folded into untied LM head; 5 tiles of N=32768; client decrypts all 152064 logits;
   - only the last query is needed for the first token (possible `PF_LAST_QUERY`/token mask).
4. **FHE merger + handoff**
   - merger 256→64 / 1280→5120: ln_q, 4-slice W0, erf GELU, W2, raster/image-row handoff; or two-session encrypted handoff.
5. **Client/evaluator isolation**
   - client encrypts image/prompt; evaluator runs vision+merger+decoder+LM head; client decrypts only final logits and picks `"The"`.
6. **Accuracy**
   - fake hidden L2 24.3% is high; before trusting FHE logits, tune deep-layer configs (norm/SiLU/softmax) and possibly image-token handoff.

## Suggested next milestones

- M1: Qwen planned 1-layer (or 4-layer) graph capture + plan + FHE run; compare hidden to fake/HF.
- M2: 64-layer planned FHE decoder on reference image tokens; LM head plaintext validation.
- M3: FHE LM head 152064; compare logits/first token.
- M4: FHE merger + vision-to-decoder encrypted handoff; full chain first token `"The"`.
- M5: client/evaluator two-process isolation and final handoff.

## Evidence / files

- `results/decoder_64_fake_alignment_20261223.json`, `DECODER_HANDOFF_20261223.md`
- scripts: `qwen_decoder_64_fake.py`, `fit_qwen_decoder_configs_rational.py`, `fit_qwen_softmax_all.py`, `capture_decoder_all_scores.py`
- GPU: `/root/autodl-tmp/medveil-a32/decoder_configs_qwen_softmax_all.pkl`, `/root/medveil-a32/logs/qwen_decoder_64_fake2.log`
