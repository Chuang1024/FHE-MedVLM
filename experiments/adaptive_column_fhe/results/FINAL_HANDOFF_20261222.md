# Lingshu-32B FHE experiment — handoff state 2026-12-22

## Environment (new westb RTX PRO 6000 VM)

- CUDA 13.2, Rust 1.99.1; Perseus built from source (`perseus._pc` ok), with blocked rational-norm patch.
- visual.* 390 tensors (1.3 GB) fetched from hf-mirror.
- Repo branch `route-a/pro6000`; latest commit at handoff: `7f6bee6` (code/results) plus this file.

## Farthest continuous real-CKKS chain

**Lingshu vision blocks 0..31 (32/32), including full-attention blocks 7, 15, 23, 31.**

- Plan: `qwen_vision_l32_kv1` (mixed: block0 old default-KV plan + blocks1..31 `KV_ENTRY_LEVEL=28`, `KV_ENTRY_DEG=1`); `pcmm_calib_l32_v2.json`.
- 32 programs, 192 registers, 19112 plaintext keys (2619 distinct), 129 PCMM linears, 153 rotation keys.
- compile 258 s (record 135.8 + compile 122.6), session setup 102.1 s (keygen 5.7), **run 221.9 s**.
- total memory 78.8 GB (GPU 79.3 GB); fits 96 GB, no stage split.
- hidden vs `vision_ref`: max_abs 1010.9, max/refmax 3.99%, **true L2 2.10%** (ref max 25366.2).
  - fake32 true L2 1.44%; 16-block real CKKS true L2 0.218%.
- Single-process planned run; not the isolated client/evaluator protocol.

Artifacts: `runs/l32/{l32_planned_hidden.npy,logs/l32_planned.log,pcmm_calib_l32_v2.json}`, `plan_l32_kv1.tar.gz` on the new VM; local `work/route_a/handoff_lingshu_l32_westb/`; CPU node `/home/user/medveil_fhe/`.

## First-token proxy validation (NOT FHE merger/decoder)

- Plaintext merger applied to FHE32 hidden: image tokens rel L2 2.46% vs ref32.
- Exact HF decoder with image tokens replaced by ref32 / fake32 / FHE32 tokens:
  **all give first token 785 = "The"** (FHE32 top5: The 18.0, Color 17.5, A 17.0, RGB 16.5, the 16.25).
- This validates that the real-CKKS vision accuracy preserves the target first token under an exact decoder. Merger and decoder are not FHE here.

## Not implemented / not run

- FHE merger (256 -> 64 tokens, 1280 -> 5120; ln_q RMSNorm, 4-slice W0, exact-erf GELU, W2, image-row handoff).
- FHE 64-layer Qwen2.5-VL decoder (GQA 5, mRoPE, SwiGLU, QKV biases, PCMM streaming, image-row handoff).
- LM head 152064, client final decryption and first-token selection.
- End-to-end FHE first-token comparison with plaintext `"The"` and two-process client/evaluator isolation.

## Blocker at handoff

- Full 66.9 GB Lingshu weights are not yet on the new GPU. shard1 (4.96 GB) transferred in 714.9 s; shard2 was about 2.4 GB at handoff; CPU->GPU measured 3-7 MB/s, so the remaining transfer was expected to take hours.
- New VM capacity: data disk 44 GB free + `/dev/shm` 55 GB; plan was shards 1..7 on disk and 8..14 on `/dev/shm`.
- User can mount/copy `weights/lingshu-32b` directly to the new GPU (or provide a larger/faster disk) to skip the transfer.
- Even after weights arrive, FHE merger and the 64-layer decoder still require substantial Perseus adaptation, planning and runtime work.

## ViT-GPT2 baseline (complete, unchanged)

- Complete two-process real-CKKS ViT-GPT2 pipeline remains PASS: first token 64 = `"a"`, 16-token text `"a man is pushing a cart with a suitcase "`, FP64 16/16 identical; this is not Lingshu-32B.
- Lingshu plaintext reference first token on the synthetic colour-block image: 785 = `"The"`.
