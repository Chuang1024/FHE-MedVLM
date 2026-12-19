# Serving: isolated client and evaluator for the ViT-GPT-2 encrypted pipeline

This document covers the two-process serving path implemented in
[`client.py`](../client.py) and [`evaluator.py`](../evaluator.py), the one-command runner
[`scripts/run_e2e.sh`](../scripts/run_e2e.sh), and the contract tests in
[`tests/test_serving.py`](../tests/test_serving.py).

The product requirement is the threat model: **the model provider must not see the user image or
prompt**. The serving split makes that structural:

* the **client** process holds the CKKS secret, reads the user image, encrypts the image rows and
  the BOS row, and decrypts the returned logits and CutMax `z` frames; it never opens a
  `perseus._pc.Session`;
* the **evaluator** process is secret-free and image-free: it serves the key manifests, builds its
  sessions from the client's bundle with `Session.from_bundle`, runs the encrypted encoder and
  decoder, and never sees the image, pixels or the client secret.

Both processes use the Perseus wire protocol (`perseus.serve.server.serve_one` /
`perseus.client.Remote`) and one client secret for both phases, so the encoder's encrypted
cross-cache hand-off is decryptable by the decoder session without any key material crossing the
server.

## Processes and phases

```
client process (no GPU)                         evaluator process (GPU; no secret, no image)
────────────────────────                        ─────────────────────────────────────────────
image -> rows (197,768) -> pad 256
blocked_slots -> 4 slot vectors                 phase 1: VitGpt2Encoder + VitPlannedPrefill
  handshake(encoder contract)  ──────────────▶  manifest = Session.key_manifest(cfg, keys, **session_kwargs)
  keygen(manifest) -> bundle   ──────────────▶  Session.from_bundle + complete_setup (no secret)
  encrypt 4 frames @ input metas ────────────▶  import_ct -> run.run(x0=...) -> 432 xkv limb states
  run(phase="encode")          ◀──────────────  small metadata only (states stay on the server)
  bye                                           serve_one returns; encoder session closed

                                                (env restored and Perseus modules purged, so the decoder phase
                                                 imports its own env-bound constants; then phase 2 compiles)

  handshake(decoder contract)  ──────────────▶  phase 2: VitGpt2Decoder twin + GenerateRun/GenRecorder
  keygen(manifest) -> bundle   ──────────────▶  Session.from_bundle + complete_setup (no secret)
  encrypt BOS row @ input meta ──────────────▶  import_ct(BOS); give_kv(import_cts(432 xkv limbs))
  run(phase="decode", tokens=16) ◀───────────── 16 fixed steps: token(0), export logits, argmax, export z,
  bye                                           feedback -> token(j+1)...  -> [logits_0,z_0,...,logits_15,z_15]
  decrypt logits/z, tokens, text, metrics
```

The client secret is generated once (or loaded from a private 0600 cache file), and the two
sessions derive their keys from the **same** bundle secret. Each phase asks for its own plan's key
manifest and uploads its own bundle; bundles are generated per plan and removed after upload.

### Why two sequential phases in one evaluator process

The encoder and decoder plans were captured under different Perseus runtime environments. Some
Perseus modules read switches at import time (`impl.activation`, `impl.poly`, `impl.attention`,
`examples.gpt2.prefill`); importing the decoder with the encoder's exports still in `os.environ`
could change the recorded op stream and invalidate the decoder plan. After the encoder session is
closed, the evaluator:

1. restores the launch environment (`os.environ` snapshot),
2. removes the `perseus.*` Python modules except the native `_pc` extension (`purge_perseus`),
3. imports the decoder modules fresh under the decoder environment.

The encoder and decoder GPU sessions never coexist: the encoder session is closed (`run.close()`,
`model.close()`, `sess.close()`) and the 432 xkv limb states are held in host memory (~2.5-3 GiB)
while the decoder phase compiles and loads its session. `gc.collect()` is called between phases.

### Chain compatibility

The encoder's xkv limbs are imported into the decoder session as residues of the same CKKS chain
(`generation.import_cts` -> `run.fhe.import_limbs`). The encoder and decoder plans **must** use the
same `chain.preset` (the team's plans use `n32a4`). The client and evaluator both derive the chain
from `cfg["chain.preset"] or "n32"` and refuse to run if the two plans disagree; the client also
verifies `params_hash` at both handshakes.

## Plan / config contract

Defaults (override with flags or environment variables in `run_e2e.sh`):

| item | default |
|---|---|
| encoder plan | `$WORK/plans/vitgpt2_encoder` |
| decoder plan | `$WORK/plans/vitgpt2_decoder` |
| encoder configs | `experiments/perseus_vit_gpt2/configs/encoder_configs.json` |
| decoder configs | `experiments/perseus_vit_gpt2/configs/decoder_configs.json` |
| public calibration encoder output | `$DEC_PLAN/capture_enc_out.npy` (197 x 768 float64, calibration airplane 5477) |

Encoder plan requirements:

* `block_0_placement.json` .. `block_12_placement.json` (12 ViT blocks + the `xkv` stage) and
  `PLAN_CMD.txt`; the session config is Perseus' planned-encoder `plan_config(plan, graphs)`.
* `xkv_metas.json` with the 432 `(level, deg)` pairs the compiled xkv stage hands over (in
  `cache_cts` order). The evaluator compiles the encoder at startup and **checks** the compiled
  metadata against this file (writing it only if missing; a mismatch is a hard error).
* `pcmm_calib.json` (PCMM band shifts) as used at capture; Perseus' runtime line.

Decoder plan requirements:

* `block_0_placement.json` .. `block_13_placement.json` (12 blocks, tail, CutMax) **and**
  `block_0_feedback_placement.json` (generation needs the feedback variant; `GenerateRun.plan_overlay`
  requires the file). A `block_14_placement.json` is optional: `GenerateRun.prepare` writes a
  feedback-stage stub into the run overlay when absent.
* captured with `--enc-plan` so the twin's `cross_metas` equal the encoder plan's `xkv_metas`; the
  evaluator asserts the twin's fixed cross-cache metadata equals the encoder's compiled metadata and
  fails early with a clear message otherwise.
* captured with the decoder entry `--entry 26:2` (the Whisper-style recipe's `BLOCKS_ENTRY_LEVEL=26`,
  `BLOCKS_ENTRY_DEG=2`). The evaluator reads that entry from the plan's `PLAN_CMD.txt` recipe
  (`--dec-entry LEVEL:DEG` overrides), passes it to the decoder twin (`build_fake_model(entry=...)`),
  and asserts the compiled block-0 input metadata equals the entry. The client encrypts the BOS
  row at the manifest's compiled block-0 `(level, deg)` (so at `(26, 2)` for this entry); all later
  tokens enter block 0 at the feedback landing, which must match the plan's feedback entry.
  Any pre-compile of the decoder (`decoder_runner planned --compile-only`) must pass the same
  `--entry`.
* `capture_enc_out.npy`: the **public** calibration encoder output used only to fill the decoder
  twin's cross caches (`VitGpt2Decoder.fill_plain`). It is not the user's image and never comes from
  the client. If it is missing, the evaluator falls back to computing it from the public calibration
  image `$WORK/datasets/vitgpt2/calibration/coco_airplane_000000005477.jpg` (logged), and refuses if
  that is unavailable too.

Config selection: an explicit `--enc-configs` / `--dec-configs` wins; otherwise the plan's
`PLAN_CMD.txt` `configs=` line is used; otherwise the experiment's own configs file. The
approximation configs are not part of the session contract hash, but the twin/compile must run with
the configs the plan was built for (the runner logs the resolved paths, and the client summary
records them).

## Client input packing

The image transform is the public official one (`weights.image_rows`: RGB, bilinear 224x224,
mean=std=0.5, channel-first, patches in row-major order with a zero CLS row):

1. `rows = weights.image_rows(image)` -> `(197, 768)`;
2. pad to 256 rows exactly like `VitPlannedPrefill.input_values` / `VitGpt2Encoder.prefill`: append
   copies of the last 59 rows (`rows[138:197]`), so rows 197..255 are padding keys masked by the
   encoder's bidirectional attention (`keys=197`);
3. pack with Perseus' own `blocked_slots`:
   `blocked_slots(padded, Chunks(256, 32, bidir=True, keys=197), Blocks(Dims.gpt2(), 1024))`
   -> `[4][1]` slot vectors of 32768 complex slots (feature `r` at slot `r*32 + lane`, chunk pairs
   `g=0..3`; even chunk real, odd imaginary);
4. encrypt each of the 4 vectors at the encoder's compiled block-0 input `(level, deg)` (from the
   manifest) with `Client.encrypt(..., seeded=True)` (seeded frames are expanded by the server's
   `import_ct`).

The decoder's forced start is the public BOS row (`BOS = EOS = 50256`, position 0):

```
row = token_embedding(store, BOS, 0) = wte[BOS] + wpe[0]
v   = pack_token_rows([row], 32768, 1024, 768)          # feature i at slot i*32 (real)
```

and is encrypted at the decoder's compiled block-0 token-input `(level, deg)`.

The client does not trust the server with the layout: the manifest carries the input metadata, and
both sides check the frame `(level, deg)` against the compiled program (`evaluator` checks on
import; the client checks the manifest and the server checks the BOS frame before use). The
evaluator validates that all 4 encoder frames match the compiled block-0 inputs before running.

## Phase 1: encrypted encoder and xkv hand-off

The encoder handler is a `VitPlannedPrefill` subclass (`ServedVitPlannedPrefill`). It records the
13 stages on the CPU twin with **public placeholder rows**: the public calibration airplane's
`weights.image_rows` (the same rows the plan's compile-only check used; `--enc-twin-image` overrides,
zeros `(197,768)` if the image is unavailable — the op stream depends on the token count only) and
compiles them. Its `setup` replicates `EncoderPlannedPrefill.setup`
verbatim, except that the real session is built with
`_pc.Session.from_bundle(cfg, keys, bundle, **kwargs)` instead of `_pc.Session(...)`:
plaintext aliases, `bind`, `complete_setup`, `pcmm_upload`, `stage`, then secret drop.

On the client's `run` with 4 encrypted frames:

* `_pc.import_ct(sess, frame)` for each frame, checking `(level, deg)` against the compiled program
  and mapping stage-input order to program-input order;
* the no-secret probe: `sess.has_secret` / `fhe.has_secret_key` must be false, and
  `fhe.decrypt_slots_complex(ct)` must raise "this session holds no secret";
* `run.run(x0=cts)` -> `device_sync` -> the 13 stages; the last stage's 432 output registers are
  exported one at a time with `fhe.export_limbs(ct)` (`{"c0","c1" (limbs, N) uint32, "level"
  (top limb), "noise_level", "noise_factor"}`); each state's `c0`/`c1` is kept in evaluator memory
  (uint32 when the build's words fit, as the n32 build's do; uint64 otherwise). The limb format is
  exactly `generation.import_cts`' input; the `(level, deg)` metadata of the 432 states is the
  encoder plan's `xkv_metas`.
* The handler returns only small metadata (`n_states`, `n_inputs`, import/run/export timings, limb
  bytes, level/noise-level sets, `has_secret=False`, probe result). No ciphertexts, keys or image
  data leave the evaluator.

The client closes the session (`bye`); the evaluator closes the encoder session and frees it.

## Phase 2: decoder twin, imported cross caches, 16 fixed steps

The decoder handler builds the CPU twin with `decoder_runner.build_fake_model(configs,
runtime_plan=DEC_PLAN)` and fills its cross caches from the public `capture_enc_out.npy`
(`fill_plain`), with `model.cross_metas` set to the encoder's `xkv_metas`. It checks the twin's
fixed cross-cache metadata (432 states) equals the encoder metadata. It then records and compiles
the generation plan through `GenerateRun` / `GenRecorder` (`ServedGenerateRun` subclass):

* labels `block_0..block_11` (transformer blocks), `block_12` (tail: final LN + full 50257 LM head,
  paired `W_tile=32768` tiles), `block_13` (CutMax over the full vocabulary), `block_14` (feedback
  embed, stubbed by `GenerateRun` if the plan has no placement), and the `block_0_feedback` variant;
* `pool = 16 + 432` (the session's ciphertext pool holds the fixed cross states once);
* `dyn_rot = [1] + [-i for i in range(32)]` as `generation.planned_run`;
* placeholder rows are the public BOS + 16 EOS embeddings (`generation.teacher_rows`); the twin's
  token values only feed the op stream's plaintext values, which are token-independent.

On load (`from_bundle` + `setup`), the evaluator imports the 432 xkv limbs into the decoder session
with `generation.import_cts` (`give_kv` per layer; `import_limbs` after a fresh encryption at the
top-limb level) and drops the host limb arrays. `import_cts` checks the imported `(level, deg)`
equals the decoder program's expected fixed-state metadata.

On the client's `run` with the encrypted BOS row:

* `import_ct` the BOS frame; check `(level, deg)` equals block 0's compiled input metadata; the
  no-secret decrypt probe is repeated;
* token 0 runs through `run.token(0, rows, argmax=True)`; the handler's `input_ct` returns the
  client's BOS frame. Later tokens enter block 0 through the encrypted feedback entry, never through
  `input_ct`;
* per step:
  1. `token(pos)` (blocks 0..11 + tail), device sync, `serve.export_frame(run.sess, run.ct(reg))`
     for the logits frame (the packed 50257-token pair; `export_frame` drops rows the client does
     not decode);
  2. `run.argmax(pos)` (CutMax) and `serve.export_frame(..., bound=Z_BOUND=4.0)` for the z frame;
  3. if `pos+1 < n`: `run.feedback(pos)` (the encrypted one-hot z through the tied embedding and
     the next position's wpe), then `run.token(pos+1, ..., entry=x, variant=block_0_feedback)`;
* **no EOS stop server side**: all `n` steps run; a generated EOS (token 50256) is fed back like any
  other token, and the client truncates the text at the first EOS;
* the handler returns `[logits_0, z_0, ..., logits_{n-1}, z_{n-1}]` (2n frames) plus per-step
  `fwd_s`, `argmax_s`, `feedback_s`, `server_s` and the token records.

`n` is chosen by the client (`--tokens 1..16`, default 16). The handler always prepares the 16-step
plan (17 teacher rows) so any `n <= 16` runs on the same compiled programs. `--tokens 1` is the
quick acceptance run (one forward + CutMax); `--tokens 16` is the full generation (for the test dog
image, EOS arrives at step 13 and steps 14-16 still run).

## Client decryption, text and metrics

For each step j:

* `decode_logits(shim, [frames[2j]], 50257, 32768)` -> `(50257,)` float64 logits;
* `decode_z(shim, [frames[2j+1]], 50257, 32768)` -> `(50257,)` CutMax `z`;
* `shim.ops.decrypt_slots_complex` is just `lambda f: client.decrypt(f)[0]` — the shim only decrypts;
* `token = argmax(z)` (full vocabulary: column == token id), `fhe_argmax = argmax(logits)`;
* CutMax checks: `z_mass`, `z_off_sum`, `z_off_max`, `z_margin`, `cutmax_is_argmax`,
  `fhe_argmax_is_top1`, logits margin.

Text and reference:

* tokens are mapped with the official tokenizer; the text is decoded from the ids before the first
  EOS (`text_of` also records the EOS position and the tokens after EOS); `--ref` (default on)
  computes the FP64 reference locally from the public weights and the image rows:
  `weights.encoder_ref` -> `generation.reference_steps` (fixed `n` steps, no EOS early stop), then
  `generation.compare_tokens` and per-step `generation.logits_metrics` (top1, ref_rank, KL,
  max_abs, rel_l2, top5), plus text equality against the FP64 text;
* `--allow-mismatch` lets an exploratory run report token/logit mismatches without failing the
  contract checks; without it, PASS requires the isolation/contract checks **and** token/text
  agreement with FP64 (when `--ref` is on).

The client writes a sanitized JSON summary (`--out`, default `$RUN_DIR/client_result.json`):
tokens, text, EOS position, per-step logits/z metrics, FP64 comparison, timing breakdown (keygen per
phase, image/BOS encryption, round-trips, decryption, wall), bytes (image frames, BOS frame, result
frames, wire sent/received, bundle bytes), server metadata, chain/params hash, config/plan paths and
the `checks` map. It does not contain image pixels, the image path (only `--image-id`, default
basename), key bytes or the secret file path. Logs and JSON stay in the private run directory
(mode 0700); nothing is written to the repository.

## Key isolation and gates

* The client secret is cached at `--secret-file` (default
  `$WORK/private/serving_client_secret_<chain>.bin`), mode 0600 in a mode 0700 private directory. It
  is generated once with `ClientSecret.generate(chain=...)`; later runs load it. It is never logged
  and never sent. Key bundles are generated per manifest in the client's private work dir, sent
  once, and deleted by `Remote.provide_keys`.
* The evaluator's parser has **no** image argument and **no** secret-file argument; it never reads
  the client's image or secret. `tests/test_serving.py::test_static_key_isolation` checks (AST) that
  the client source never references `Session`, `from_bundle`, `key_manifest`, `import_ct`,
  `export_ct`, `export_limbs`/`import_limbs`, and that the evaluator source never references
  `Client`, `ClientSecret`, `keygen` or a secret file.
* After `from_bundle` + setup, both handlers assert `not sess.has_secret and not
  fhe.has_secret_key`, and call `fhe.decrypt_slots_complex` on a ciphertext (an imported client
  frame for the encoder; the BOS frame for the decoder) and require the "
  this session holds no secret" refusal. The evaluator's result JSON records both flags and both
  probe results; its `pass` requires them.
* The evaluator's `run` headers report `has_secret=false` / `fhe_has_secret=false`; the client
  checks these and refuses a server that reports a secret.
* `run_e2e.sh` refuses to run on a GPU other processes are using unless `FORCE=1`; the evaluator
  repeats the check. Do not clobber another agent's job.

## Running

On the server (`$WORK` = `/root/autodl-tmp/medveil-vitgpt2`, repo synced to `$WORK/FHE-MedVLM`):

```bash
# 1-token acceptance run (defaults to the calibration airplane for a 1-token run)
TOKENS=1 bash experiments/perseus_vit_gpt2/scripts/run_e2e.sh

# 16 fixed steps on the test dog (EOS at step 13, steps 14-16 continue)
TOKENS=16 bash experiments/perseus_vit_gpt2/scripts/run_e2e.sh

# explicit image / output dir / more keygen threads
IMAGE=/path/to.jpg RUN_DIR=$WORK/runs/serving/dog_t16 THREADS=64 TOKENS=16 \
  bash experiments/perseus_vit_gpt2/scripts/run_e2e.sh
```

The script launches the evaluator and the client as separate processes and prints the result
summary; logs are in `$RUN_DIR/logs/{evaluator,client}.log`, the sanitized summaries in
`$RUN_DIR/{evaluator,client}_result.json`, and a compact sanitized `$RUN_DIR/summary.json`
(tokens/text/EOS, FP64 comparison, per-step metrics, timings, bytes, checks; no absolute paths,
secrets or pixels). `run_e2e.sh` sets `LD_LIBRARY_PATH=/usr/local/cuda-13.2/lib64`,
`CUDA_VISIBLE_DEVICES`, `PYTHONPATH` (repo + Perseus `python/`) and `VITGPT2_MODEL_DIR`. Expect the
evaluator to compile the encoder (minutes) before the encoder socket appears and to compile the
decoder (minutes) between the phases; the client waits up to `CONNECT_TIMEOUT` (default 7200 s) for
each socket.

Environment variables: `WORK`, `REPO`, `PY`, `IMAGE`, `TOKENS`, `RUN_DIR`, `THREADS`, `FORCE`,
`ENC_GRAPHS`, `ALLOW_MISMATCH`, `REF`, `CONNECT_TIMEOUT`, `ENC_PLAN`, `DEC_PLAN`, `ENC_CONFIGS`,
`DEC_CONFIGS`, `DEC_ENTRY`, `SECRET_FILE`, `CLIENT_WORK_DIR` (key-bundle staging; set it to another
filesystem, e.g. `/root/serving_client`, if a plan's bundle is large enough that the bundle file plus
the server's received copy would not fit twice under `$WORK/runs`), `ZERO_VISION=1` (ablation, below).

### Zero-vision ablation

`--zero-vision` (client) / `ZERO_VISION=1` (`run_e2e.sh`) replaces the image rows with zeros **after**
the public preprocessing and **before** both the encrypted input packing and the local FP64 reference.
The client therefore encrypts an all-zero 197x768 image and compares the decrypted caption with the
FP64 greedy caption of the same zero rows; the encryption/decryption/key-isolation path is unchanged.
The evaluator is unchanged (it still uses the public calibration image for its twin placeholder rows
and `capture_enc_out.npy`, which only fix the op stream/plaintexts). A different caption from the real
image is the point of the ablation; `zero_vision: true` and `reference_input: "zeros"` are recorded in
the result JSON.

```bash
ZERO_VISION=1 TOKENS=16 IMAGE=.../test/coco_dog_000000052891.jpg RUN_DIR=... \
  bash experiments/perseus_vit_gpt2/scripts/run_e2e.sh
```

## Tests

```bash
# pure layout/text/manifest/isolation tests: any Python with numpy; the Perseus-dependent ones skip
PYTHONPATH=$WORK/perseus/python $WORK/perseus/.venv/bin/python -m pytest \
    experiments/perseus_vit_gpt2/tests/test_serving.py -q

# real two-process smoke with the plans (slow; gated): 1 token
VITGPT2_SERVING_E2E=1 PYTHONPATH=$WORK/perseus/python $WORK/perseus/.venv/bin/python -m pytest \
    experiments/perseus_vit_gpt2/tests/test_serving.py -q -k e2e

# the full 16 fixed steps on the test dog (gated separately; ~2x the time)
VITGPT2_SERVING_E2E_16=1 PYTHONPATH=$WORK/perseus/python $WORK/perseus/.venv/bin/python -m pytest \
    experiments/perseus_vit_gpt2/tests/test_serving.py -q -k 16_steps
```

`test_serving.py` covers: image-row padding and the blocked slot layout reconstruction; BOS
`pack_token_rows` layout; EOS text truncation; manifest/contract validation; the static key
isolation contract; the 0600/0700 secret cache; config/contract/chain agreement between client and
evaluator (and Perseus' `plan_config`); and a fast no-model two-process probe that exercises keygen,
bundle upload, `from_bundle`, `complete_setup`, the no-secret decrypt refusal and echoed frames
using the same helper code as the real path.

## Measured runs (2026-12-19, RTX PRO 6000 Blackwell 96 GB)

Six real two-process CKKS runs (one client, one secret-free evaluator, one cached client secret) all
passed: client `pass=True` (11 checks) and evaluator `pass=True` (8 checks) in every run. Compact
sanitized results, per-step metrics, A/B comparisons and timings/bytes are in
[`results/serving_e2e.json`](../results/serving_e2e.json) and
[`results/serving_e2e.md`](../results/serving_e2e.md); full logs/JSONs are in the server run dirs.

| run | image | steps | EOS / text (first-EOS truncation) | vs FP64 | run dir under `$WORK/runs/serving/` |
|---|---|---|---|---|---|
| 1-token airplane | `calibration/coco_airplane_000000005477.jpg` | 1 | none / `a` | 1/1 | `e2e_1tok_055848` |
| 16-token dog | `test/coco_dog_000000052891.jpg` | 16 | 13 / `a dog is playing with a frisbee on the beach ` | 16/16 | `e2e_16tok_060711` |
| 16-token cat | `test/coco_cat_000000051008.jpg` | 16 | 9 / `a cat is sitting on a laptop computer ` | 16/16 | `e2e_16tok_cat_061636` |
| zero-vision dog | `test/coco_dog_000000052891.jpg` (zeros encrypted) | 16 | 10 / `a small white bird is flying through the air ` | 16/16 (zero-rows FP64) | `e2e_16tok_zerovision_062509` |
| dog repeat | `test/coco_dog_000000052891.jpg` | 16 | 13 / same dog caption | 16/16 | `e2e_16tok_dog_repeat_063253` |
| dog 1-token | `test/coco_dog_000000052891.jpg` | 1 | none / `a` | 1/1 | `e2e_1tok_dog_064138` |

Encrypted tokens: dog `[64, 3290, 318, 2712, 351, 257, 1216, 271, 20963, 319, 262, 10481, 220,
50256, 64, 3290]` (repeat identical; steps 14-16 continue after EOS); cat `[64, 3797, 318, 5586, 319,
257, 13224, 3644, 220, 50256, 64, 3797, 318, 5586, 319, 257]` (steps 10-15 continue); zero-vision
`[64, 1402, 2330, 6512, 318, 7348, 832, 262, 1633, 220, 50256, 64, 1402, 2330, 19401, 318]` (steps
11-15 continue); 1-token runs `[64]`.

| run | keygen enc / dec (s, GiB) | enc run / export (s) | dec import (s) | dec round-trip (s) | fwd / argmax median (s) | downlink (MiB) | enc total / client wall (s) |
|---|---|---|---|---|---|---|---|
| 1-token airplane | 18.4/8.03 / 19.1/8.39 | 28.5 / 12.3 | 13.7 | 6.2 | 5.95 / 0.19 | 3.50 | 389 / 395 |
| 16-token dog | 18.7/8.03 / 19.2/8.39 | 28.6 / 13.0 | 13.5 | 44.5 | 2.33 / 0.14 | 56.01 | 437 / 449 |
| 16-token cat | 18.1/8.03 / 19.1/8.39 | 28.5 / 13.1 | 13.6 | 43.7 | 2.33 / 0.14 | 56.01 | 428 / 439 |
| zero-vision dog | 18.6/8.03 / 18.9/8.39 | 28.4 / 12.3 | 14.6 | 44.3 | 2.34 / 0.14 | 56.01 | 426 / 440 |
| dog repeat | 18.6/8.03 / 19.1/8.39 | 28.4 / 12.3 | 14.5 | 44.1 | 2.33 / 0.14 | 56.01 | 424 / 438 |
| dog 1-token | 18.5/8.03 / 18.8/8.39 | 28.4 / 12.1 | 15.2 | 6.2 | 5.96 / 0.18 | 3.50 | 389 / 395 |

Common per-run constants: encoder compile 65-66 s, encoder session setup/load 78-79 s, decoder compile
16.5 s, decoder session load 33.6 s, feedback 0.04 s/step; encoder GPU session 60.9 GB, decoder session
78.8 GB (peak ~79.4 GB; free after decoder 17.46 GB); host xkv limbs 4.85 GiB (432 states, uint32,
level 28: K deg 1, V deg 2); image frames 4 seeded at `(26, 1)` = 25.00 MiB, BOS row at `(26, 2)` =
6.25 MiB; 194 encoder keys (170 rot, 18 sparse_rot, 2 relin_level, relin, conj, dense<->sparse) and 200
decoder keys (incl. SPRU); bundle 8.03 GiB / 8.39 GiB; ciphertext pool 16/432; keygen measured
18.1-19.2 s per phase with 32 threads. Host peak RSS ~27 GB, cgroup memory well under 120 GiB.

### Repeatability (independent encryptions, same image)

`sixteen_tokens_dog_repeat` vs `sixteen_tokens_dog`: tokens, text and FP64 refs identical; the
per-step logits profiles differ only by encryption freshness/noise (A/B table in `serving_e2e.md`):
max KL 0.0385 vs 0.0370, max rel_l2 0.125 vs 0.123 (both at pos 3; top-1 correct); e.g. pos 0 KL
1.78e-5 vs 1.76e-5, pos 10 rel_l2 0.0725 vs 0.086, pos 13 KL 1.94e-10 vs 1.57e-10. `dog 1-token`
(third independent encryption of the dog image) gives token 64 (`a`), 1/1 vs FP64.

### Zero-vision ablation

`zero_vision_dog` encrypts zero rows and compares against the zero-rows FP64 greedy reference:
16/16 identical, EOS at 10, text `a small white bird is flying through the air ` — completely
different from the real dog caption above. The encryption/key-isolation path is unchanged (evaluator
checks all true), so the changed caption comes from the vision path, not a protocol mismatch.
`one_token_airplane` and `one_token_dog` both emit `a` as their first token (1/1 vs their own FP64).

`z_mass` is ~1.0010 at most steps (CutMax approximation); lower-mass steps (e.g. dog pos 2 0.506,
pos 9 0.942; cat pos 13 0.771) still had the correct CutMax argmax. The worst logits step across the
dog runs was pos 3 (KL 0.037-0.0385, rel_l2 0.123-0.125, top-1 correct); the cat run's worst
rel_l2 was 0.41 at pos 15 (top-1 correct); every step in every run had all 50257 logits and the
CutMax token equal to the logits argmax.

Reproduce:

```bash
# 1 token (airplane)
RUN_DIR=$W/runs/serving/e2e_1tok_$(date -u +%H%M%S) TOKENS=1 \
  IMAGE=$W/datasets/vitgpt2/calibration/coco_airplane_000000005477.jpg \
  CLIENT_WORK_DIR=/dev/shm/vitgpt2_client_1tok_$$ THREADS=32 \
  bash experiments/perseus_vit_gpt2/scripts/run_e2e.sh
# 16 tokens (dog)
RUN_DIR=$W/runs/serving/e2e_16tok_dog_$(date -u +%H%M%S) TOKENS=16 \
  IMAGE=$W/datasets/vitgpt2/test/coco_dog_000000052891.jpg \
  CLIENT_WORK_DIR=/dev/shm/vitgpt2_client_16tok_$$ THREADS=32 \
  bash experiments/perseus_vit_gpt2/scripts/run_e2e.sh
# 16 tokens (cat)
RUN_DIR=$W/runs/serving/e2e_16tok_cat_$(date -u +%H%M%S) TOKENS=16 \
  IMAGE=$W/datasets/vitgpt2/test/coco_cat_000000051008.jpg \
  CLIENT_WORK_DIR=/dev/shm/vitgpt2_client_cat_$$ THREADS=32 \
  bash experiments/perseus_vit_gpt2/scripts/run_e2e.sh
# zero-vision ablation (16 tokens, dog image path read for shape only; zeros encrypted and referenced)
RUN_DIR=$W/runs/serving/e2e_16tok_zerovision_$(date -u +%H%M%S) TOKENS=16 ZERO_VISION=1 \
  IMAGE=$W/datasets/vitgpt2/test/coco_dog_000000052891.jpg \
  CLIENT_WORK_DIR=/dev/shm/vitgpt2_client_zv_$$ THREADS=32 \
  bash experiments/perseus_vit_gpt2/scripts/run_e2e.sh
```

## Failure modes to check first

* **"plan not ready"** — wait for `build_plans.sh`; the encoder needs `xkv_metas.json`, the decoder
  needs `block_0_feedback_placement.json` and `capture_enc_out.npy`.
* **"plan chain mismatch"** — the encoder/decoder plans were captured on different chain presets;
  limb import requires one chain. Rebuild both with the same `CHAIN_PRESET` (the team uses `n32a4`).
* **"client plan contract ... server ..."** — client and evaluator built different session Configs
  (different plan files, or `--enc-graphs` passed to only one process); `run_e2e.sh` forwards the
  flag to both.
* **"encoder compiled xkv metadata differs from plan/xkv_metas.json"** — the encoder plan was
  recompiled with a different configs/plan state than the decoder capture used; re-capture the
  decoder with `--enc-plan` or restore the plan.
* **"decoder twin's cross-cache metadata differs from the encoder's xkv_metas"** — the decoder
  plan was not captured with the current encoder `xkv_metas`; re-capture the decoder.
* **"BOS frame at (level, deg) ... block 0 takes ..."** — manifest/compile mismatch (e.g. stale
  plan or wrong client config); check the `contract` printed in both logs.
* **"this session holds no secret"** in a log is the **expected** probe result; a "decrypt
  succeeded" or `has_secret=true` anywhere is a failure.
* **GPU busy** — list `nvidia-smi --query-compute-apps=pid,used_memory --format=csv`; coordinate;
  do not use `FORCE=1` while another agent's job is running.
