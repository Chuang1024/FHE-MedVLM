"""Isolated client for the ViT-GPT-2 encrypted pipeline (image -> encrypted text).

The client holds the CKKS secret; the evaluator never does.  Two sequential served sessions, one
client secret:

1. **encoder phase**: the user image is preprocessed with the public official transform
   (``weights.image_rows``), padded to the two 128-token pages the planned prefill encrypts
   (197 -> 256 rows) and packed exactly as ``VitPlannedPrefill.input_values``:
   ``blocked_slots(padded, Chunks(256, 32, bidir=True, keys=197), Blocks(Dims.gpt2(), 1024))``
   (4 chunk-pair slot vectors).  Each vector is encrypted at the encoder's compiled block-0 input
   metadata and sent in one ``run``; the evaluator returns only small metadata (the 432 xkv cache
   ciphertexts stay on the server, and are handed to the decoder session as limbs there).
2. **decoder phase**: the BOS row ``token_embedding(BOS, 0)`` is packed with ``pack_token_rows``
   and encrypted at block 0's compiled input metadata.  It is sent as the forced start of 16 fixed
   encrypted steps; the evaluator returns ``[logits_0, z_0, ..., logits_15, z_15]`` (logits frames
   are the packed 50257-token LM-head pair, z frames CutMax's packed output; no EOS stop server
   side).  The client decrypts each frame with ``decode_logits`` / ``decode_z`` (the shim ops only
   decrypt), reconstructs the tokens from z, truncates the text at the first EOS and computes
   metrics against the FP64 greedy reference (computed locally from the public weights and the
   image; optional).

Measures keygen, encryption, round-trip and decryption times and the bytes in each direction.
Never opens a ``perseus._pc.Session``, never sends the secret.  The client secret is cached in a
private file (mode 0600) for repeated runs; key bundles are generated per plan manifest and are
deleted after upload.

    python -m experiments.perseus_vit_gpt2.client --run-dir RUN --image IMG [--tokens 16]

See ``docs/SERVING.md`` and ``scripts/run_e2e.sh``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import types
from pathlib import Path

import numpy as np

EXPERIMENT_DIR = Path(__file__).resolve().parent
_REPO = EXPERIMENT_DIR.parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from . import generation, weights as W  # noqa: E402

Z_BOUND = 4.0                         # CutMax's z: a near one-hot (see perseus.serve.gpt2_decode)
EOS = W.EOS
ENC_PLAN_DEFAULT = os.path.join(W.WORK_DEFAULT, "plans", "vitgpt2_encoder")
DEC_PLAN_DEFAULT = os.path.join(W.WORK_DEFAULT, "plans", "vitgpt2_decoder")
SECRET_DIR_DEFAULT = os.path.join(W.WORK_DEFAULT, "private")
ENC_CONFIG_NAME = "encoder_configs.json"
DEC_CONFIG_NAME = "decoder_configs.json"


def _ensure_perseus():
    """Make Perseus' ``python/`` importable when it is not installed in the running interpreter."""
    try:
        import perseus  # noqa: F401
        return
    except ImportError:
        pass
    cands = []
    if os.environ.get("PERSEUS_PYTHON"):
        cands.append(Path(os.environ["PERSEUS_PYTHON"]))
    if os.environ.get("PERSEUS_DIR"):
        cands.append(Path(os.environ["PERSEUS_DIR"]) / "python")
    for base in (_REPO.parent, _REPO.parent.parent):
        cands.append(base / "perseus" / "python")
    for c in cands:
        if (c / "perseus" / "__init__.py").exists():
            if str(c) not in sys.path:
                sys.path.insert(0, str(c))
            return
    raise SystemExit("perseus is not importable: set PERSEUS_PYTHON=/path/to/perseus/python or use the venv")


# ── plan configs / contract (identical formulas to evaluator.py) ────────────────────────────────────────────────────

def enc_config(plan, graphs: bool = False):
    """The encoder session Config: ``perseus.examples.bert.planned.plan_config``, replicated without importing the
    prefill modules (whose env-bound constants must be read only after the encoder env is exported)."""
    _ensure_perseus()
    from perseus import config as pcfg
    from perseus._paths import resolve
    plan = Path(resolve(str(plan)))
    cfg = pcfg.preset("n32_gpt2_prefill")
    first = sorted(plan.glob("block_*_placement.json"))[:1]
    if first:
        env = (json.loads(first[0].read_text()).get("capture_env") or {}).get("env") or {}
        cfg = cfg.with_env({k: str(v) for k, v in env.items() if v is not None})
    cfg = pcfg.plan_runtime(str(plan), "n32", base=cfg)
    cfg["exec.use_graphs"] = bool(graphs)
    return cfg


def dec_config(plan, chain: str = "n32"):
    """The decoder session Config: ``plan_runtime`` over the ``n32_gpt2_decode`` preset (as ``generation.py``)."""
    _ensure_perseus()
    from perseus import config as pcfg
    from perseus._paths import resolve
    return pcfg.plan_runtime(resolve(str(plan)), chain, base=pcfg.preset(generation.DECODE_PRESET))


def chain_of(cfg) -> str:
    return str(cfg["chain.preset"] or "n32")


def resolve_configs_path(plan: str, explicit: str | None, kind: str, log=print) -> str:
    """The approximation configs of a plan: ``explicit`` > the plan's ``PLAN_CMD.txt`` ``configs=`` > our file."""
    if explicit:
        for cand in (explicit, str(Path(explicit).resolve())):
            if os.path.exists(cand):
                return cand
        raise SystemExit(f"--{kind}-configs {explicit}: no such file")
    cmd = os.path.join(str(plan), "PLAN_CMD.txt")
    if os.path.exists(cmd):
        for line in open(cmd, encoding="utf-8"):
            if line.startswith("configs="):
                raw = line[len("configs="):].split()[0]
                cands = [raw, os.path.join(str(_REPO), raw)]
                try:
                    from perseus._paths import resolve as _resolve
                    cands.append(_resolve(raw))
                except Exception:
                    pass
                for cand in cands:
                    if cand and os.path.exists(cand):
                        log(f"[cfg] {kind} configs from {plan}/PLAN_CMD.txt: {cand}")
                        return cand
                log(f"[cfg] WARNING: {plan}/PLAN_CMD.txt configs={raw} not found; falling back")
    ours = os.path.join(str(EXPERIMENT_DIR), "configs", f"{kind}_configs.json")
    if os.path.exists(ours):
        log(f"[cfg] {kind} configs: {ours}")
        return ours
    raise SystemExit(f"no {kind} configs: pass --{kind}-configs or build {ours}")


# ── public input packing ───────────────────────────────────────────────────────────────────────────────────────────

def pad_image_rows(rows, full: int = W.PAD_VISUAL) -> np.ndarray:
    """197 rows -> the 256 rows the planned prefill encrypts (two 128-token pages, copies of the last rows)."""
    rows = np.asarray(rows, dtype=np.float64)
    n = len(rows)
    if full is None:
        full = -(-n // 128) * 128
    if full < n:
        raise ValueError(f"pad target {full} < {n} rows")
    if full > n:
        rows = np.vstack([rows, rows[n - (full - n):]])
    return np.ascontiguousarray(rows)


def blocked_image_slots(rows, padded: np.ndarray | None = None):
    """The encoder block-0 input slot vectors, exactly ``VitPlannedPrefill.input_values``' packing.

    ``rows``: (197, 768); padded to 256; ``blocked_slots(padded, Chunks(256, 32, bidir=True, keys=197),
    Blocks(Dims.gpt2(), 1024))`` -> [4][1] slot vectors (32768 complex slots each), flattened in stage order.
    """
    _ensure_perseus()
    from perseus.impl.blocked import Blocks, blocked_slots
    from perseus.impl.layout import Dims
    from perseus.impl.prefill import Chunks
    rows = np.asarray(rows, dtype=np.float64)
    if rows.shape != (W.T_VISUAL, W.DIM):
        raise ValueError(f"image rows {rows.shape}, expected ({W.T_VISUAL}, {W.DIM})")
    padded = pad_image_rows(rows) if padded is None else np.asarray(padded, dtype=np.float64)
    d = Dims.gpt2()
    B = Blocks(d, 1024)
    if (B.t, B.K, B.nch) != (32, 1, 1024):
        raise ValueError(f"blocked geometry t={B.t} K={B.K} nch={B.nch}; expected t=32 K=1 nch=1024")
    ch = Chunks(len(padded), 32, bidir=True, keys=W.T_VISUAL)
    out = [v for row in blocked_slots(padded, ch, B) for v in row]
    if len(out) != ch.n_ct * B.K:
        raise ValueError(f"blocked_slots: {len(out)} vectors for {ch.n_ct} chunk pairs x {B.K} blocks")
    return out, padded


def bos_vector(dec_store=None):
    """The public forced-start row (BOS at position 0) as ``pack_token_rows`` packs it for block 0."""
    _ensure_perseus()
    from perseus.client import pack_token_rows
    from perseus.impl.layout import Dims
    store = dec_store if dec_store is not None else W.VitGpt2Store("decoder")
    row = np.asarray(W.token_embedding(store, W.BOS, 0), dtype=np.float64)
    d = Dims.gpt2()
    return pack_token_rows([row], d.N, d.hid, d.dim), row


# ── secret handling ────────────────────────────────────────────────────────────────────────────────────────────────

def load_or_create_secret(path: str, chain: str, log=print):
    """The client's CKKS secret, cached in a private file (mode 0600); never printed and never sent."""
    _ensure_perseus()
    from perseus.client import ClientSecret
    from perseus.serve import private_dir
    path = Path(path)
    private_dir(str(path.parent))
    if path.exists():
        raw = path.read_bytes()
        os.chmod(path, 0o600)                    # the cached secret is private even if the file predates us
        sec = ClientSecret.from_bytes(raw)
        log(f"[client] cached client secret {path} ({len(raw)} bytes, mode 0600)")
        return sec, False
    sec = ClientSecret.generate(chain=chain)
    raw = sec.to_bytes()
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(raw)
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
        os.chmod(path, 0o600)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    log(f"[client] generated client secret {path} (cached, mode 0600, {len(raw)} bytes)")
    return sec, True


# ── transport helpers ──────────────────────────────────────────────────────────────────────────────────────────────

def open_remote(addr: str, client, work_dir: str, timeout: float, log=print):
    """``perseus.client.Remote`` with a long connect timeout (the evaluator compiles before it listens)."""
    _ensure_perseus()
    from perseus import serve
    from perseus.client import Remote
    orig = serve.connect
    # Remote.__init__ calls serve.connect(addr) without a timeout: give it ours
    serve.connect = lambda a: orig(a, timeout=float(timeout))  # type: ignore[assignment]
    try:
        log(f"[client] connecting to {addr} (waiting up to {timeout:.0f}s for the evaluator)")
        return Remote(addr, client, work_dir, log=log)
    finally:
        serve.connect = orig


def check_manifest(man: dict, contract: str, phase: str) -> dict:
    """Check the server's key request is for our plan contract and the requested phase."""
    if "spec" not in man:
        raise RuntimeError("manifest without a key spec")
    spec = json.loads(man["spec"])
    if spec.get("contract") != contract:
        raise RuntimeError(f"server plan contract {spec.get('contract')}, client {contract}")
    if phase == "encode" and man.get("phase") not in (None, "encode"):
        raise RuntimeError(f"encoder phase served {man.get('phase')!r}")
    if phase == "decode" and man.get("phase") not in (None, "decode"):
        raise RuntimeError(f"decoder phase served {man.get('phase')!r}")
    if man.get("has_secret") not in (None, False) or man.get("fhe_has_secret") not in (None, False):
        raise RuntimeError(f"server reports a secret: {man.get('has_secret')!r}/{man.get('fhe_has_secret')!r}")
    return spec


def encoder_input_metas(man: dict, n_inputs: int) -> list[tuple[int, int]]:
    """The (level, deg) of each encoder block-0 input frame (stage order) from the manifest."""
    inp = man.get("input")
    if not isinstance(inp, dict):
        raise RuntimeError(f"encoder manifest input {type(inp).__name__}")
    metas = inp.get("metas")
    if metas is None and "level" in inp and "deg" in inp:
        metas = [[int(inp["level"]), int(inp["deg"])]] * n_inputs
    if not isinstance(metas, list) or len(metas) != n_inputs:
        raise RuntimeError(f"encoder input metas {metas!r} for {n_inputs} frames")
    out = []
    for m in metas:
        if len(m) != 2:
            raise RuntimeError(f"bad encoder input meta {m!r}")
        lv, dg = int(m[0]), int(m[1])
        if lv < 0 or dg < 1:
            raise RuntimeError(f"bad encoder input meta {(lv, dg)}")
        out.append((lv, dg))
    if inp.get("layout") not in (None, "blocked"):
        raise RuntimeError(f"encoder input layout {inp.get('layout')!r}, expected blocked")
    if inp.get("rows") not in (None, W.PAD_VISUAL):
        raise RuntimeError(f"encoder input rows {inp.get('rows')}, expected {W.PAD_VISUAL}")
    return out


def decoder_input_meta(man: dict) -> tuple[int, int]:
    """Block 0's compiled token-input (level, deg) for the client's BOS frame."""
    inp = man.get("input")
    if not isinstance(inp, dict) or "level" not in inp or "deg" not in inp:
        raise RuntimeError(f"decoder manifest input {inp!r}")
    lv, dg = int(inp["level"]), int(inp["deg"])
    if lv < 0 or dg < 1:
        raise RuntimeError(f"bad decoder input meta {(lv, dg)}")
    if inp.get("layout") not in (None, "token"):
        raise RuntimeError(f"decoder input layout {inp.get('layout')!r}, expected token")
    return lv, dg


# ── decrypt / text / reference ─────────────────────────────────────────────────────────────────────────────────────

def decrypt_frames(client, frames, n: int):
    """Decrypt ``[logits_0, z_0, ..., logits_{n-1}, z_{n-1}]`` -> [(logits, z, decrypt_s)], and wall time."""
    _ensure_perseus()
    from perseus.examples.gpt2.head import decode_logits, decode_z
    from perseus.impl.layout import Dims
    d = Dims.gpt2()
    shim = types.SimpleNamespace(ops=types.SimpleNamespace(decrypt_slots_complex=lambda f: client.decrypt(f)[0]),
                                 dims=d)
    if len(frames) != 2 * n:
        raise RuntimeError(f"{len(frames)} result frames for {n} steps (want {2 * n})")
    out, t_all = [], time.time()
    for j in range(n):
        t0 = time.time()
        lg = np.asarray(decode_logits(shim, [frames[2 * j]], W.VOCAB, d.N), dtype=np.float64)
        z = np.asarray(decode_z(shim, [frames[2 * j + 1]], W.VOCAB, d.N), dtype=np.float64)
        if lg.shape != (W.VOCAB,) or z.shape != (W.VOCAB,):
            raise RuntimeError(f"step {j}: decoded shapes logits {lg.shape} z {z.shape}, want ({W.VOCAB},)")
        out.append((lg, z, time.time() - t0))
    return out, time.time() - t_all


def load_tokenizer(path: str | None = None):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(path or W.snapshot()), local_files_only=True)


def text_of(tokenizer, tokens, eos: int = EOS):
    """Decode text truncated at the first EOS; also returns (eos_pos, tokens after EOS)."""
    toks = [int(t) for t in tokens]
    eos_pos = next((i for i, t in enumerate(toks) if t == int(eos)), None)
    keep = toks if eos_pos is None else toks[:eos_pos]
    after = [] if eos_pos is None else toks[eos_pos + 1:]
    try:
        text = tokenizer.decode(keep, skip_special_tokens=True)
    except Exception as e:                                   # pragma: no cover - defensive
        text = None
        print(f"[client] WARNING: tokenizer decode failed: {e}", flush=True)
    return text, eos_pos, after


def fp64_reference(rows, n: int, enc_store=None, dec_store=None, log=print):
    """The FP64 greedy reference (tokens, per-step logits) from the public weights and the client's image rows."""
    enc_store = enc_store if enc_store is not None else W.VitGpt2Store("encoder")
    dec_store = dec_store if dec_store is not None else W.VitGpt2Store("decoder")
    t0 = time.time()
    _, enc_out = W.encoder_ref(enc_store, np.asarray(rows, dtype=np.float64))
    t1 = time.time()
    toks, logits = generation.reference_steps(dec_store, enc_out, n)
    t2 = time.time()
    log(f"[client] FP64 reference: encoder {t1 - t0:.1f}s, {n} greedy steps {t2 - t1:.1f}s; tokens={toks}")
    return toks, logits, {"encode_ref_s": t1 - t0, "decode_ref_s": t2 - t1}


# ── per-step analysis ──────────────────────────────────────────────────────────────────────────────────────────────

def step_record(j: int, lg: np.ndarray, z: np.ndarray, decrypt_s: float, ref_lg=None, ref_toks=None):
    """One step: CutMax token, logits top1, z statistics, and FP64 logits metrics when available.

    ``ref_lg`` is the reference logits **array for this step** (``ref_logits[j]``); ``ref_toks`` is the full
    reference token list (indexed by ``j``)."""
    cm = int(np.argmax(z))
    am = int(np.argmax(lg))
    order = np.argsort(z)[::-1]
    z_mass = float(z[cm])
    off = np.delete(z, cm)
    r = {"pos": j, "token": cm, "fhe_argmax": am,
         "all_logits_50257": bool(lg.size == W.VOCAB and z.size == W.VOCAB),
         "logits_nonfinite": int((~np.isfinite(lg)).sum()), "z_nonfinite": int((~np.isfinite(z)).sum()),
         "cutmax_is_argmax": bool(cm == am),
         "fhe_argmax_is_top1": bool(am == int(np.argmax(lg))),
         "z_mass": z_mass, "z_off_sum": float(np.sum(off)),
         "z_off_max": float(np.max(np.abs(off))) if off.size else 0.0,
         "z_margin": float(z[order[0]] - (z[order[1]] if order.size > 1 else 0.0)),
         "logits_margin": float(lg[order[0]] - (lg[order[1]] if order.size > 1 else 0.0)),
         "decrypt_s": float(decrypt_s)}
    if ref_toks is not None and j < len(ref_toks):
        r["ref"] = int(ref_toks[j])
        r["hit"] = bool(cm == int(ref_toks[j]))
    if ref_lg is not None:
        m = generation.logits_metrics(lg, ref_lg)
        r["logits"] = m
        r["logits_metrics_ok"] = "top1" in m
        if r["logits_metrics_ok"]:
            r["hit_logits_argmax"] = bool(int(m["top1"]) == int(m["ref"]))
        else:                                   # record the mismatch (the result JSON is still written)
            print(f"[client] WARNING: step {j}: logits shape {np.shape(lg)} != FP64 reference "
                  f"{np.shape(ref_lg)}: {m}", flush=True)
            r["hit_logits_argmax"] = False
    return r


# ── main ──────────────────────────────────────────────────────────────────────────────────────────────────────────

def run_client(a, log=print) -> int:
    _ensure_perseus()
    from perseus._paths import resolve
    from perseus.client import Client, contract_hash
    from perseus.serve import private_dir
    from perseus.impl.layout import Dims

    t_start = time.time()
    work_dir = a.work_dir
    if not work_dir:
        work_dir = os.path.join(a.run_dir, "client") if a.run_dir else os.path.join(W.WORK_DEFAULT, "tmp",
                                                                                   f"vitgpt2_client_{os.getpid()}")
    private_dir(work_dir)
    enc_plan, dec_plan = resolve(a.enc_plan), resolve(a.dec_plan)
    if not os.path.isdir(enc_plan) or not os.path.isfile(os.path.join(enc_plan, "block_0_placement.json")):
        raise SystemExit(f"encoder plan not ready: {enc_plan} (need block_0_placement.json .. block_12)")
    if not os.path.isdir(dec_plan) or not os.path.isfile(os.path.join(dec_plan, "block_0_placement.json")):
        raise SystemExit(f"decoder plan not ready: {dec_plan}")
    enc_cfg, dec_cfg = enc_config(enc_plan, a.enc_graphs), dec_config(dec_plan)
    chain_e, chain_d = chain_of(enc_cfg), chain_of(dec_cfg)
    if chain_e != chain_d:
        raise SystemExit(f"plan chain mismatch: encoder {chain_e}, decoder {chain_d} (one chain/secret is required)")
    chain = chain_e
    contract_enc, contract_dec = contract_hash(enc_cfg), contract_hash(dec_cfg)
    enc_configs = resolve_configs_path(enc_plan, a.enc_configs, "encoder", log)
    dec_configs = resolve_configs_path(dec_plan, a.dec_configs, "decoder", log)

    # image -> public rows -> the 4 blocked slot vectors
    rows = W.image_rows(a.image)
    if rows.shape != (W.T_VISUAL, W.DIM):
        raise SystemExit(f"image rows {rows.shape}, expected ({W.T_VISUAL}, {W.DIM})")
    if getattr(a, "zero_vision", False):
        # zero-vision ablation: the encrypted input and the FP64 reference both see the zero rows, so any difference
        # from the real image's caption is the model's vision path, not a pipeline mismatch.
        rows = np.zeros_like(rows)
        log("[client] ZERO-VISION ablation: image rows replaced by zeros before encryption and before the FP64 "
            "reference (the image is read for shape/preprocess only)")
    vecs, padded = blocked_image_slots(rows)
    n_inputs = len(vecs)
    log(f"[client] image rows {rows.shape}; padded {padded.shape}; {n_inputs} blocked encoder input vectors of "
        f"{vecs[0].size} complex slots; chain {chain}")

    # secret (cached, private); one client for both phases
    secret_path = a.secret_file or os.path.join(SECRET_DIR_DEFAULT, f"serving_client_secret_{chain}.bin")
    sec, generated = load_or_create_secret(secret_path, chain, log)
    cl = Client(sec, chain=chain, complex=True)
    log(f"[client] ciphertext params_hash {cl.params_hash}; secret {'generated' if generated else 'cached'}; "
        f"secret file {secret_path}")

    # decoder weights (public): BOS row and FP64 reference
    dec_store = W.VitGpt2Store("decoder")
    enc_store = W.VitGpt2Store("encoder") if a.ref else None
    bos_v, bos_row = bos_vector(dec_store)
    d = Dims.gpt2()

    # ── phase 1: encoder ──
    remote1 = open_remote(a.addr_enc, cl, os.path.join(work_dir, "phase1"), a.connect_timeout, log)
    try:
        man1 = remote1.handshake(contract_enc, phase="encode", contract_version=1)
        check_manifest(man1, contract_enc, "encode")
        metas = encoder_input_metas(man1, n_inputs)
        log(f"[client] encoder manifest: inputs={n_inputs} at {sorted(set(metas))}; "
            f"stages={man1.get('n_stages')}; xkv states={man1.get('n_states')}")
        log(f"[client] encoder keygen: {len(json.loads(man1['spec']).get('keys', []))} switching keys, "
            f"{a.threads} threads ...")
        kg1 = remote1.provide_keys(threads=a.threads)
        log(f"[client] encoder keys ready: keygen {kg1.get('wall_s'):.1f}s, bundle "
            f"{((kg1.get('info') or {}).get('bytes') or 0) / 2**30:.2f} GiB, upload {kg1.get('send_s'):.1f}s, "
            f"server load {((kg1.get('ready') or {}).get('load_s'))}s")
        t0 = time.time()
        frames = [cl.encrypt(v, lv, dg, seeded=True) for v, (lv, dg) in zip(vecs, metas)]
        encrypt_s = time.time() - t0
        up_bytes = int(sum(len(f) for f in frames))
        log(f"[client] encrypted {len(frames)} image frames in {encrypt_s:.2f}s, {up_bytes / 2**20:.2f} MiB "
            f"(seeded); sending")
        t0 = time.time()
        h1, blobs1 = remote1.run(frames, phase="encode")
        roundtrip1_s = time.time() - t0
        down_bytes1 = int(sum(len(b) for b in blobs1))
        enc_sent, enc_recv = remote1.conn.sent, remote1.conn.received
        log(f"[client] encoder run: server run={h1.get('run_s')}s export={h1.get('export_s')}s; "
            f"roundtrip {roundtrip1_s:.1f}s; down {down_bytes1} B; states={h1.get('n_states')}")
    finally:
        remote1.close()
    if h1.get("n_states") != 432:
        raise RuntimeError(f"encoder handed {h1.get('n_states')} xkv states, expected 432")
    if h1.get("has_secret") is not False or h1.get("fhe_has_secret") is not False:
        raise RuntimeError(f"encoder reports a secret: {h1.get('has_secret')}/{h1.get('fhe_has_secret')}")

    # ── phase 2: decoder (same client secret) ──
    remote2 = open_remote(a.addr_dec, cl, os.path.join(work_dir, "phase2"), a.connect_timeout, log)
    try:
        man2 = remote2.handshake(contract_dec, phase="decode", tokens=a.tokens, contract_version=1)
        check_manifest(man2, contract_dec, "decode")
        lv, dg = decoder_input_meta(man2)
        log(f"[client] decoder manifest: BOS row at (level, deg)={(lv, dg)}; tokens={a.tokens}; "
            f"xkv states={man2.get('n_states')}")
        log(f"[client] decoder keygen: {len(json.loads(man2['spec']).get('keys', []))} switching keys, "
            f"{a.threads} threads ...")
        kg2 = remote2.provide_keys(threads=a.threads)
        log(f"[client] decoder keys ready: keygen {kg2.get('wall_s'):.1f}s, bundle "
            f"{((kg2.get('info') or {}).get('bytes') or 0) / 2**30:.2f} GiB, upload {kg2.get('send_s'):.1f}s, "
            f"server load {((kg2.get('ready') or {}).get('load_s'))}s")
        t0 = time.time()
        bos_frame = cl.encrypt(bos_v, lv, dg, seeded=True)
        encrypt_bos_s = time.time() - t0
        log(f"[client] encrypted BOS frame in {encrypt_bos_s:.2f}s, {len(bos_frame) / 2**20:.2f} MiB; sending")
        t0 = time.time()
        h2, frames2 = remote2.run([bos_frame], phase="decode", tokens=a.tokens)
        roundtrip2_s = time.time() - t0
        down_bytes2 = int(sum(len(b) for b in frames2))
        dec_sent, dec_recv = remote2.conn.sent, remote2.conn.received
        log(f"[client] decoder run: {len(frames2)} frames, {down_bytes2 / 2**20:.2f} MiB in {roundtrip2_s:.1f}s; "
            f"server fwd median {np.median(h2.get('fwd_s') or [0]):.2f}s, argmax median "
            f"{np.median(h2.get('argmax_s') or [0]):.2f}s")
    finally:
        remote2.close()
    if h2.get("has_secret") is not False or h2.get("fhe_has_secret") is not False:
        raise RuntimeError(f"decoder reports a secret: {h2.get('has_secret')}/{h2.get('fhe_has_secret')}")

    n = int(a.tokens)
    decoded, decrypt_s = decrypt_frames(cl, frames2, n)
    logits = [x[0] for x in decoded]
    zs = [x[1] for x in decoded]
    tokens = [int(np.argmax(z)) for z in zs]
    fhe_argmax = [int(np.argmax(lg)) for lg in logits]

    # text (truncate at the first EOS)
    tok = load_tokenizer(a.tokenizer)
    text, eos_pos, after_eos = text_of(tok, tokens)
    log(f"[client] tokens={tokens}")
    log(f"[client] text (truncated at first EOS, pos {eos_pos}): {text!r}")

    # FP64 reference and metrics
    ref_toks = ref_logits = None
    ref_times = {}
    if a.ref:
        ref_toks, ref_logits, ref_times = fp64_reference(rows, n, enc_store, dec_store, log)
    steps = [step_record(j, logits[j], zs[j], decoded[j][2],
                         ref_logits[j] if ref_logits is not None else None,
                         ref_toks if ref_toks is not None else None) for j in range(n)]
    comparison = generation.compare_tokens(tokens, ref_toks, eos=EOS) if ref_toks is not None else None
    ref_text = None
    if ref_toks is not None:
        ref_text, ref_eos_pos, _ = text_of(tok, ref_toks)
        log(f"[client] FP64 text: {ref_text!r}")
        if comparison is not None:
            log(f"[client] vs FP64: {comparison['agree']}/{comparison['n_compared']} tokens agree; "
                f"first_divergence {comparison['first_divergence']}; identical={comparison['identical']}")
    for s in steps:
        line = (f"[client]   pos {s['pos']}: token {s['token']} (logits argmax {s['fhe_argmax']}, "
                f"float {s.get('ref', '?')}) z_mass {s['z_mass']:.4f} z_off_max {s['z_off_max']:.2e} "
                f"decrypt {s['decrypt_s']:.2f}s")
        if "logits" in s:
            m = s["logits"]
            if "kl" in m:
                line += f" KL={m['kl']:.4g} rel_l2={m['rel_l2']:.3g} {'OK' if m['hit'] else 'MISS'}"
            else:
                line += f" logits metrics unavailable: {m}"
        log(line)

    # contract / sanity checks
    checks = {
        "encoder_no_secret": bool(h1.get("has_secret") is False and h1.get("fhe_has_secret") is False),
        "decoder_no_secret": bool(h2.get("has_secret") is False and h2.get("fhe_has_secret") is False),
        "xkv_states_432": bool(h1.get("n_states") == 432),
        "frame_count": bool(len(frames2) == 2 * n),
        "all_logits_50257": bool(all(s["all_logits_50257"] for s in steps)),
        "finite_logits_z": bool(all(s["logits_nonfinite"] == 0 and s["z_nonfinite"] == 0 for s in steps)),
        "logits_metrics_ok": bool(all(s.get("logits_metrics_ok", True) for s in steps)),
        "cutmax_is_argmax": bool(all(s["cutmax_is_argmax"] for s in steps)),
        "cutmax_eq_logits_argmax": bool(tokens == fhe_argmax),
    }
    if ref_toks is not None:
        checks["tokens_match_fp64"] = bool(comparison is not None and comparison["all"])
        checks["text_match_fp64"] = bool(text is not None and text == ref_text)
    hard = [k for k, v in checks.items() if not v and k not in ("tokens_match_fp64", "text_match_fp64")]
    if a.allow_mismatch:
        ok = not hard
    else:
        ok = not hard and all(checks.values())
    checks["pass"] = bool(ok)

    steps_json = [{k: v for k, v in s.items()} for s in steps]
    summary = {
        "mode": "e2e-two-process",
        "image_id": a.image_id or os.path.basename(str(a.image)),
        "zero_vision": bool(getattr(a, "zero_vision", False)),
        "reference_input": "zeros" if getattr(a, "zero_vision", False) else "image",
        "tokens_requested": n,
        "n_tokens": len(tokens),
        "tokens": tokens,
        "fhe_argmax_tokens": fhe_argmax,
        "eos": EOS,
        "text": text,
        "text_ids": tokens if eos_pos is None else tokens[:eos_pos],
        "eos_position": eos_pos,
        "tokens_after_eos": after_eos,
        "eos_stopped_server_side": False,
        "all_logits_50257": all(s["all_logits_50257"] for s in steps),
        "cutmax_is_argmax": all(s["cutmax_is_argmax"] for s in steps),
        "steps": steps_json,
        "ref_tokens": ref_toks,
        "ref_text": ref_text,
        "comparison": comparison,
        "timings": {
            "keygen_enc_s": kg1.get("wall_s"), "keygen_dec_s": kg2.get("wall_s"),
            "keygen_enc_total_s": (kg1.get("wall_s") or 0) + (kg1.get("send_s") or 0)
                                  + ((kg1.get("ready") or {}).get("load_s") or 0),
            "keygen_dec_total_s": (kg2.get("wall_s") or 0) + (kg2.get("send_s") or 0)
                                  + ((kg2.get("ready") or {}).get("load_s") or 0),
            "encrypt_image_s": encrypt_s, "encrypt_bos_s": encrypt_bos_s,
            "roundtrip_enc_s": roundtrip1_s, "roundtrip_dec_s": roundtrip2_s,
            "decrypt_total_s": decrypt_s,
            "decrypt_median_s": float(np.median([s["decrypt_s"] for s in steps])),
            "reference_s": ref_times,
            "wall_s": time.time() - t_start,
        },
        "bytes": {
            "image_frames": up_bytes, "bos_frame": len(bos_frame),
            "enc_result_frames": down_bytes1, "dec_result_frames": down_bytes2,
            "phase1_wire_sent": enc_sent, "phase1_wire_received": enc_recv,
            "phase2_wire_sent": dec_sent, "phase2_wire_received": dec_recv,
        },
        "keygen": {
            "enc": {k: kg1.get(k) for k in ("wall_s", "send_s", "keys")},
            "dec": {k: kg2.get(k) for k in ("wall_s", "send_s", "keys")},
            "bundle_bytes_enc": (kg1.get("info") or {}).get("bytes"),
            "bundle_bytes_dec": (kg2.get("info") or {}).get("bytes"),
        },
        "server_enc": {k: v for k, v in h1.items() if k not in ("xkv_metas", "limb_levels")},
        "server_dec": {k: v for k, v in h2.items()},
        "checks": checks,
        "plans": {"encoder": enc_plan, "decoder": dec_plan},
        "configs": {"encoder": enc_configs, "decoder": dec_configs},
        "chain": {"preset": chain, "params_hash": cl.params_hash},
        "secret": {"cached": not generated, "mode": oct(os.stat(secret_path).st_mode & 0o777)},  # no path/bytes
    }
    log(f"[client] SUMMARY tokens={len(tokens)} text={text!r} pass={ok} "
        f"checks={ {k: v for k, v in checks.items() if k != 'pass'} }")
    if a.out:
        p = os.path.abspath(a.out)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=1, default=float)
        log(f"[client] wrote {p}")
    return 0 if ok else 1


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", required=True, help="the user's image (read only by this client process)")
    ap.add_argument("--image-id", default=None, help="label for the JSON summary (default: the image basename)")
    ap.add_argument("--run-dir", default=None, help="run directory: default addresses/work dir/out under it")
    ap.add_argument("--enc-plan", default=ENC_PLAN_DEFAULT)
    ap.add_argument("--dec-plan", default=DEC_PLAN_DEFAULT)
    ap.add_argument("--enc-configs", default=None, help="override the encoder approximation configs JSON")
    ap.add_argument("--dec-configs", default=None, help="override the decoder approximation configs JSON")
    ap.add_argument("--addr-enc", default=None, help="encoder phase address (Unix path or host:port)")
    ap.add_argument("--addr-dec", default=None, help="decoder phase address (Unix path or host:port)")
    ap.add_argument("--tokens", type=int, default=W.MAX_NEW, help="fixed decoder steps (1..16; default 16)")
    ap.add_argument("--threads", type=int, default=32, help="client keygen threads")
    ap.add_argument("--secret-file", default=None,
                    help=f"cached client secret (private, mode 0600; default {SECRET_DIR_DEFAULT}/serving_client_secret_<chain>.bin)")
    ap.add_argument("--work-dir", default=None, help="client work dir (key bundle staging; private)")
    ap.add_argument("--out", default=None, help="sanitized JSON summary path")
    ap.add_argument("--tokenizer", default=None, help="tokenizer dir (default: the official model dir)")
    ap.add_argument("--ref", dest="ref", action="store_true", default=True, help="compute the FP64 reference locally")
    ap.add_argument("--no-ref", dest="ref", action="store_false", help="skip the FP64 reference/metrics")
    ap.add_argument("--allow-mismatch", action="store_true",
                    help="report token/logit mismatches without failing the contract checks")
    ap.add_argument("--enc-graphs", action="store_true", help="encode with CUDA-graph replay (must match the evaluator)")
    ap.add_argument("--zero-vision", action="store_true",
                    help="ablation: replace the image rows with zeros before encryption and before the FP64 reference "
                         "(the image is still read for shape/preprocess only)")
    ap.add_argument("--connect-timeout", type=float, default=7200.0,
                    help="seconds to wait for an evaluator socket (it compiles before listening)")
    return ap


def finish_args(ap, a):
    """Validate and default the addresses / work dir / output under ``--run-dir``."""
    if not (1 <= a.tokens <= W.MAX_NEW):
        ap.error(f"--tokens {a.tokens}: must be 1..{W.MAX_NEW}")
    if a.run_dir:
        a.run_dir = os.path.abspath(a.run_dir)
        a.addr_enc = a.addr_enc or os.path.join(a.run_dir, "e.sock")
        a.addr_dec = a.addr_dec or os.path.join(a.run_dir, "d.sock")
        a.work_dir = a.work_dir or os.path.join(a.run_dir, "client")
        a.out = a.out or os.path.join(a.run_dir, "client_result.json")
    if not a.addr_enc or not a.addr_dec:
        ap.error("pass --run-dir or both --addr-enc and --addr-dec")
    return a


def main(argv=None):
    ap = build_parser()
    a = finish_args(ap, ap.parse_args(argv))
    log = lambda *x: print(*x, flush=True)      # unbuffered progress in the client log
    try:
        return run_client(a, log=log)
    except Exception as e:
        print(f"[client] ERROR: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
        raise


if __name__ == "__main__":
    sys.exit(main())
