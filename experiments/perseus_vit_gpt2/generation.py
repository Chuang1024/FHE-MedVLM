"""ViT-GPT2 generation: 16 fixed encrypted steps, full 50257-token vocabulary, no server-side EOS stop.

Two paths share the same model and checks:

* **fake / plaintext cross caches** (``generate_fake``): the CPU twin (``perseus.impl.fakecap``) fills the
  cross-attention caches from the float encoder output (``VitGpt2Decoder.fill_plain``) or from an encoder's
  decrypted xkv vectors (``adopt_values``), then runs ``Gpt2Model.generate(prompt_rows(), 16, stop=None)``:
  per step the full LM head (two 32768 tiles, one paired complex tile), CutMax on the packed pair and the
  encrypted feedback embed (``z`` through the tied embedding + the next position's wpe row).
* **planned / imported encrypted cross caches** (``run_planned``): the upstream GPT-2 generation driver
  (``examples/gpt2/run_generate.GenerateRun`` + ``GenRecorder``) records and compiles the decoder blocks,
  CutMax and feedback stage, then the encoder plan's cross-cache limbs are imported into the decoder's
  session (``import_cts``; same chain/primes as the encoder, as ``run_asr``) or plaintext cross caches are
  encrypted into the session (``cross_cts``).  ``fixed_cache_keys`` makes the cross caches fixed states:
  given once with ``give_kv`` and read by every token, never part of the growing self-attention caches.

The official rules: decoder start = BOS = EOS = ``<|endoftext|>`` = 50256, full vocabulary, no allowed-token
slicing.  ``max_new`` is the model config's 16; the server loop always runs all 16 steps (``stop=None`` /
no ``eot`` break) so a generated EOS is fed back and the remaining steps continue, exactly like the fixed
plan; the client can stop when it sees EOS.  The FP64 reference is computed the same way
(``weights.greedy(..., stop_at_eos=False)``).
"""
from __future__ import annotations

import json
import os
import time

import numpy as np

from . import weights as W

N_STEPS = W.MAX_NEW                       # 16 fixed generation steps (the official config's max_new)
DECODE_PRESET = "n32_gpt2_decode"
XKV_METAS = "xkv_metas.json"              # the encoder plan's handed cross-cache (level, deg) list
_ENV0 = dict(os.environ)                  # launch env: the encoder child starts from it, not the decoder's switches


def _save_npz(path, arrays, log=print):
    """Dump debug logits (``lg_<pos>`` / ``ref_<pos>``) as a compressed ``.npz``; creates the parent directory."""
    p = os.path.abspath(str(path))
    os.makedirs(os.path.dirname(p), exist_ok=True)
    np.savez_compressed(p, **arrays)
    log(f"[gen] debug logits -> {p} ({len(arrays)} arrays)")
    return p


# ── float64 reference (full vocabulary, no EOS early stop) ──────────────────────────────────────────────────────────

def reference_steps(store, enc_out, n_tokens=N_STEPS):
    """FP64 greedy tokens and the per-step full-vocabulary logits from the public BOS prompt.

    ``tokens`` is what ``weights.greedy(store, enc_out, n_tokens, stop_at_eos=False)`` returns; each step
    appends its argmax even when it is EOS, so the fixed 16-step loop is comparable token for token.
    """
    toks = list(W.Generation.start)
    out, logits = [], []
    for _ in range(n_tokens):
        lg = np.asarray(W.decoder_ref(store, enc_out, toks)[-1], dtype=np.float64)
        tok = int(np.argmax(lg))
        out.append(tok)
        logits.append(lg)
        toks.append(tok)
    return out, logits


def greedy_tokens(store, enc_out, n_tokens=N_STEPS):
    """The official float64 greedy sequence for n fixed steps (no EOS early stop)."""
    return W.greedy(store, enc_out, max_new=n_tokens, stop_at_eos=False)


# ── per-step metrics (full 50257 logits vs the FP64 reference) ──────────────────────────────────────────────────────

def _softmax(x):
    x = np.asarray(x, dtype=np.float64)
    x = x - x.max()
    e = np.exp(x)
    return e / e.sum()


def _topk(v, k=5):
    idx = np.argsort(np.asarray(v, dtype=np.float64))[::-1][:k]
    return [[int(i), float(v[int(i)])] for i in idx]


def logits_metrics(lg, ref_lg):
    """Compare the decrypted 50257 logits with the FP64 reference logits at one position."""
    lg = np.asarray(lg, dtype=np.float64)
    ref = np.asarray(ref_lg, dtype=np.float64)
    if lg.shape != ref.shape:
        return {"shape_mismatch": [list(lg.shape), list(ref.shape)]}
    top1, rtop = int(np.argmax(lg)), int(np.argmax(ref))
    finite = int(np.isfinite(lg).sum())
    p, q = _softmax(ref), _softmax(lg)
    kl = float(np.sum(p * (np.log(np.maximum(p, 1e-300)) - np.log(np.maximum(q, 1e-300)))))
    den = float(np.linalg.norm(ref))
    return {"top1": top1, "ref": rtop, "hit": top1 == rtop,
            "ref_rank": int((lg > lg[rtop]).sum()),
            "top5": _topk(lg), "ref_top5": _topk(ref),
            "kl": kl, "max_abs": float(np.abs(lg - ref).max()),
            "rel_l2": float(np.linalg.norm(lg - ref) / den) if den > 0 else float("nan"),
            "nonfinite": int(lg.size - finite), "logits_len": int(lg.size)}


def compare_tokens(out, ref, eos=None):
    """Token-level agreement of a generated sequence against the FP64 greedy reference."""
    out, ref = [int(t) for t in out], [int(t) for t in ref]
    n = min(len(out), len(ref))
    first = next((i for i in range(n) if out[i] != ref[i]), None)
    return {"n_generated": len(out), "n_ref": len(ref), "n_compared": n,
            "agree": int(sum(out[i] == ref[i] for i in range(n))),
            "identical": out[:n] == ref[:n], "first_divergence": first,
            "first_token_match": bool(n and out[0] == ref[0]),
            "all": len(out) == len(ref) and out == ref,
            "eos": eos, "eos_positions": [i for i, t in enumerate(out) if t == eos] if eos is not None else []}


def _step_record(rec, j, ref_toks, ref_logits, model):
    """The JSON-safe per-step record of one generated token (CutMax + logits + reference metrics)."""
    lg = np.asarray(rec["logits"], dtype=np.float64)
    cm, am = int(rec["cutmax"]), int(rec["fhe_argmax"])
    r = {"pos": int(rec["pos"]), "token": model.token_of(cm), "fhe_argmax_token": model.token_of(am),
         "cutmax": cm, "fhe_argmax": am, "logits_len": int(lg.size),
         "all_logits_50257": bool(lg.size == W.VOCAB),
         "z_mass": float(rec["z_mass"]), "z_off_sum": float(rec["z_off_sum"]),
         "z_off_max": float(rec["z_off_max"]),
         "cutmax_is_argmax": bool(cm == am),
         "fhe_argmax_is_top1": bool(am == int(np.argmax(lg)))}
    if "step_s" in rec:
        r["step_s"] = float(rec["step_s"])
    if ref_toks is not None and j < len(ref_toks):
        r["ref"] = int(ref_toks[j])
        r["hit"] = bool(r["token"] == int(ref_toks[j]))
        r["token_match"] = r["hit"]
    if ref_logits is not None and j < len(ref_logits):
        r["logits"] = logits_metrics(lg, ref_logits[j])
    return r


# ── fake / plaintext cross-cache generation ────────────────────────────────────────────────────────────────────────

def generate_fake(model, *, enc_out=None, vecs=None, ref_enc_out=None, n=W.T_VISUAL, n_tokens=N_STEPS, ref=True,
                  keep_logits=False, logits_out=None, log=print):
    """The CPU/fake path: plaintext cross caches + 16 fixed steps of the encrypted algorithm's twin.

    ``enc_out``: float encoder output (197, 768) -> ``model.fill_plain``; ``vecs``: an encoder's decrypted
    cache states in ``cache_cts`` order (432, N) -> ``model.adopt_values``.  ``ref_enc_out`` (default
    ``enc_out``) gives the FP64 reference when the caches came from ``vecs``; ``ref=False`` skips the
    comparison (``vecs`` alone cannot give the float greedy sequence without the encoder output).
    """
    ref_src = ref_enc_out if ref_enc_out is not None else enc_out
    if vecs is not None:
        model.adopt_values(vecs, n=n)
        src = f"encoder xkv vectors (adopt_values, {len(vecs)} states)"
    elif enc_out is not None:
        model.fill_plain(enc_out)
        src = "float encoder output (fill_plain)"
    else:
        raise ValueError("generate_fake: enc_out or vecs is required")
    ref_toks = ref_logits = None
    if ref and ref_src is not None:
        ref_toks, ref_logits = reference_steps(model.store, ref_src, n_tokens)
        ref_toks_w = greedy_tokens(model.store, ref_src, n_tokens)
        if ref_toks_w != ref_toks:
            raise RuntimeError(f"reference mismatch: weights.greedy {ref_toks_w} vs reference_steps {ref_toks}")
    P = len(model.gen.start)
    t0 = time.time()
    log(f"[gen:fake] cross caches from {src}; prompt {model.gen.start}, {n_tokens} fixed steps, "
        f"vocab {model.vocab}, EOS {model.gen.eot} not stopped")

    def on_step(rec):
        j = int(rec["pos"]) - (P - 1)
        tok = model.token_of(int(rec["cutmax"]))
        line = (f"[gen:fake] pos {rec['pos']}: token {tok} (logits argmax {model.token_of(int(rec['fhe_argmax']))}, "
                f"float {ref_toks[j] if ref_toks is not None and j < len(ref_toks) else '?'}) "
                f"z_mass {rec['z_mass']:.4f} z_off_max {rec['z_off_max']:.3e} logits {len(rec['logits'])}")
        if ref_logits is not None and j < len(ref_logits):
            m = logits_metrics(rec["logits"], ref_logits[j])
            line += f" KL={m['kl']:.4g} rel_l2={m['rel_l2']:.3g} {'OK' if m['hit'] else 'MISS'}"
        log(line)

    recs = model.generate(model.prompt_rows(), n_tokens, gt_logits=ref_logits, on_step=on_step, stop=None)
    out = [model.token_of(int(r["cutmax"])) for r in recs]
    steps = [_step_record(r, j, ref_toks, ref_logits, model) for j, r in enumerate(recs)]
    if logits_out:
        arrays = {f"lg_{j}": np.asarray(r["logits"], dtype=np.float64) for j, r in enumerate(recs)}
        arrays["tokens"] = np.asarray(out, dtype=np.int64)
        if ref_logits is not None:
            arrays.update({f"ref_{j}": np.asarray(lg, dtype=np.float64) for j, lg in enumerate(ref_logits)})
        _save_npz(logits_out, arrays, log)
    if not keep_logits:
        for r in recs:
            r.pop("logits", None)
    summary = {"mode": "fake", "cross_cache_source": src, "n_tokens": n_tokens,
               "prompt": list(model.gen.start), "eos": model.gen.eot,
               "vocab": int(model.vocab), "tokens": out,
               "fhe_argmax_tokens": [model.token_of(int(r["fhe_argmax"])) for r in recs],
               "all_logits_50257": all(s["all_logits_50257"] for s in steps),
               "cutmax_is_argmax": all(s["cutmax_is_argmax"] for s in steps),
               "eos_stopped": False, "steps": steps}
    if ref_toks is not None:
        summary["ref_tokens"] = ref_toks
        summary["comparison"] = compare_tokens(out, ref_toks, eos=model.gen.eot)
        summary["all_ref_logits_match"] = all(s.get("logits", {}).get("hit", False) for s in steps)
    verdict = ("no-ref" if ref_toks is None else "IDENTICAL" if out == ref_toks else "DIFFER")
    log(f"[gen:fake] tokens={out} " + (f"ref={ref_toks} " if ref_toks is not None else "")
        + f"{verdict} wall {time.time() - t0:.1f}s")
    return summary


# ── planned generation: cross-cache import / encryption, GenerateRun, 16 fixed steps ───────────────────────────────

def teacher_rows(model, tokens):
    """The client's rows of the forced start then ``tokens``, one per position (BOS at position 0)."""
    return [W.token_embedding(model.store, tok, p) for p, tok in enumerate(list(model.gen.start) + list(tokens))]


def _padded_teacher_rows(model, n_tokens):
    """Prompt + n_tokens placeholder rows (the twin records op streams; the values only feed its plaintexts)."""
    return teacher_rows(model, [model.gen.eot] * n_tokens)


def client_secret():
    """The client's secret (``ClientSecret.to_bytes()``): the encoder and decoder sessions derive their keys
    from it, so the encoder's cache ciphertexts are the decoder's (one client, one key)."""
    from perseus import _pc
    return _pc.ClientSecret.generate(chain=os.environ.get("CHAIN_PRESET") or "n32").to_bytes()


def cross_metas(enc_plan):
    """``[(level, deg)]`` the encoder plan hands the cross-cache states at (its ``xkv_metas.json``); None
    without an encoder plan."""
    from perseus._paths import resolve
    if not enc_plan:
        return None
    path = os.path.join(resolve(enc_plan), XKV_METAS)
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path}: compile the encoder plan first (its xkv_metas.json is written at "
                                f"compile time)")
    with open(path) as f:
        return [tuple(m) for m in json.load(f)]


def capture_decoder(model, rows, capture_dir, capture_pos=0, structure_only=False, argmax=True, log=print,
                    extra=None, logits_out=None):
    """The decoder's plan capture: positions 0 .. ``capture_pos`` teacher-forced on ``rows`` (``run_decode`` runs
    the blocks, the tail and, with ``argmax``, CutMax at each; the stages are recorded at ``capture_pos``),
    writing ``block_<b>/graph.json`` (0..n_layers-1, tail n_layers, CutMax n_layers+1) plus the capture
    contract and rotation steps.

    The twin's cross caches must already be filled; the self-attention caches are built by the positions run.
    ``FHE_GRAPH_CAPTURE_TOKEN`` is set to ``capture_pos`` so earlier positions do not write graphs.  The
    graph dir holds only public material (configs, structure, magnitudes; no secrets or image pixels).
    Returns ``run_decode``'s per-position records; with ``logits_out`` their logits are dumped as ``lg_<pos>``.
    """
    from perseus.impl.magtape import save_rot_steps
    if capture_pos >= len(rows):
        raise ValueError(f"position {capture_pos}: the rows hold {len(rows)} positions")
    probe = model.encode_input(rows[0])
    b0_meta = (int(probe.level), int(probe.noise_deg))
    os.makedirs(capture_dir, exist_ok=True)
    old_dir, old_tok = os.environ.get("FHE_GRAPH_DIR"), os.environ.get("FHE_GRAPH_CAPTURE_TOKEN")
    os.environ["FHE_GRAPH_DIR"] = str(capture_dir)
    os.environ["FHE_GRAPH_CAPTURE_TOKEN"] = str(int(capture_pos))
    try:
        model.set_capture(capture_dir)
        save_rot_steps(capture_dir, model.inf.fhe.loaded_rot_steps)
        if structure_only:
            model.inf.fhe.magnitude_suppressed = True
        t0 = time.time()
        results = model.run_decode(rows[:capture_pos + 1], argmax=argmax)
    finally:
        if old_dir is None:
            os.environ.pop("FHE_GRAPH_DIR", None)
        else:
            os.environ["FHE_GRAPH_DIR"] = old_dir
        if old_tok is None:
            os.environ.pop("FHE_GRAPH_CAPTURE_TOKEN", None)
        else:
            os.environ["FHE_GRAPH_CAPTURE_TOKEN"] = old_tok
        model.graph_dir = None
    if logits_out:
        arrays = {f"lg_{r['pos']}": np.asarray(r["logits"], dtype=np.float64) for r in results}
        if argmax:
            arrays.update({f"z_{r['pos']}": np.asarray([r["cutmax"], r.get("z_mass", np.nan),
                                                        r["top1"]], dtype=np.float64) for r in results})
        _save_npz(logits_out, arrays, log)
    # confirm block 0's input metadata from the captured graph (the first external ciphertext read is the
    # token row; the cross caches are the fixed anon inputs that follow) against the twin's entry metadata
    b0_graph = os.path.join(str(capture_dir), "block_0", "graph.json")
    ext, seen_ext = [], set()
    if os.path.exists(b0_graph):
        with open(b0_graph) as f:
            nodes = json.load(f)["nodes"]
        produced = {n["output"] for n in nodes}
        for n in nodes:
            for x, lv in zip(n["inputs"], n.get("input_levels", [])):
                if (x not in produced and x not in seen_ext and not x.startswith("pt_")
                        and not x.startswith(("const(", "rot(", "hint_lev(", "lvl_cap("))):
                    seen_ext.add(x)
                    ext.append((x, int(lv)))
    if extra is not None:
        extra["block0_input_meta"] = list(b0_meta)
        extra["block0_external_inputs"] = len(ext)
        extra["block0_first_external"] = list(ext[0]) if ext else None
        if ext and ext[0][1] != b0_meta[0]:
            raise RuntimeError(f"capture: block 0's first external input is at level {ext[0][1]}, but the twin's "
                               f"entry metadata is {b0_meta}")
        with open(os.path.join(str(capture_dir), "capture_manifest.json"), "w") as f:
            json.dump(extra, f, indent=1, default=float)
    last = model.n_layers + 1 if argmax else model.n_layers
    log(f"[gen] captured position {capture_pos} into {capture_dir} in {time.time() - t0:.0f}s "
        f"(blocks 0..{model.n_layers - 1}, tail {model.n_layers}"
        + (f", CutMax {model.n_layers + 1}" if argmax else ", no CutMax") + f"; structure_only={structure_only}; "
        f"block0 input meta {b0_meta}, {len(ext)} external inputs, first {ext[0] if ext else None})")
    return results


def _export_child(plan, files, device, work_dir, secret):
    from .encoder_runner import export_caches
    return export_caches(plan, files, device=device, log=lambda m: print(m, flush=True), work_dir=work_dir,
                         secret=secret)


def encoder_caches(plan, files, device=None, work_dir=None, secret=None):
    """The encrypted encoder's cross caches of ``files`` from a spawned process (its env and session apart
    from the decoder's): ``{file: [limbs]}``, each state as the plan hands it (``XKV_METAS``)."""
    import multiprocessing as mp
    cur = dict(os.environ)
    os.environ.clear()
    os.environ.update(_ENV0)          # the child inherits the launch env, not the decoder's switches
    try:
        with mp.get_context("spawn").Pool(1) as pool:
            return pool.apply(_export_child, (plan, list(files), device, work_dir, secret))
    finally:
        os.environ.clear()
        os.environ.update(cur)


def import_cts(run, model, b, limbs):
    """Block b's cross caches imported into the decoder's session from the encoder's limbs,
    ``{cache key: Ct}`` (same chain: the limbs are residues of the same primes)."""
    from perseus import _pc
    top = _pc.chain_limbs(run.cfg["chain.preset"]) - 1
    cts, keys = model.xkv[b].cts(f"impl.b{b}.x")
    if len(limbs) != len(cts):
        raise ValueError(f"block {b}: {len(limbs)} handed cache states, {len(cts)} expected")
    out = {}
    for c, k, x in zip(cts, keys, limbs):
        ct = run.fhe.encrypt(np.zeros(model.rt.dims.N, dtype=np.complex128), top - int(x["level"]),
                             int(x["noise_level"]))
        run.fhe.import_limbs(ct, np.asarray(x["c0"]).astype(np.uint64), np.asarray(x["c1"]).astype(np.uint64),
                             float(x["noise_factor"]), int(x["noise_level"]))
        if (int(ct.level), int(ct.deg)) != (int(c.level), int(c.noise_deg)):
            raise RuntimeError(f"block {b} {k}: the encoder hands it at ({ct.level}, {ct.deg}), the decoder "
                               f"reads it at ({c.level}, {c.noise_deg}): re-capture the decoder with --enc-plan")
        out[k] = ct
    return out


def cross_cts(run, model, b, vecs=None):
    """Block b's cross-cache states on the device, ``{cache key: Ct}``: ``vecs`` (one image's cache values in
    ``cache_cts`` order; default the twin's own) encrypted at the twin's ``(level, deg)`` (public values: the
    plaintext cross-cache planned mode, no encrypted encoder hand-off)."""
    cts, keys = model.xkv[b].cts(f"impl.b{b}.x")
    if vecs is not None and len(vecs) != len(cts):
        raise ValueError(f"block {b}: {len(vecs)} cache values, {len(cts)} expected")
    vecs = [c.vec for c in cts] if vecs is None else vecs
    return {k: run.fhe.encrypt(np.asarray(v, dtype=np.complex128), int(c.level), int(c.noise_deg))
            for c, k, v in zip(cts, keys, vecs)}


def planned_run(model, plan, rows, work, *, log=print, debug=False, secret=None, pt_rows=28, stc_cache=8,
                compile_only=False, cfg=None):
    """Record + compile the decoder plan on the CPU twin (``GenerateRun``/``GenRecorder``: the blocks, the
    tail, CutMax, the feedback stage and block 0's fed-back variant), then set the planned session up.

    Returns the run; with ``compile_only`` only the recording and compilation happen (no device session).
    The twin's cross caches must be filled before this call (they are fixed inputs of the recorded streams).
    """
    from perseus import _pc, config as pcfg
    from perseus._paths import resolve
    from perseus.examples.gpt2.run_generate import GenRecorder, GenerateRun

    class VitGpt2GenerateRun(GenerateRun):
        """``GenerateRun`` with block 0's input encrypted at the compiled program's ``(level, deg)``
        metadata (the fed-back token's entry), as ``run_asr``."""

        def input_ct(self, t, rows_, p):
            inp = p.inputs[0]
            lv, dg = int(inp[1]), int(inp[2])
            d = self.rec.model.rt.dims
            v = np.zeros(d.N)
            v[np.arange(d.dim) * d.t] = np.asarray(rows_[t], dtype=np.float64)[:d.dim]
            return self.fhe.encrypt(v, lv, dg)

    if cfg is None:
        cfg = pcfg.plan_runtime(plan, "n32", base=pcfg.preset(DECODE_PRESET))
    keys = _pc.KeySource.generate([], conj=True, layout="packed", secret=secret)
    n_fixed = sum(len(model.fixed_cache_keys(b)) for b in range(model.n_layers))
    run = VitGpt2GenerateRun(GenRecorder(model, model.n_layers), resolve(plan), cfg, keys, work_dir=work,
                             pt_rows=pt_rows, stc_cache=stc_cache, pool=16 + n_fixed, log=log,
                             dyn_rot=[1] + [-i for i in range(model.rt.dims.t)])
    run.debug = debug
    t0 = time.time()
    run.prepare(rows, argmax=True)
    log(f"[gen] decoder compiled {len(run.progs)} programs in {time.time() - t0:.1f}s; refreshes: feedback stage "
        f"{run.progs[run.labels[model.n_layers + 2]].n_bootstraps}, block_0_feedback "
        f"{run.progs[run.FB_VARIANT].n_bootstraps} (block_0 {run.progs[run.labels[0]].n_bootstraps}), "
        f"fixed cross states {n_fixed}")
    if compile_only:
        return run
    run.setup(rows, argmax=True)
    return run


def transcribe(run, model, dmodel, rows, n_new=N_STEPS, ref=None, ref_logits=None, check=None, log=print,
               keep_logits=False):
    """The decoder's fixed-step planned generation on a run whose cross caches have been given.

    Runs the forced start's rows, then per token the full LM head (logits decrypted for the check), CutMax's
    encrypted argmax z and the encrypted feedback embed, until ``n_new`` tokens forever: **no EOS break**
    (a generated EOS is fed back like any token; the client may stop).  Returns ``{"tokens", "steps",
    "server_s"}``; ``check(pos, logits, out)`` is a debug hook.
    """
    gen, P = model.gen, len(model.gen.start)
    for p in range(P - 1):
        run.token(p, rows, argmax=True)
    run.fhe.device_sync()
    ts = time.time()
    reg, _ = run.token(P - 1, rows, argmax=True)
    out, steps, server = [], [], []
    for j in range(n_new):
        pos = P - 1 + j
        run.fhe.device_sync()
        fwd = time.time() - ts
        lg = np.asarray(dmodel.logits([run.ct(reg)]), dtype=np.float64)
        ta = time.time()
        z = run.argmax(pos)
        run.fhe.device_sync()
        server.append(fwd + time.time() - ta)
        zdec = np.asarray(dmodel.decode_z([run.ct(z)]), dtype=np.float64)
        cm, am = int(np.argmax(zdec)), int(np.argmax(lg))
        tok = model.token_of(cm)
        if check is not None:
            check(pos, lg, out)
        rec = {"pos": pos, "cutmax": cm, "fhe_argmax": am, "token": tok,
               "fhe_argmax_token": model.token_of(am), "logits": lg,
               "logits_len": int(lg.size), "all_logits_50257": bool(lg.size == W.VOCAB),
               "z_mass": float(zdec[cm]), "z_off_sum": float(np.delete(zdec, cm).sum()),
               "z_off_max": float(np.abs(np.delete(zdec, cm)).max()),
               "cutmax_is_argmax": bool(cm == am), "server_s": server[-1]}
        if ref is not None and j < len(ref):
            rec["ref"] = int(ref[j])
            rec["hit"] = bool(tok == int(ref[j]))
        if ref_logits is not None and j < len(ref_logits):
            rec["logits_metrics"] = logits_metrics(lg, ref_logits[j])
        out.append(tok)
        steps.append(rec)
        line = (f"[gen]   pos {pos}: token {tok} (logits argmax {model.token_of(am)}, float "
                f"{rec.get('ref', '?')}) z_mass {zdec[cm]:.3f} z_off_max {rec['z_off_max']:.2e} "
                f"logits {lg.size}")
        if "logits_metrics" in rec:
            m = rec["logits_metrics"]
            line += f" KL={m['kl']:.4g} rel_l2={m['rel_l2']:.3g} {'OK' if m['hit'] else 'MISS'}"
        line += f" server {server[-1]:.2f}s"
        if tok == gen.eot:
            line += " (EOS; fixed steps continue)"
        log(line)
        if j + 1 < n_new:
            ts = time.time()
            x = run.feedback(pos)
            reg, _ = run.token(pos + 1, rows, argmax=True, entry=x, variant=run.FB_VARIANT)
    if not keep_logits:
        for r in steps:
            r.pop("logits", None)
    return {"tokens": out, "steps": steps, "server_s": server}


def run_planned(model, plan, rows, work, *, enc_plan=None, limbs=None, image=None, device=None, n_new=N_STEPS,
                entry=None, debug=False, secret=None, log=print, compile_only=False, pt_rows=28, stc_cache=8,
                keep_logits=False):
    """The planned path on the twin ``model``: cross caches imported (limbs) or encrypted (plaintext), the
    decoder compiled as a ``GenerateRun``, then ``n_new`` fixed steps.

    ``limbs``: ``{file: [limbs]}`` (or one file's list); ``enc_plan`` + ``image``: export the caches from the
    encrypted encoder in a spawned process (the same chain; ``secret`` shared).  Without ``limbs`` the twin's
    plaintext cross caches are encrypted into the decoder's session (``cross_cts``).  The twin's cross
    caches must already be filled (``fill_plain`` / ``adopt_values``) before this call.

    Returns ``{"compiled": run, ...}``; the run is closed unless ``compile_only``.
    """
    from perseus import _pc
    from .decoder import VitGpt2Decoder

    handed = limbs
    if isinstance(handed, dict):                      # {file: [limbs]} (encoder export shape)
        if image is not None and image in handed:
            handed = handed[image]
        elif len(handed) == 1:
            handed = next(iter(handed.values()))
        else:
            raise ValueError(f"run_planned: limbs is a dict of {len(handed)} files; pass image= or one file's list")
    if enc_plan and handed is None and not compile_only:
        if image is None:
            raise ValueError("run_planned: --enc-plan needs the image (the encoder runs on it)")
        t0 = time.time()
        got = encoder_caches(plan=enc_plan, files=[image], device=device,
                             work_dir=os.path.join(work, "encoder"), secret=secret)
        handed = got[image]
        log(f"[gen] encoder: cross caches handed over in {time.time() - t0:.0f}s (incl. setup)")
    n_fixed = sum(len(model.fixed_cache_keys(b)) for b in range(model.n_layers))
    if handed is not None and len(handed) % model.n_layers:
        raise ValueError(f"run_planned: {len(handed)} handed cache states for {model.n_layers} layers")
    run = planned_run(model, plan, rows, work, log=log, debug=debug, secret=secret, pt_rows=pt_rows,
                      stc_cache=stc_cache, compile_only=compile_only)
    if compile_only:
        return {"run": run, "compiled_only": True, "handed": handed}
    dmodel = VitGpt2Decoder(run.fhe, model.store, model.cfgs, core=_pc, kv_offload=False, dims=model.rt.dims)
    per = len(handed) // model.n_layers if handed is not None else 0
    for b in range(model.n_layers):
        run.kv_first.pop(b, None)                     # the pool holds one image's cross states
        if handed is not None:
            part = handed[b * per:(b + 1) * per]
            run.give_kv(b, import_cts(run, model, b, part))
        else:
            run.give_kv(b, cross_cts(run, model, b))
    transport = ("imported limbs from the encrypted encoder" if handed is not None
                 else "plaintext, encrypted in the decoder session")
    log(f"[gen] cross caches: {transport} ({n_fixed} fixed states); free "
        f"{run.fhe.mem_info()[0] / 2 ** 30:.1f} GB")
    return {"run": run, "dmodel": dmodel, "handed": handed, "compiled_only": False}


def make_planned_rows(model, ref_toks=None, n_new=N_STEPS):
    """Teacher rows for the twin: BOS, then the float reference tokens (or EOS placeholders when unknown)."""
    return teacher_rows(model, list(ref_toks[:n_new]) if ref_toks is not None else [model.gen.eot] * n_new)


def finish_planned(result, model, rows, n_new=N_STEPS, ref=None, ref_logits=None, log=print, keep_logits=False,
                   debug_check=False, logits_out=None):
    """Run ``transcribe`` on a prepared ``run_planned`` result, close it, and summarise the comparison."""
    run = result["run"]
    dmodel = result["dmodel"]
    check = None
    if debug_check and ref_logits is not None:
        def check(pos, lg, out):
            j = pos - (len(model.gen.start) - 1)
            if 0 <= j < len(ref_logits):
                m = logits_metrics(lg, ref_logits[j])
                log(f"[gen:debug] pos {pos} device top {_topk(lg, 3)} float top {_topk(ref_logits[j], 3)} "
                    f"KL={m['kl']:.4g}")
    t0 = time.time()
    tr = transcribe(run, model, dmodel, rows, n_new=n_new, ref=ref, ref_logits=ref_logits, check=check, log=log,
                    keep_logits=bool(keep_logits or logits_out))
    out = tr["tokens"]
    steps = tr["steps"]
    if logits_out:
        arrays = {f"lg_{s['pos']}": np.asarray(s["logits"], dtype=np.float64) for s in steps}
        if ref_logits is not None:
            arrays.update({f"ref_{s['pos']}": np.asarray(ref_logits[j], dtype=np.float64)
                           for j, s in enumerate(steps) if j < len(ref_logits)})
        arrays["tokens"] = np.asarray(out, dtype=np.int64)
        _save_npz(logits_out, arrays, log)
        for s in steps:
            s.pop("logits", None)
    elif not keep_logits:
        for s in steps:
            s.pop("logits", None)
    summary = {"mode": "planned", "n_tokens": n_new, "prompt": list(model.gen.start), "eos": model.gen.eot,
               "vocab": int(model.vocab), "tokens": out,
               "fhe_argmax_tokens": [s["fhe_argmax_token"] for s in steps],
               "all_logits_50257": all(s["all_logits_50257"] for s in steps),
               "cutmax_is_argmax": all(s["cutmax_is_argmax"] for s in steps),
               "server_s": tr["server_s"], "steps": steps, "eos_stopped": False,
               "wall_s": time.time() - t0}
    if ref is not None:
        summary["ref_tokens"] = [int(t) for t in ref]
        summary["comparison"] = compare_tokens(out, ref, eos=model.gen.eot)
    run.close()
    return summary
