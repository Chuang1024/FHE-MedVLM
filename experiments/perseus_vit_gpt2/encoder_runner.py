"""ViT-GPT-2's encrypted ViT encoder driver: fake (numpy) capture / check, planned run, cross-cache export.

Mirrors ``perseus.examples.whisper.run_encoder`` for our model (``weights.VitGpt2Store`` + ``encoder.VitGpt2Encoder``):

    python -m experiments.perseus_vit_gpt2.encoder_runner --fake --image IMG --check
    python -m experiments.perseus_vit_gpt2.encoder_runner --fake --image IMG --capture GRAPH --configs CFG
    python -m experiments.perseus_vit_gpt2.encoder_runner --fake --image IMG --save DIR --check
    python -m experiments.perseus_vit_gpt2.encoder_runner --plan PLAN --compile-only --image IMG
    python -m experiments.perseus_vit_gpt2.encoder_runner --plan PLAN --image DIR --n 2 --check

The geometry is pinned by ``encoder.py``: Dims.gpt2() (N=32768, hid=1024, dim=768, H=16/12 real, E=4096/3072 real),
PF_NCH=1024 (K=1 channel block, t=32 lanes), PF_LAST_QUERY=0; 197 real tokens -> 256 rows (two 128-token pages) ->
4 chunk pairs -> 4 K pairs; the xkv stage adds the final LayerNorm + the 12 decoder layers' K / V projection and
writes 12 ComplexKVCaches (4 K buckets + 32 V buckets each = 36 ciphertexts per layer, 432 in cache_cts order).

Outputs
-------
* ``--fake --check``: per-block hidden states vs ``weights.encoder_ref``, the 197x768 final LayerNorm output vs the
  float64 reference, the embedding, and the xkv cache slots vs ``weights.cross_cache_ref`` on every real key.
* ``--fake --save DIR``: ``<image_stem>.xkv.npy``, shape (432, N) complex, cache_cts order (decrypted slot vectors).
* ``--capture GRAPH``: block_0..block_12 / graph.json (+ capture_env.json, capture_config.json, rot_steps.json).
* ``--plan PLAN --compile-only``: records the stream on the CPU twin and compiles the 13 programs; ``xkv_metas.json``
  (432 (level, deg) pairs in cache_cts order) is written into the plan directory.
* ``export_caches(plan, files, ...)``: the encrypted encoder's stage-12 outputs as limbs ({"c0", "c1", "level",
  "noise_level", "noise_factor"}), keyed by file, in cache_cts order, exactly like run_encoder.export_caches.
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import time
from pathlib import Path

import numpy as np

from . import weights as WG

TEMPLATE_PLAN = "bootstrap_placements/vit_b16_224"   # its plan runtime, less what is ViT's own (PF_LAST_QUERY=1, raise_out)
TEMPLATE_DROP = ("PF_PCMM_RAISE_OUT",)
# The encoder's own geometry: every token feeds the cross caches (PF_LAST_QUERY=0) and PF_NCH=1024 makes one chunk pair
# of xkv output blocks one decode K pair (see encoder.py).  PF_LAYOUT/PF_LINEAR are the blocked PCMM prefill.
TEMPLATE_SET = {"PF_LAST_QUERY": "0", "PF_NCH": "1024", "PF_LAYOUT": "blocked", "PF_LINEAR": "pcmm"}
# Used only when the Perseus template plan is not installed (e.g. a source checkout without bootstrap_placements).
FALLBACK_RUNTIME = {"PF_ACT_FOLD": "1", "PF_GELU_JOINT": "1", "PF_JOINT_FORCE": "1", "PF_ATTN": "",
                    "PF_ATTN_PACK": "3", "PF_ATTN_BSGS": "1", "PF_SM_HPACK": "1", "PF_QKV_PACK": "1",
                    "PF_PCMM_RAISE": "out:2,down:2", "GELU_OUT_HINT": "1", "SM_CHEB_GS": "1"}
PLACEHOLDER_CONFIGS = "configs/model/approximation/vit_base_224/configs.json"   # fitted for google/vit-base-patch16-224
XKV_METAS = "xkv_metas.json"
IMG_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".npy")


# ── inputs ───────────────────────────────────────────────────────────────────────────────────────────────────────

def rows_for(path):
    """(197, 768) input rows for an image path: PIL images through weights.image_rows; .npy arrays (224,224,3) or
    (3,224,224) pre-normalized pixels through weights.patch_rows; a (197,768) .npy is taken as rows."""
    p = os.fspath(path)
    if p.lower().endswith(".npy"):
        a = np.load(p)
        a = np.asarray(a, dtype=np.float64)
        if a.shape == (WG.T_VISUAL, WG.DIM):
            return a
        if a.ndim == 3 and a.shape == (WG.IMG, WG.IMG, 3):
            a = a.transpose(2, 0, 1)
        elif a.ndim != 3 or a.shape != (3, WG.IMG, WG.IMG):
            raise ValueError(f"{p}: .npy shape {a.shape}; expected ({WG.T_VISUAL},{WG.DIM}), "
                             f"({WG.IMG},{WG.IMG},3) or (3,{WG.IMG},{WG.IMG})")
        if a.dtype == np.uint8:
            a = (a / 255.0 - 0.5) / 0.5
        return WG.patch_rows(a)
    return WG.image_rows(p)


def images(src, n=None):
    """Image files of `src` (a file or a directory, sorted; .npy included), the first n."""
    src = os.fspath(src)
    fs = sorted(glob.glob(os.path.join(src, "*"))) if os.path.isdir(src) else [src]
    fs = [f for f in fs if f.lower().endswith(IMG_EXTS)]
    return fs[:n] if n else fs


def _source(a):
    return getattr(a, "image", None) or getattr(a, "images", None)


def select_spread(src, n):
    """n images of a split directory spread over the manifest's content tags (one per tag, then a second round):
    the magnitude fill sees every scene type rather than the alphabetically first files.  Falls back to `images`."""
    import json
    src = os.fspath(src)
    mpath = os.path.join(os.path.dirname(os.path.abspath(src.rstrip("/\\"))), "manifest.json")
    if not os.path.isdir(src) or not os.path.exists(mpath):
        return images(src, n)
    try:
        recs = json.load(open(mpath, encoding="utf-8")).get("images", [])
    except (OSError, ValueError):
        return images(src, n)
    split = os.path.basename(os.path.normpath(src))
    by_tag = {}
    for r in recs:
        if r.get("split") != split:
            continue
        p = os.path.join(src, os.path.basename(r.get("path", "")))
        if os.path.exists(p):
            by_tag.setdefault(r.get("content_tag") or "?", []).append(p)
    out, i = [], 0
    keys = sorted(by_tag)
    while len(out) < n and any(i < len(by_tag[k]) for k in keys):
        for k in keys:
            if i < len(by_tag[k]) and len(out) < n:
                out.append(by_tag[k][i])
        i += 1
    return out or images(src, n)


def default_config_path(plan=None):
    """The encoder approximation configs: CLI --configs > $VITGPT2_ENC_CONFIGS > the plan's PLAN_CMD configs= >
    experiments/perseus_vit_gpt2/configs/encoder_configs.json > the upstream vit_base_224 placeholder."""
    envp = os.environ.get("VITGPT2_ENC_CONFIGS")
    if envp:
        return envp
    if plan:
        cmd = os.path.join(str(plan), "PLAN_CMD.txt")
        if os.path.exists(cmd):
            for line in open(cmd, encoding="utf-8"):
                if line.startswith("configs="):
                    return line[len("configs="):].split()[0]
    ours = os.path.join(os.path.dirname(os.path.abspath(__file__)), "configs", "encoder_configs.json")
    if os.path.exists(ours):
        return ours
    return PLACEHOLDER_CONFIGS


# ── environment ──────────────────────────────────────────────────────────────────────────────────────────────────

def runtime_env(plan=None):
    """The session's runtime switches: the plan's ``runtime=`` line (or the ViT template plan's, less what is ViT's
    own), then this encoder's ``TEMPLATE_SET``.  The plan's `--set` wins later in ``setup``."""
    from perseus._paths import resolve
    from perseus.examples.gpt2 import env
    if plan:
        rt = env.plan_runtime(plan, "n32")
    else:
        rt = {k: v for k, v in env.plan_runtime(TEMPLATE_PLAN, "n32").items() if k not in TEMPLATE_DROP}
        cmd = Path(resolve(TEMPLATE_PLAN)) / "PLAN_CMD.txt"
        if not cmd.exists():
            rt = {**rt, **FALLBACK_RUNTIME}
    return {**rt, **TEMPLATE_SET}


def apply_env(a):
    """Export the session environment for `a` (the fake capture, the planned CPU twin, a mags run or a device run):
    the template/plan runtime switches, the encoder's PF_* overrides, the PCMM band-shift source and the configs path.

    Must run before the model modules are imported (examples/gpt2/prefill.py reads PF_QKV_PACK, PF_GELU_JOINT, ... at
    import time).  Sets ``a.configs`` when unset; returns ``(over, pcmm)``."""
    from perseus._paths import resolve
    from perseus.examples.gpt2 import env

    plan = getattr(a, "plan", None)
    if plan:
        a.plan = resolve(plan)
    fast = {k: os.environ.get(k, v) for k, v in (("FIDESLIB_ENCODE_NOSYNC", "1"), ("FIDESLIB_CCMM_ASYNC", "1"),
                                                 ("FIDESLIB_PCMM_NOSYNC", "1"), ("FIDESLIB_ENCODE_PINNED_RING", "256"),
                                                 ("FIDESLIB_STC_POW2_KEY", "1"))}
    over = {**fast, **runtime_env(getattr(a, "plan", None)), "GPT2_PACKING": "cachemir",
            **dict(kv.split("=", 1) for kv in getattr(a, "set", []))}
    # PCMM band shifts: an explicit --pcmm-calib-in / --pcmm-calib-out, the plan's pcmm_calib.json, or the fake's
    # exact shift 0.  `--pcmm-calib-out` is the calibration pass (records max |y|, shift 0); a capture pass then reads
    # that file with --pcmm-calib-in and writes --pcmm-stamps-out.
    if getattr(a, "pcmm_calib_in", None):
        os.environ["PF_PCMM_CALIB_IN"] = os.path.abspath(a.pcmm_calib_in)
    elif getattr(a, "pcmm_calib_out", None):
        out = os.path.abspath(a.pcmm_calib_out)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        os.environ["PF_PCMM_CALIB"] = out
    if getattr(a, "pcmm_stamps_out", None):
        out = os.path.abspath(a.pcmm_stamps_out)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        os.environ["PF_PCMM_STAMPS_OUT"] = out
    for k, v in over.items():
        if str(k).startswith("PF_"):
            os.environ[k] = str(v)                 # template / plan / --set: force (the shell only sets non-PF_ switches)
    if not getattr(a, "configs", None):
        a.configs = default_config_path(getattr(a, "plan", None))
    pcmm = os.environ.get("PF_LINEAR", "") == "pcmm"
    if pcmm and getattr(a, "plan", None) and not (os.environ.get("PF_PCMM_CALIB_IN") or os.environ.get("PF_PCMM_CALIB")):
        cal = os.path.join(a.plan, "pcmm_calib.json")
        if os.path.exists(cal):
            os.environ["PF_PCMM_CALIB_IN"] = cal
    if pcmm and not any(os.environ.get(k) for k in ("PF_PCMM_CALIB_IN", "PF_PCMM_CALIB", "PF_PCMM_SHIFT")):
        os.environ["PF_PCMM_SHIFT"] = "0"          # the fake's products are exact whatever the shift
    if pcmm:
        over = {"FIDESLIB_BTS_STC_FIRST": "2", "FIDESLIB_BTS_STC_FIRST_ROUTES": "dense",
                "FIDESLIB_BTS_STC_FIRST_STAGED_ONLY": os.environ.get("PF_PCMM_STAGED_ONLY", "1"), **over}
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    env.export_env(getattr(a, "device", None), chain="n32", CKKS_COMPLEX="1", **over)
    if getattr(a, "fake", False):
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    elif cvd:
        os.environ["CUDA_VISIBLE_DEVICES"] = cvd      # the caller's mask wins; --device applies when it was unset
    capture = getattr(a, "capture", None)
    if capture:
        os.environ["FHE_GRAPH_DIR"] = capture
    return over, pcmm


def setup(a):
    """(model, inf, sess): the fake session (capture, or the planned run's CPU twin) and the encoder model.

    Env must be exported before the model modules are imported (examples/gpt2/prefill.py reads PF_QKV_PACK,
    PF_GELU_JOINT, ... at import time), so ``encoder`` and the perseus model modules are imported here, after
    ``env.export_env``."""
    from perseus.examples.gpt2 import env

    over, pcmm = apply_env(a)
    capture = getattr(a, "capture", None)

    from perseus.impl import config, fakecap
    from perseus.impl.blocked import Blocks, blocked_rot_steps
    from perseus.impl.layout import Dims, ladder_radix_bits, ladder_radix_steps
    from perseus.impl.pcmm import rot_steps as pcmm_rot_steps
    from perseus.impl.prefill import diag_rot_steps, prefill_rot_steps
    from .encoder import PF_NCH, VitGpt2Encoder
    from . import weights as W

    d0 = Dims.gpt2()
    nch = int(os.environ.get("PF_NCH", str(PF_NCH)))
    rot = prefill_rot_steps(d0) | diag_rot_steps(d0) | (pcmm_rot_steps() if pcmm else set()) \
        | blocked_rot_steps(Blocks(d0, nch), ladder_radix_bits()) | fakecap.GPT2_BAND \
        | (ladder_radix_steps(d0, ladder_radix_bits()) if ladder_radix_bits() >= 2 else set())
    fakecap.session_env(env.ENV, {"CKKS_COMPLEX": "1", **over})
    _, inf = fakecap.make_session(d0, rot)
    sess = fakecap.FakeSession(inf)
    store = W.VitGpt2Store("encoder")
    cfgs = config.load_configs(a.configs)
    model = VitGpt2Encoder(inf, store, cfgs, core=fakecap.core, profile=getattr(a, "profile", False))
    if capture:
        model.set_capture(capture)
        from perseus.impl.magtape import save_rot_steps
        save_rot_steps(capture, inf.fhe.loaded_rot_steps)
        if getattr(a, "structure_only", False):
            inf.fhe.magnitude_suppressed = True
    if getattr(a, "plan", None) and getattr(a, "fake", False):
        model.load_plans(a.plan, argmax_blocks=False)
    os.environ.setdefault("STEPS_T", "128")
    os.environ["MULTI_T"] = str(W.T_VISUAL)
    t0 = time.time()
    model.preload_prefill()
    if pcmm:
        from perseus.impl.pcmm import engine
        engine(model.rt).prepare(model.rt.dims.dim)
    print(f"[enc] T={W.T_VISUAL} rows={W.PAD_VISUAL} layers={model.n_layers}+xkv nch={nch} "
          f"weights ready {time.time() - t0:.1f}s capture={capture} plan={getattr(a, 'plan', None)} "
          f"configs={a.configs}", flush=True)
    return model, inf, sess


# ── metrics / reports ────────────────────────────────────────────────────────────────────────────────────────────

def _metrics(got, want):
    got = np.asarray(got, dtype=np.float64)
    want = np.asarray(want, dtype=np.float64)
    d = got - want
    return {"rel_l2": float(np.linalg.norm(d) / max(np.linalg.norm(want), 1e-300)),
            "max_abs": float(np.abs(d).max()), "max_ref": float(np.abs(want).max()),
            "rmse": float(np.sqrt(np.mean(d * d)))}


def _fmt(m):
    return f"rel_l2={m['rel_l2']:.3e} max_abs={m['max_abs']:.3g} rmse={m['rmse']:.3g} |x|={m['max_ref']:.3g}"


def real_slot_mask(d, n, nk, per, i, axis):
    """Boolean (N,) mask of the slots of cache state `i` that carry a real key's value on `axis` ('re' / 'im').

    K buckets (``i % per < nk``): ``None`` (the reference's NaN marks the padding lanes; K's real keys are all finite).
    V buckets: block b holds g = (b + 2p) mod d_head for bucket p (the diagonal selectors): g = d_head - 1 is the
    g = -1 block.  A real key's lane is ``g * t + lane`` on the re axis (0 <= g < ng; g = -1 is the zero block and
    g >= ng is padding) or ``(g + 1) * t + lane`` on the im axis (g = -1 reads group 0; g + 1 >= ng is padding).
    So the V mask selects each real key's 1024 values once across the 32 buckets and excludes the padding-only blocks,
    whose V slots may hold anything (fill_cache leaves the padded rows there; the decoder's q.K^T / softmax masks drop
    them)."""
    if i % per < nk:
        return None
    ng = -(-n // d.t)
    p = (i % per) - nk
    blk = np.arange(d.N) // d.tH
    lane = np.arange(d.N) % d.t
    g = (blk + 2 * p) % d.d_head
    if axis == "re":
        key = g * d.t + lane
        return (g < ng) & (key < n)
    g_im = np.where(g == d.d_head - 1, 0, g + 1)
    key = g_im * d.t + lane
    return (g_im < ng) & (key < n)


def _xkv_stats(cts, xref, model, decrypt=None):
    """Compare cache_cts-ordered slots `cts` (ciphertexts decrypted with `decrypt`, or slot vectors) against the float
    reference `weights.cross_cache_ref` on every real key's slot.  Returns (text, per-kind dict)."""
    d = model.rt.dims
    nd = model.n_dec
    if len(cts) != len(xref):
        raise ValueError(f"xkv: {len(cts)} states vs {len(xref)} reference states")
    per = len(xref) // nd
    nk = per - d.d_head_real // 2
    st = {k: {"se": 0.0, "sw": 0.0, "mx": 0.0, "xm": 0.0, "n": 0} for k in ("K", "V")}
    for i, x in enumerate(cts):
        v = decrypt(x) if decrypt is not None else x
        v = np.asarray(v, dtype=np.complex128)
        re, im = xref[i]
        kind = "K" if i % per < nk else "V"
        for axis, got, want in (("re", v.real, re), ("im", v.imag, im)):
            geo = real_slot_mask(d, WG.T_VISUAL, nk, per, i, axis)
            ok = ~np.isnan(want) if geo is None else geo
            if not ok.any():
                continue
            g, w = got[ok], want[ok]
            e = g - w
            s = st[kind]
            s["se"] += float(np.sum(e * e))
            s["sw"] += float(np.sum(w * w))
            s["mx"] = max(s["mx"], float(np.abs(e).max(initial=0.0)))
            s["xm"] = max(s["xm"], float(np.abs(w).max(initial=0.0)))
            s["n"] += int(ok.sum())
    out = {}
    parts = []
    for k in ("K", "V"):
        s = st[k]
        out[k] = {"rel_l2": float(np.sqrt(s["se"] / s["sw"])) if s["sw"] > 0 else 0.0, "max_abs": s["mx"],
                  "max_ref": s["xm"], "slots": s["n"]}
        parts.append(f"{k} rel_l2={out[k]['rel_l2']:.3e} max_abs={out[k]['max_abs']:.3g} "
                     f"|x|={out[k]['max_ref']:.3g} slots={out[k]['slots']}")
    return "; ".join(parts), out


def report_xkv(model, Xs, xref):
    """The xkv stage's flat output as caches (cross_caches), then its slots against the float reference."""
    from perseus.impl.cross_attention import cache_cts
    caches = model.cross_caches(Xs)
    buckets = [(len(kv.k_buckets), len(kv.v_buckets)) for kv in caches]
    cts = [c for kv in caches for c in cache_cts(kv)]
    text, _ = _xkv_stats(cts, xref, model, decrypt=model.rt.ops.decrypt_slots_complex)
    return f"layers={len(caches)} K/V buckets={sorted(set(buckets))} {text}"


# ── fake path (capture, check, save) ─────────────────────────────────────────────────────────────────────────────

def run_fake(a, model, inf):
    from perseus.impl.cross_attention import cache_cts
    from perseus.impl.pcmm import PcmmLinear, session_specs

    files = images(_source(a), getattr(a, "n", None))
    if not files:
        raise SystemExit("no image files (pass --image or --images DIR)")
    store = model.store
    dec = model.dec_store if model.dec_store is not None else WG.VitGpt2Store("decoder", path=store.path)
    rows_by_file = {f: rows_for(f) for f in files}
    refs = {}
    if getattr(a, "check", False):
        t_ref = time.time()
        for f in files:
            rows = rows_by_file[f]
            hs, enc_out = WG.encoder_ref(store, rows)
            xref = [v for K, V in WG.cross_kv(dec, enc_out)
                    for v in WG.cross_cache_ref(K, V, WG.T_VISUAL, model.rt.dims)]
            refs[f] = (rows, hs, enc_out, xref)
        print(f"[enc] float64 reference ready: {len(files)} image(s) in {time.time() - t_ref:.1f}s", flush=True)
    nch = model.blocks.nch
    print(f"[enc] fake: T={WG.T_VISUAL} rows={WG.PAD_VISUAL} (padded 128-token pages, keys={WG.T_VISUAL}) "
          f"nch={nch} K={model.blocks.K} t={model.blocks.t} -> xkv {model.n_dec} layers x "
          f"{4 + model.rt.dims.d_head_real // 2} states", flush=True)
    rc, walls = 0, []
    for f in files:
        rows = rows_by_file[f]
        _rrows, hs, enc_out, xref = refs.get(f, (rows, None, None, None))
        state = {"final": None}
        if getattr(a, "check", False):
            want_emb = WG.embed(store, rows)

            def dbg_embed(got, want=want_emb):
                print(f"[enc] embed vs weights.embed: {_fmt(_metrics(got[:WG.T_VISUAL], want))}", flush=True)

            def dbg_lnf(got, want=enc_out, hs=hs):
                # norm_blocked returns 2 * inv_out_scale * LN_norm (no gamma / beta: the xkv PCMM carries gamma *
                # descale in its input rows and beta as the folded shift).  Apply the official ln_f affine for the
                # 197x768 final output, and also compare the un-affined normalised rows with LN(hs[-1]).
                ln_norm = np.asarray(got[:WG.T_VISUAL], dtype=np.float64) / (2.0 * model.cfgs.ln_f.inv_out_scale)
                g = store.tensor("transformer.ln_f.weight")
                b = store.tensor("transformer.ln_f.bias")
                ln = ln_norm * g + b
                ref_norm = WG.layer_norm(hs[-1], np.ones(WG.DIM), np.zeros(WG.DIM), WG.ENC_LN_EPS)
                state["norm"] = _metrics(ln_norm, ref_norm)
                state["final"] = _metrics(ln, want)
                print(f"[enc] final ln_f: normalised rows vs LN(hs11) {_fmt(state['norm'])}; 197x768 affine output vs "
                      f"encoder_ref {_fmt(state['final'])}", flush=True)
            model.dbg_embed, model.dbg_lnf = dbg_embed, dbg_lnf
        b0 = [int(inf.fhe.total_bootstraps)]

        def on_block(b, Xs, s, hs=hs, xref=xref):
            tb = int(inf.fhe.total_bootstraps)
            name = "xkv" if b == model.n_layers else f"blk{b}"
            line = f"[enc] {name} {s:.1f}s bts={tb - b0[0]}"
            b0[0] = tb
            if getattr(a, "check", False):
                if b < model.n_layers:
                    line += " " + _fmt(_metrics(model.hidden(Xs, model.last_ch), hs[b]))
                else:
                    line += " " + report_xkv(model, Xs, xref)
            print(line, flush=True)
        t0 = time.time()
        Xs, ch, _rec = model.prefill(rows, on_block=on_block)
        walls.append(time.time() - t0)
        model.dbg_embed = model.dbg_lnf = None
        print(f"[enc] {os.path.basename(f)}: wall {walls[-1]:.1f}s bts {int(inf.fhe.total_bootstraps)} "
              f"states={len(Xs)} tokens={ch.T} keys={ch.n_keys}", flush=True)
        if getattr(a, "save", None):
            os.makedirs(a.save, exist_ok=True)
            stem = os.path.splitext(os.path.basename(f))[0]
            path = os.path.join(a.save, stem + ".xkv.npy")
            arr = np.stack([np.asarray(model.rt.ops.decrypt_slots_complex(x), dtype=np.complex128) for x in Xs])
            np.save(path, arr)
            print(f"[enc] saved {path}: {arr.shape} complex128", flush=True)
        if getattr(a, "check", False):
            if state["final"] is None:
                print("[enc] CHECK ERROR: the final-LayerNorm diagnostic did not fire", file=sys.stderr, flush=True)
                rc = 3
            else:
                ok = state["final"]["rel_l2"] <= a.check_tol
                rc = rc or (0 if ok else 3)
                print(f"[enc] CHECK final 197x768 rel_l2={state['final']['rel_l2']:.3e} (tol {a.check_tol:g}) "
                      f"-> {'PASS' if ok else 'FAIL'}", flush=True)
    if getattr(a, "capture", None) or os.environ.get("PF_PCMM_STAMPS_OUT"):
        lins = model.extra_linears() + [w for b in range(model.n_layers)
                                       for w in model.diag_weights(b).values() if isinstance(w, PcmmLinear)]
        session_specs(lins, model.blocks.t)
        if getattr(a, "capture", None):
            print(f"[enc] capture complete: {a.capture}", flush=True)
    if walls:
        print(f"[enc] SUMMARY images={len(files)} wall_total={sum(walls):.1f}s walls={' '.join(f'{w:.1f}' for w in walls)}"
              f" bts={int(inf.fhe.total_bootstraps)}", flush=True)
    return rc


# ── capture magnitudes (multi-image max) ────────────────────────────────────────────────────────────────────────

def _fast_node_stats_batch(rows):
    """Thread-pooled equivalent of ``magtape.node_stats_batch`` for the magnitude fill.

    ``node_stats`` needs one 32768-point FFT per leaf op (~606k ops for our encoder: block_0..11 have ~46k-56k nodes
    each because attention at t=32 with H=16 heads unrolls qkt / softmax_v).  scipy's own ``workers=`` does not scale
    these small FFTs and large batches made it slower in our measurements; 16-row chunks on 8 threads did (~0.4
    ms/node, 4-5x faster than one by one).  Same statistics as ``magtape.node_stats``: output_max_abs, output_mean,
    output_max_dev, output_max_coeff, output_max_coeff_ac."""
    import scipy.fft
    from concurrent.futures import ThreadPoolExecutor
    from perseus.impl import magtape

    Z = np.asarray(rows, dtype=np.complex128)
    B, n = Z.shape
    m, tw = magtape._coeff_perm(n)
    pool = _fast_node_stats_batch.pool
    chunk = 16

    def one(i0):
        z = Z[i0:i0 + chunk]
        y = np.empty_like(z)
        y[:, m] = z
        u = scipy.fft.fft(y, axis=1, workers=1) * (tw / n)
        mag = np.maximum(np.abs(u.real), np.abs(u.imag))
        mean = z.real.mean(axis=1)
        mx = mag.max(axis=1)
        ac = np.maximum(mag[:, 1:].max(axis=1), np.abs(u[:, 0].imag))
        amax = np.abs(z).max(axis=1)
        dev = np.abs(z - mean[:, None]).max(axis=1)
        return [{"output_max_abs": float(amax[i]), "output_mean": float(mean[i]), "output_max_dev": float(dev[i]),
                 "output_max_coeff": float(mx[i]), "output_max_coeff_ac": float(ac[i])} for i in range(len(z))]

    out = []
    for part in pool.map(one, range(0, B, chunk)):
        out += part
    return out


_fast_node_stats_batch.pool = None


def run_capture_mags(a):
    """Fill GRAPH/block_<b>/graph.json with per-node magnitudes = element-wise max over the images (magtape tapes).

    The capture pass records structure (`--capture --structure-only`: no per-node FFTs); this pass runs the same fake
    forward on each image with ``magtape.attach`` (every leaf op's statistics), merges the per-stage tapes with
    ``magtape.merge_max`` and writes them into the graph with ``magtape.fill_dir`` (matched by step path / op types).
    The environment (runtime switches, configs) must match the capture's; pass the same ``--configs`` / ``--set`` and
    the capture's ``--pcmm-calib-in`` (the tape values do not depend on the PCMM shifts, but the op stream does).
    Writes ``mags_env.json`` (images, configs, PF_* switches) beside the graphs."""
    import json
    from perseus.impl import config, fake, magtape
    from perseus.impl.layout import Dims
    from . import weights as W

    graph = os.path.abspath(a.capture_mags)
    if not os.path.isdir(os.path.join(graph, "block_0")):
        raise SystemExit(f"--capture-mags: no captured graphs under {graph}")
    files = (select_spread(_source(a), getattr(a, "n", None) or 8) if getattr(a, "mags_spread", False)
             else images(_source(a), getattr(a, "n", None)))
    if not files:
        raise SystemExit("--capture-mags: no images (pass --images DIR / --image FILE)")
    a.fake = True
    apply_env(a)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    # AFTER apply_env: the model modules (impl.prefill, examples.gpt2.prefill) read PF_ATTN_PACK / PF_ATTN_BSGS /
    # PF_ATTN_WROT / PF_GELU_JOINT / ... at import time; importing them before the runtime env is exported gives a
    # different op stream from the capture's (the tape would not match the graph's steps / op types).
    from .encoder import VitGpt2Encoder
    cfgs = a.configs
    d0 = Dims.gpt2()
    rot = magtape.load_rot_steps(graph, d0.N)
    if rot is None:
        raise SystemExit(f"--capture-mags: {graph}/rot_steps.json missing (capture must write it)")
    fhe, inf = fake.make_fake(N=d0.N, hid=d0.hid, dim=d0.dim, H=d0.H, H_real=d0.H_real, E=d0.E, E_real=d0.E_real,
                              rot_steps=rot, complex_payload=True)
    # fast per-node FFT statistics: 16-row chunks on a thread pool (see _fast_node_stats_batch).  The tape batches
    # leaf ops (MAGTAPE_BATCH, default 32) and calls magtape.node_stats_batch on each batch; that module global is
    # resolved at call time, so replacing it here speeds up the fill without touching perseus.
    from concurrent.futures import ThreadPoolExecutor
    nthreads = int(os.environ.get("VITGPT2_MAGS_THREADS", "8"))
    _fast_node_stats_batch.pool = ThreadPoolExecutor(nthreads)
    magtape.node_stats_batch = _fast_node_stats_batch
    os.environ.setdefault("MAGTAPE_BATCH", "32")
    n_kernel = 0
    for b in range(64):
        gp = os.path.join(graph, f"block_{b}", "graph.json")
        if not os.path.exists(gp):
            break
        n_kernel += len([n for n in json.load(open(gp))["nodes"] if n["op_type"] not in magtape._REFRESH])
    model = VitGpt2Encoder(inf, W.VitGpt2Store("encoder"), config.load_configs(cfgs), core=fake.core)
    tape = magtape.attach(fhe, inf)
    per_stage = magtape.tape_stages(model, tape, 0)
    os.environ.setdefault("STEPS_T", "128")
    os.environ["MULTI_T"] = str(W.T_VISUAL)
    t0 = time.time()
    model.preload_prefill()
    print(f"[mags] weights ready {time.time() - t0:.1f}s; {len(files)} image(s), configs={cfgs}; {n_kernel} kernel "
          f"nodes, FFT stats 16-row chunks on {nthreads} threads (MAGTAPE_BATCH={os.environ['MAGTAPE_BATCH']}), "
          f"~{n_kernel * 0.5e-3 / 60:.1f} min/image", flush=True)
    # per-stage progress: the tape's FFT statistics are computed when each stage exits
    _exit = model.exit_stage

    def exit_stage(b, cap):
        out = _exit(b, cap)
        if per_stage.get(b):
            print(f"[mags] stage {b:2d}: {len(per_stage[b])} records", flush=True)
        return out
    model.exit_stage = exit_stage

    snaps = []
    for i, f in enumerate(files):
        per_stage.clear()
        rows = rows_for(f)
        t1 = time.time()
        model.prefill(rows)
        snap = {b: list(recs) for b, recs in per_stage.items()}
        if not snap:
            raise RuntimeError(f"[mags] {f}: no stage records (magtape not attached?)")
        snaps.append(snap)
        print(f"[mags] {i + 1}/{len(files)} {os.path.basename(f)}: {sum(len(v) for v in snap.values())} records "
              f"in {time.time() - t1:.1f}s", flush=True)
    if len(snaps) > 1 and any(sorted(s) != sorted(snaps[0]) or any(len(s[b]) != len(snaps[0][b]) for b in snaps[0])
                              for s in snaps[1:]):
        raise RuntimeError("[mags] the images' stage tapes differ in shape; cannot merge")
    merged = {b: (magtape.merge_max([s[b] for s in snaps]) if len(snaps) > 1 else snaps[0][b])
              for b in sorted(snaps[0])}
    done = magtape.fill_dir(graph, merged, log=lambda m: print(m, flush=True))
    n_nodes = 0
    for b in done:
        nodes = json.load(open(os.path.join(graph, f"block_{b}", "graph.json")))["nodes"]
        n_nodes += len([n for n in nodes if "output_max_abs" not in n and n["op_type"] not in magtape._REFRESH])
    meta = {"images": [os.path.basename(f) for f in files], "n": len(files), "merge": "max",
            "configs": cfgs, "stages": done,
            "pf_env": {k: os.environ.get(k) for k in sorted(os.environ) if k.startswith("PF_")}}
    with open(os.path.join(graph, "mags_env.json"), "w") as fh:
        json.dump(meta, fh, indent=1, sort_keys=True)
    print(f"[mags] {len(done)} stages filled (max over {len(files)} image(s)); {n_nodes} kernel nodes still without "
          f"magnitudes; wrote {os.path.join(graph, 'mags_env.json')}", flush=True)
    _fast_node_stats_batch.pool.shutdown(wait=True)
    _fast_node_stats_batch.pool = None
    return 0


# ── planned path ────────────────────────────────────────────────────────────────────────────────────────────────

def stage_out_metas(run, b=-1):
    """[(level, deg)] of stage b's outputs as its compiled program leaves them, in the stage's output order."""
    b = b % run.n_stages
    got = {n: (int(lv), int(dg)) for n, lv, dg, _s in run.progs[run.labels[b]].outputs}
    return [got[n] for n in run.recs[b].out_names]


def save_xkv_metas(run, plan, log=print):
    """The cross caches' (level, deg) as the compiled last stage hands them, kept in the plan (`XKV_METAS`): the
    decoder's twin adopts them at these (its plan reads what the encoder gives), like Whisper run_encoder."""
    import json
    metas = stage_out_metas(run)
    if len(metas) != 432:
        log(f"[enc] note: xkv stage has {len(metas)} outputs (expected 432 = 12 layers x 36 states)")
    path = os.path.join(str(plan), XKV_METAS)
    old = json.load(open(path)) if os.path.exists(path) else None
    if old != [list(m) for m in metas]:
        with open(path, "w") as f:
            json.dump([list(m) for m in metas], f)
        log(f"[enc] {path}: {len(metas)} cross cache states, (level, deg) {sorted(set(metas))}")
    return metas


def _planned_refs(model, rows):
    store = model.store
    dec = model.dec_store if model.dec_store is not None else WG.VitGpt2Store("decoder", path=store.path)
    hs, enc_out = WG.encoder_ref(store, rows)
    xref = [v for K, V in WG.cross_kv(dec, enc_out) for v in WG.cross_cache_ref(K, V, WG.T_VISUAL, model.rt.dims)]
    return hs, enc_out, xref


def run_planned(a, model):
    """PLANNED on the device: record + compile + session once, then one timed forward per image (the 13 stages: 12
    blocks + xkv); --compile-only stops after the compile and writes xkv_metas.json."""
    from perseus import _pc
    from perseus.examples.bert.planned import plan_config
    from perseus.examples.vit.planned import VitPlannedPrefill

    store = model.store
    files = images(_source(a), getattr(a, "n", None))
    if not files:
        raise SystemExit("no image files (pass --image or --images DIR)")
    rows = [rows_for(f) for f in files]
    keys = _pc.KeySource.generate([], conj=True, layout=a.key_layout)
    work = a.work_dir or os.path.join(os.environ.get("PC_WORK_DIR", "/tmp"), f"vitgpt2_enc_{os.getpid()}")
    run = VitPlannedPrefill(model, a.plan, plan_config(a.plan, a.graphs), keys, work_dir=work, pt_rows=a.pt_rows,
                            stc_cache=a.stc_cache, check_meta=a.check_meta, log=lambda m: print(m, flush=True))
    t_set = time.time()
    run.prepare(rows[0])
    save_xkv_metas(run, a.plan)
    progs = [run.progs[lab] for lab in run.labels]
    n_bts = sum(p.n_bootstraps for p in progs) + sum(p.n_finishes[1] for p in progs)
    print(f"[enc] compiled {len(progs)} stages (12 blocks + xkv): record {run.record_s:.1f}s compile "
          f"{run.compile_s:.1f}s; {n_bts} bts, registers {run.n_regs}", flush=True)
    if a.compile_only:
        return 0
    run.setup(rows[0])
    print(f"[enc] planned setup {time.time() - t_set:.1f}s; device free {run.fhe.mem_info()[0] / 2 ** 30:.2f} GB",
          flush=True)
    walls = []
    for f, r in zip(files, rows):
        vals = run.input_values(r)
        ref = _planned_refs(model, r) if a.check else None
        t0 = time.time()
        run.run(vals=vals)
        run.fhe.device_sync()
        walls.append(time.time() - t0)
        line = f"[enc] {os.path.basename(f)}: wall={walls[-1]:.2f}s free {run.fhe.mem_info()[0] / 2 ** 30:.2f} GB"
        print(line, flush=True)
        if a.check:
            hs, _enc_out, xref = ref
            for b in range(model.n_layers):
                print(f"[enc]   block {b} {_fmt(_metrics(run.hidden(b), hs[b]))}", flush=True)
            cts = run.decrypt([reg for _j, reg in run.reg[model.n_layers]])
            text, _ = _xkv_stats(cts, xref, model)
            print(f"[enc]   xkv {len(cts)} states: {text}", flush=True)
    print(f"[enc] SUMMARY images={len(files)} s/image={np.median(walls):.2f} "
          f"(walls {' '.join(f'{w:.2f}' for w in walls)}) bts/image={n_bts}", flush=True)
    run.close()
    return 0


def export_caches(plan, files, level=None, device=None, sets=(), log=print, work_dir=None, secret=None, graphs=True):
    """The encrypted encoder planned on the device over `files`: per image its last stage's (xkv) ciphertexts as limbs
    ({"c0", "c1": (limbs, N) uint32, "level" (top limb), "noise_level", "noise_factor"}), in cache_cts order, each
    first dropped to `level` when given; the session closed after.  The decoder imports them into its own session on
    the same chain (decoder_runner --enc-plan), as Whisper run_encoder.export_caches.  Run it in a process of its own:
    the encoder's env (its module-level switches) must not reach the decoder's."""
    from perseus import _pc
    from perseus.examples.bert.planned import plan_config
    from perseus.examples.vit.planned import VitPlannedPrefill

    files = [files] if isinstance(files, (str, os.PathLike)) else list(files)
    a = argparse.Namespace(plan=plan, set=list(sets), configs=None, device=device, fake=False, capture=None,
                           structure_only=False, layers=None, profile=False, image=None, images=None, n=None,
                           check=False, check_tol=0.01, pcmm_calib_in=None, pcmm_calib_out=None, pcmm_stamps_out=None,
                           graphs=graphs, key_layout="packed", pt_rows=28, stc_cache=16, check_meta=False,
                           work_dir=work_dir, compile_only=False, force=True, save=None)
    model, _inf, _sess = setup(a)
    rows = [rows_for(f) for f in files]
    keys = _pc.KeySource.generate([], conj=True, layout="packed", secret=secret)    # the client's (decoder's secret)
    work = work_dir or os.path.join(os.environ.get("PC_WORK_DIR", "/tmp"), f"vitgpt2_enc_{os.getpid()}")
    run = VitPlannedPrefill(model, a.plan, plan_config(a.plan, graphs), keys, work_dir=work, pt_rows=28,
                            stc_cache=16, log=log)
    run.prepare(rows[0])
    save_xkv_metas(run, a.plan, log)
    run.setup(rows[0])
    out = {}
    for f, r in zip(files, rows):
        t0 = time.time()
        regs = run.run(vals=run.input_values(r))
        run.fhe.device_sync()
        wall = time.time() - t0
        res = []
        for g in regs:                  # one at a time: run.ct draws on the session's small ciphertext pool
            ct = run.ct(g)
            if level is not None:
                run.fhe.drop_to_level(ct, int(level))
            x = dict(run.fhe.export_limbs(ct))
            del ct
            res.append({"c0": np.asarray(x["c0"], dtype=np.uint32), "c1": np.asarray(x["c1"], dtype=np.uint32),
                        "level": int(x["level"]), "noise_level": int(x["noise_level"]),
                        "noise_factor": float(x["noise_factor"])})
        out[f] = res
        log(f"[enc] {os.path.basename(f)}: encoder {wall:.1f}s, {len(res)} cache states exported")
    run.close()
    return out


# ── CLI ─────────────────────────────────────────────────────────────────────────────────────────────────────────

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", default=None, help="an image file or a directory of them")
    ap.add_argument("--images", default=None, help="alias of --image (a file or a directory)")
    ap.add_argument("--n", type=int, default=None, help="first n images")
    ap.add_argument("--configs", default=None, help="approximation configs JSON (default: plan's / ours / placeholder)")
    ap.add_argument("--capture", default=None, help="fake: record the 13 stages under this graph dir")
    ap.add_argument("--structure-only", action="store_true", help="capture: suppress magnitudes (fill with --capture-mags)")
    ap.add_argument("--capture-mags", default=None, metavar="GRAPH",
                    help="fill an existing capture's node magnitudes with the element-wise max over the images "
                         "(magtape; use after --capture --structure-only)")
    ap.add_argument("--mags-spread", action="store_true",
                    help="--capture-mags: pick the images spread over the manifest's content tags")
    ap.add_argument("--plan", default=None, help="planned: the plan directory")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--check", action="store_true",
                    help="fake: compare blocks, final 197x768 LN output and xkv slots with weights.encoder_ref; planned: "
                         "compare blocks and xkv slots")
    ap.add_argument("--check-tol", type=float, default=0.01, help="--check: final output rel_l2 tolerance")
    ap.add_argument("--fake", action="store_true", help="the numpy fake (perseus.impl.fakecap): no GPU")
    ap.add_argument("--save", default=None, help="fake: write <image_stem>.xkv.npy (432, N) complex per image here")
    ap.add_argument("--graphs", action="store_true", help="planned: replay each stage as CUDA graphs")
    ap.add_argument("--key-layout", choices=("dense", "packed"), default="packed")
    ap.add_argument("--pt-rows", type=int, default=28, help="planned: rows per plaintext slot (0 = every prime)")
    ap.add_argument("--stc-cache", type=int, default=16, help="planned: StC-first last-stage cache entries")
    ap.add_argument("--check-meta", action="store_true", help="planned: compare every step's metadata with the compile")
    ap.add_argument("--work-dir", default=None, help="planned: where the recorded stream is written")
    ap.add_argument("--compile-only", action="store_true", help="planned: record + compile on the CPU, then stop")
    ap.add_argument("--device", type=int, default=None)
    ap.add_argument("--force", action="store_true", help="run on a GPU other processes use")
    ap.add_argument("--pcmm-calib-out", default=None, help="fake: record every PCMM linear's max |y| here (calibration pass)")
    ap.add_argument("--pcmm-calib-in", default=None, help="PCMM band shifts from this calibration JSON")
    ap.add_argument("--pcmm-stamps-out", default=None, help="write PCMM stamps here (PF_PCMM_STAMPS_OUT)")
    a = ap.parse_args(argv)
    if a.capture_mags:
        os.environ.setdefault("KV_ARENA_GB", "0")
        return run_capture_mags(a)
    if not (a.fake or a.plan):
        print("the device path runs planned (--plan); capture with --fake", file=sys.stderr)
        return 2
    if not (a.fake or a.compile_only or a.force):
        from perseus.examples.gpt2.run_decode import gpu_busy
        busy = gpu_busy(a.device)
        if busy:
            print(f"GPU {a.device} has other processes: {busy}; refusing (use --force)", file=sys.stderr)
            return 2
    os.environ.setdefault("KV_ARENA_GB", "0")
    model, inf, sess = setup(a)
    try:
        rc = run_fake(a, model, inf) if a.fake else run_planned(a, model)
    finally:
        model.close()
        sess.close()
    return rc or 0


if __name__ == "__main__":
    sys.exit(main())
