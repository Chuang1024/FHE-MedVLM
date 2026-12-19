"""CLI for the ViT-GPT2 GPT-2 decoder: fake generation, plan capture, compile-only and planned generation.

Commands (run from the repository root with the Perseus venv; ``PYTHONPATH`` must include Perseus' ``python/``
or the editable install must be present):

    # CPU/fake: plaintext cross caches + 16 fixed steps, checked against the FP64 greedy sequence
    .venv/bin/python -m experiments.perseus_vit_gpt2.decoder_runner fake --image IMG [--enc-dir DIR] [--tokens 16]
    # fake encoder's decrypted xkv vectors (adopt_values) + FP64 reference from the image
    .venv/bin/python -m experiments.perseus_vit_gpt2.decoder_runner fake --image IMG --xkv runs/enc/x.xkv.npy

    # capture the decoder plan (blocks 0..11, tail 12, CutMax 13) at a position (cross caches filled)
    .venv/bin/python -m experiments.perseus_vit_gpt2.decoder_runner capture --image IMG \
        --capture-dir runs/graphs/vitgpt2_decoder [--capture-pos 0] [--structure-only] [--configs CFG]

    # planned: compile only (CPU; needs the plan dir), then the device run with plaintext or imported caches
    .venv/bin/python -m experiments.perseus_vit_gpt2.decoder_runner planned --image IMG --plan PLAN \
        [--enc-plan ENC_PLAN] --compile-only --configs CFG
    .venv/bin/python -m experiments.perseus_vit_gpt2.decoder_runner planned --image IMG --plan PLAN \
        --enc-plan ENC_PLAN --configs CFG [--entry L:D] [--tokens 16] [--json OUT]

The plan dir must contain the decoder's blocks 0..13 (``block_<b>_placement.json``); generation uses the
feedback stage (eager / stub) and block 0's fed-back variant (``block_0_feedback_placement.json``), as
``examples/gpt2/run_generate.py``.  The 16 steps never stop at EOS server-side: a generated EOS is fed back
and the remaining steps run; the FP64 reference is ``weights.greedy(..., stop_at_eos=False)``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

EXPERIMENT_DIR = Path(__file__).resolve().parent
_REPO = EXPERIMENT_DIR.parents[1] if len(EXPERIMENT_DIR.parents) > 1 else EXPERIMENT_DIR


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
    for base in (_REPO.parent, _REPO.parent.parent):      # .../perseus/python next to the repo or its parent
        cands.append(base / "perseus" / "python")
    for c in cands:
        if (c / "perseus" / "__init__.py").exists():
            if str(c) not in sys.path:
                sys.path.insert(0, str(c))
            return
    raise SystemExit("perseus is not importable: set PERSEUS_PYTHON=/path/to/perseus/python or install the venv")


_ensure_perseus()

try:
    from . import generation, weights as W
except ImportError:                                       # executed as a plain script
    sys.path.insert(0, str(_REPO))
    from experiments.perseus_vit_gpt2 import generation, weights as W

DEFAULT_RUNTIME_PLAN = None                # eager defaults (SM_PERIODIC=1) unless --runtime-plan is given
DEFAULT_CAPTURE_DIR = os.path.join(W.WORK_DEFAULT, "runs", "graphs", "vitgpt2_decoder")
FALLBACK_BASE = "configs/model/approximation/gpt2_base_n32_cm/configs.json"
FALLBACK_CROSS = "configs/model/approximation/whisper_base_en_dec_500/configs.json"


def log(*a):
    print(*a, flush=True)


# ── configs ─────────────────────────────────────────────────────────────────────────────────────────────────────────

def build_fallback_configs(out_path, layers=12, base=FALLBACK_BASE, cross=FALLBACK_CROSS):
    """Build a **fake-plumbing fallback** config from the shipped GPT-2 decoder config plus the Whisper decoder's
    cross-attention sites (``ln_x``, ``xattn``) cycled over the layers.

    These are not calibrated on ViT-GPT2 activations: use them only to exercise the code path; real captures
    and runs must use calibrated configs (``--configs``).
    """
    from perseus._paths import resolve
    with open(resolve(base)) as f:
        cfg = json.load(f)
    with open(resolve(cross)) as f:
        wcfg = json.load(f)
    wl = len([k for k in wcfg["norm"] if k.endswith(".ln_x")])
    if wl < 1:
        raise ValueError(f"{cross}: no cross-attention sites")
    for b in range(layers):
        src = b % wl
        cfg["norm"][f"transformer.h.{b}.ln_x"] = dict(wcfg["norm"][f"transformer.h.{src}.ln_x"])
        cfg["softmax"][f"transformer.h.{b}.xattn"] = dict(wcfg["softmax"][f"transformer.h.{src}.xattn"])
        if cfg["norm"][f"transformer.h.{b}.ln_x"].get("ref_keys") or \
                cfg["softmax"][f"transformer.h.{b}.xattn"].get("ref_keys"):
            raise ValueError("cross sites must not use reference-key centring (the cross cache is uncentred)")
    cfg.setdefault("meta", {})["note"] = (f"FALLBACK configs: base {base}, cross sites from {cross} (layers cycled); "
                                         f"not calibrated for ViT-GPT2")
    os.makedirs(os.path.dirname(os.path.abspath(str(out_path))), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(cfg, f)
    return str(out_path)


def find_default_configs():
    """The first calibrated decoder config under ``experiments/perseus_vit_gpt2/configs/``, if any."""
    cands = []
    for pat in ("configs/decoder*.json", "configs/*decoder*/configs.json", "configs/**/configs.json"):
        cands += sorted(EXPERIMENT_DIR.glob(pat))
    seen = set()
    out = []
    for c in cands:
        if c.is_file() and c not in seen and ("decoder" in str(c).lower() or c.parent.name == "configs"):
            seen.add(c)
            out.append(c)
    return str(out[0]) if out else None


def resolve_configs(path, work, *, allow_fallback, log=log):
    """``--configs``, else the experiment's calibrated config, else (fake only) the fallback config."""
    if path:
        p = Path(path)
        if not p.exists():
            raise SystemExit(f"--configs {path}: no such file")
        return str(p)
    found = find_default_configs()
    if found:
        log(f"[cfg] using decoder config {found}")
        return found
    if not allow_fallback:
        raise SystemExit("no calibrated decoder configs found (experiments/perseus_vit_gpt2/configs/decoder*.json); "
                         "pass --configs CFG (or --allow-fallback-configs for fake plumbing only)")
    out = os.path.join(work, "decoder_configs_fallback.json")
    build_fallback_configs(out)
    log(f"[cfg] WARNING: no calibrated decoder configs; built FALLBACK configs at {out} "
        f"(gpt2_base_n32 + whisper cross sites, not calibrated for ViT-GPT2)")
    return out


# ── model / session helpers ────────────────────────────────────────────────────────────────────────────────────────

def decoder_env(runtime_plan=None, sets=(), device=None):
    """Export the decoder session env: the runtime switches (a plan's, or the eager defaults), the complex payload
    and ``cachemir_complex`` packing; ``sets`` KEY=VALUE overrides."""
    from perseus.examples.gpt2 import env
    over = {**env.plan_runtime(runtime_plan, "n32"), "GPT2_PACKING": "cachemir_complex",
            **dict(kv.split("=", 1) for kv in sets)}
    env.export_env(device, chain="n32", CKKS_COMPLEX="1", **over)
    return over


def build_fake_model(configs, *, entry=None, capture_dir=None, capture_pos=0, structure_only=False,
                     runtime_plan=None, sets=(), model_dir=None):
    """The CPU twin: a fakecap session + ``VitGpt2Decoder`` (no device).  With ``capture_dir``, capture mode."""
    from perseus.examples.gpt2 import env
    from perseus.impl import config as pconfig, fake, fakecap
    from perseus.impl.layout import Dims

    from .decoder import VitGpt2Decoder
    if model_dir:
        os.environ["VITGPT2_MODEL_DIR"] = str(model_dir)
    over = decoder_env(runtime_plan, sets, None)
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if capture_dir:
        os.environ["FHE_GRAPH_DIR"] = str(capture_dir)
        os.environ["FHE_GRAPH_CAPTURE_TOKEN"] = str(int(capture_pos))
    fakecap.session_env(env.ENV, {"CKKS_COMPLEX": "1", **over}, "n32", True)
    d = Dims.gpt2()
    band, _ = fake.make_fake(N=d.N, hid=d.hid, dim=d.dim, H=d.H, H_real=d.H_real, E=d.E, E_real=d.E_real)
    _, inf = fakecap.make_session(d, set(band.loaded_rot_steps) | fakecap.GPT2_BAND)
    model = VitGpt2Decoder(inf, W.VitGpt2Store("decoder"), pconfig.load_configs(configs), core=fakecap.core,
                           kv_offload=False)
    model.entry = tuple(int(x) for x in entry) if entry is not None else None
    missing = env.rotation_audit(inf.fhe, model.rt.dims)
    if missing:
        raise RuntimeError(f"rotation keys missing from the band: {missing[:8]} ({len(missing)} total)")
    if capture_dir:
        from perseus.impl.magtape import save_rot_steps
        model.set_capture(capture_dir)
        save_rot_steps(capture_dir, inf.fhe.loaded_rot_steps)
        if structure_only:
            inf.fhe.magnitude_suppressed = True
    os.environ["CUDA_VISIBLE_DEVICES"] = cvd
    return model, inf


def load_enc_out(image, model_dir=None):
    """The float64 ViT encoder output (197, 768) of ``image``, for the cross caches / FP64 reference."""
    if model_dir:
        os.environ["VITGPT2_MODEL_DIR"] = str(model_dir)
    enc_store = W.VitGpt2Store("encoder")
    rows = W.image_rows(image)
    _, enc_out = W.encoder_ref(enc_store, rows)
    return np.asarray(enc_out, dtype=np.float64)


def load_xkv(xkv=None, enc_dir=None, image=None):
    """The fake encoder's decrypted cross-cache states (432, N), from ``--xkv`` or ``--enc-dir/<stem>.xkv.npy``."""
    if xkv:
        p = Path(xkv)
    elif enc_dir:
        d = Path(enc_dir)
        if image:
            p = d / f"{Path(image).stem}.xkv.npy"
        else:
            fs = sorted(d.glob("*.xkv.npy"))
            if len(fs) != 1:
                raise SystemExit(f"--enc-dir {enc_dir}: {len(fs)} .xkv.npy files; pass --image or --xkv")
            p = fs[0]
    else:
        return None
    if not p.exists():
        raise SystemExit(f"xkv cache file not found: {p}")
    return np.load(p)


def _parse_entry(s):
    if not s:
        return None
    a, _, b = str(s).partition(":")
    if not b:
        raise SystemExit(f"--entry {s!r}: expected LEVEL:DEG")
    return int(a), int(b)


def _write_json(path, summary):
    if not path:
        return
    os.makedirs(os.path.dirname(os.path.abspath(str(path))), exist_ok=True)
    with open(path, "w") as f:
        json.dump(summary, f, indent=1, default=float)


def _work_dir(a, prefix):
    if getattr(a, "work_dir", None):
        w = str(a.work_dir)
        os.makedirs(w, exist_ok=True)
        return w
    base = os.environ.get("PC_WORK_DIR") or None
    return tempfile.mkdtemp(prefix=prefix, dir=base)


def _fill_twin(model, *, enc_out=None, vecs=None, ref_enc_out=None):
    """Fill the twin's cross caches: ''enc_out'' -> fill_plain; ''vecs'' -> adopt_values; both -> caches from
    vecs (e.g. the fake encoder's xkv) and the reference from enc_out."""
    if vecs is not None:
        model.adopt_values(vecs, n=W.T_VISUAL)
        return "encoder xkv vectors (adopt_values)"
    if enc_out is not None:
        model.fill_plain(enc_out)
        return "float encoder output (fill_plain)"
    raise SystemExit("need --image (float encoder output) or --xkv/--enc-dir (fake encoder caches)")


def _ref(model, enc_out, n_tokens):
    """FP64 greedy tokens and per-step logits; checks weights.greedy (stop_at_eos=False) agrees."""
    toks, lg = generation.reference_steps(model.store, enc_out, n_tokens)
    other = generation.greedy_tokens(model.store, enc_out, n_tokens)
    if toks != other:
        raise RuntimeError(f"reference mismatch: weights.greedy {other} vs reference_steps {toks}")
    return toks, lg


# ── commands ────────────────────────────────────────────────────────────────────────────────────────────────────────

def cmd_fake(a):
    """CPU/fake: plaintext cross caches + 16 fixed steps, checked against FP64 greedy (full 50257 logits)."""
    if not (a.image or a.xkv or a.enc_dir):
        raise SystemExit("fake: need --image and/or --xkv/--enc-dir")
    work = _work_dir(a, "vitgpt2_dec_fake_")
    configs = resolve_configs(a.configs, work, allow_fallback=(not a.require_calibrated))
    model, _inf = build_fake_model(configs, entry=_parse_entry(a.entry), runtime_plan=a.runtime_plan, sets=a.set,
                                   model_dir=a.model_dir)
    enc_out = load_enc_out(a.image, a.model_dir) if a.image else None
    vecs = load_xkv(a.xkv, a.enc_dir, a.image)
    summary = generation.generate_fake(model, enc_out=enc_out, vecs=vecs, ref_enc_out=enc_out,
                                       n_tokens=a.tokens, ref=bool(a.image and not a.no_ref),
                                       keep_logits=False, logits_out=a.debug_logits, log=log)
    summary.update({"configs": configs, "image": a.image, "xkv": a.xkv, "enc_dir": a.enc_dir,
                    "runtime_plan": a.runtime_plan, "entry": a.entry, "work_dir": work})
    _write_json(a.json, summary)
    ok = (not summary.get("comparison")) or bool(summary["comparison"]["all"])
    if summary.get("comparison"):
        c = summary["comparison"]
        log(f"[gen:fake] {c['agree']}/{c['n_compared']} tokens agree; first_divergence {c['first_divergence']}; "
            f"first_token_match {c['first_token_match']}; all_logits_50257 {summary['all_logits_50257']}; "
            f"cutmax_is_argmax {summary['cutmax_is_argmax']}")
    return 0 if ok else 1


def cmd_capture(a):
    """Capture the decoder's plan graphs (blocks 0..n-1, tail, CutMax) at ``capture_pos`` on the CPU twin."""
    if not (a.image or a.xkv or a.enc_dir):
        raise SystemExit("capture: need --image and/or --xkv/--enc-dir (the cross caches must be filled)")
    work = _work_dir(a, "vitgpt2_dec_cap_")
    configs = resolve_configs(a.configs, work, allow_fallback=a.allow_fallback_configs)
    model, _inf = build_fake_model(configs, entry=_parse_entry(a.entry), capture_dir=a.capture_dir,
                                   capture_pos=a.capture_pos, structure_only=a.structure_only,
                                   runtime_plan=a.runtime_plan, sets=a.set, model_dir=a.model_dir)
    enc_plan = a.enc_plan
    model.cross_metas = generation.cross_metas(enc_plan) if enc_plan else None
    enc_out = load_enc_out(a.image, a.model_dir) if a.image else None
    vecs = load_xkv(a.xkv, a.enc_dir, a.image)
    src = _fill_twin(model, enc_out=enc_out, vecs=vecs)
    ref_toks = None
    if a.capture_pos > 0:
        if enc_out is not None:
            ref_toks, _ = _ref(model, enc_out, max(a.tokens, a.capture_pos))
        else:
            log(f"[gen] WARNING: capture_pos {a.capture_pos} without --image: placeholder EOS rows (capture structure "
                f"only; magnitudes are not the real sequence)")
    if ref_toks is not None:
        rows = generation.teacher_rows(model, ref_toks[:a.capture_pos])
    else:
        rows = generation.teacher_rows(model, [model.gen.eot] * max(a.capture_pos, 0))
    argmax = bool(a.argmax)
    extra = {"image": a.image, "xkv": a.xkv, "enc_dir": a.enc_dir, "capture_pos": a.capture_pos,
             "structure_only": a.structure_only, "configs": configs, "runtime_plan": a.runtime_plan,
             "entry": a.entry, "cross_cache_source": src, "enc_plan": enc_plan,
             "cross_metas": [list(m) for m in model.cross_metas] if model.cross_metas else None,
             "n_layers": model.n_layers,
             "blocks": list(range(model.n_layers + 2 if argmax else model.n_layers + 1)),
             "argmax": argmax, "eos": model.gen.eot, "vocab": int(model.vocab),
             "ref_tokens_seen": ref_toks[:a.capture_pos] if ref_toks is not None else None,
             "configs_sha256": _sha256(configs)}
    generation.capture_decoder(model, rows, a.capture_dir, capture_pos=a.capture_pos,
                               structure_only=a.structure_only, argmax=argmax, log=log, extra=extra,
                               logits_out=a.debug_logits)
    return 0


def _sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cmd_planned(a):
    """Planned generation on the device: cross-cache import (limbs) or plaintext caches, 16 fixed steps."""
    if a.compile_only:
        return _cmd_compile(a)
    if not a.image:
        raise SystemExit("planned: --image is required (the FP64 reference and the encoder run on it)")
    work = _work_dir(a, "vitgpt2_dec_plan_")
    configs = resolve_configs(a.configs, work, allow_fallback=a.allow_fallback_configs)
    model, _inf = build_fake_model(configs, entry=_parse_entry(a.entry), runtime_plan=a.plan, sets=a.set,
                                   model_dir=a.model_dir)
    # the twin records the encoder plan's handed metadata (its xkv_metas.json) and the fixed reference rows
    enc_plan = a.enc_plan
    model.cross_metas = generation.cross_metas(enc_plan) if enc_plan else None
    enc_out = load_enc_out(a.image, a.model_dir)
    ref_toks, ref_logits = _ref(model, enc_out, a.tokens)
    vecs = load_xkv(a.xkv, a.enc_dir, a.image)
    src = _fill_twin(model, enc_out=enc_out, vecs=vecs)
    rows = generation.teacher_rows(model, ref_toks[:a.tokens])
    secret = generation.client_secret() if enc_plan else None
    result = generation.run_planned(model, a.plan, rows, work, enc_plan=enc_plan, image=a.image, device=a.device,
                                    n_new=a.tokens, entry=_parse_entry(a.entry), debug=False, secret=secret,
                                    log=log, pt_rows=a.pt_rows, stc_cache=a.stc_cache)
    summary = generation.finish_planned(result, model, rows, n_new=a.tokens, ref=ref_toks, ref_logits=ref_logits,
                                        log=log, debug_check=a.debug, logits_out=a.debug_logits)
    summary.update({"configs": configs, "plan": a.plan, "enc_plan": enc_plan, "image": a.image,
                    "cross_cache_source": src, "cache_transport": "limbs" if enc_plan else "plaintext",
                    "entry": a.entry, "work_dir": work, "configs_sha256": _sha256(configs)})
    _write_json(a.json, summary)
    c = summary.get("comparison", {})
    ok = bool(c.get("all"))
    log(f"[gen] {c.get('agree', 0)}/{c.get('n_compared', 0)} tokens agree; first_divergence "
        f"{c.get('first_divergence')}; first_token_match {c.get('first_token_match')}; all_logits_50257 "
        f"{summary['all_logits_50257']}; cutmax_is_argmax {summary['cutmax_is_argmax']}; "
        f"median server {np.median(summary['server_s']):.2f}s/token")
    return 0 if ok else 1


def _cmd_compile(a):
    """Record + compile the decoder plan on the CPU twin (no device, no keygen beyond the compile's)."""
    if not a.image and not (a.xkv or a.enc_dir):
        raise SystemExit("compile-only: need --image and/or --xkv/--enc-dir to fill the twin's cross caches")
    work = _work_dir(a, "vitgpt2_dec_compile_")
    configs = resolve_configs(a.configs, work, allow_fallback=a.allow_fallback_configs)
    model, _inf = build_fake_model(configs, entry=_parse_entry(a.entry), runtime_plan=a.plan, sets=a.set,
                                   model_dir=a.model_dir)
    enc_plan = a.enc_plan
    model.cross_metas = generation.cross_metas(enc_plan) if enc_plan else None
    enc_out = load_enc_out(a.image, a.model_dir) if a.image else None
    vecs = load_xkv(a.xkv, a.enc_dir, a.image)
    src = _fill_twin(model, enc_out=enc_out, vecs=vecs)
    ref_toks = _ref(model, enc_out, a.tokens)[0] if enc_out is not None else None
    rows = generation.teacher_rows(model, ref_toks[:a.tokens] if ref_toks is not None else [model.gen.eot] * a.tokens)
    secret = generation.client_secret() if enc_plan else None
    t0 = time.time()
    result = generation.run_planned(model, a.plan, rows, work, enc_plan=enc_plan, image=a.image,
                                    device=a.device, n_new=a.tokens, entry=_parse_entry(a.entry), debug=False,
                                    secret=secret, log=log, compile_only=True, pt_rows=a.pt_rows,
                                    stc_cache=a.stc_cache)
    run = result["run"]
    out = {"mode": "compile-only", "plan": a.plan, "configs": configs, "work_dir": work, "image": a.image,
           "cross_cache_source": src, "entry": a.entry, "enc_plan": enc_plan,
           "n_progs": len(run.progs), "labels": list(run.labels),
           "n_fixed_per_block": [len(model.fixed_cache_keys(b)) for b in range(model.n_layers)],
           "bootstraps": {lab: int(p.n_bootstraps) for lab, p in run.progs.items()},
           "wall_s": time.time() - t0}
    _write_json(a.json, out)
    log(f"[gen] compile-only OK: {out['n_progs']} programs, labels {out['labels']}; bootstraps "
        f"{out['bootstraps']}; work {work}")
    return 0


# ── CLI ─────────────────────────────────────────────────────────────────────────────────────────────────────────────

def _common(p):
    p.add_argument("--configs", default=None, help="decoder configs JSON (default: the experiment's calibrated config)")
    p.add_argument("--model-dir", default=None, help="official model dir (default: VITGPT2_MODEL_DIR or the server path)")
    p.add_argument("--runtime-plan", default=DEFAULT_RUNTIME_PLAN,
                   help="fake/capture: take the runtime switches from this plan dir (default: eager defaults)")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="session env override")
    p.add_argument("--json", default=None, help="write a sanitized JSON summary here")
    p.add_argument("--work-dir", default=None)


def build_parser():
    ap = argparse.ArgumentParser(prog="decoder_runner", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("fake", help="CPU twin: plaintext cross caches + 16 fixed steps vs FP64 greedy")
    f.add_argument("--image", default=None)
    f.add_argument("--xkv", default=None, help="fake encoder cross-cache file (.xkv.npy, 432 x N)")
    f.add_argument("--enc-dir", default=None, help="directory of <image_stem>.xkv.npy files")
    f.add_argument("--tokens", type=int, default=W.MAX_NEW)
    f.add_argument("--entry", default=None, help="LEVEL:DEG block-0 entry (for a forced-entry twin)")
    f.add_argument("--no-ref", action="store_true", help="skip the FP64 comparison")
    f.add_argument("--require-calibrated", action="store_true", help="refuse fallback configs")
    f.add_argument("--debug-logits", default=None, metavar="NPZ", help="dump per-step logits (lg_<pos>, ref_<pos>)")
    _common(f)

    c = sub.add_parser("capture", help="capture the decoder plan graphs on the CPU twin")
    c.add_argument("--image", default=None)
    c.add_argument("--xkv", default=None)
    c.add_argument("--enc-dir", default=None)
    c.add_argument("--enc-plan", default=None, help="encoder plan dir: adopt its xkv_metas.json cross-cache metadata")
    c.add_argument("--capture-dir", default=DEFAULT_CAPTURE_DIR)
    c.add_argument("--capture-pos", type=int, default=0)
    c.add_argument("--tokens", type=int, default=W.MAX_NEW, help="ref tokens computed for teacher rows up to capture-pos")
    c.add_argument("--entry", default=None)
    c.add_argument("--argmax", dest="argmax", action="store_true", default=True,
                   help="capture CutMax too (default; plan's block n_layers+1)")
    c.add_argument("--no-argmax", dest="argmax", action="store_false", help="capture only the blocks and the tail")
    c.add_argument("--structure-only", action="store_true", help="skip magnitude decrypts (fill later)")
    c.add_argument("--debug-logits", default=None, metavar="NPZ", help="dump per-position logits of the capture run")
    c.add_argument("--allow-fallback-configs", action="store_true",
                   help="allow the uncalibrated fallback configs (fake plumbing only; not for real plans)")
    _common(c)

    p = sub.add_parser("planned", help="planned device run: imported limbs or plaintext cross caches, 16 steps")
    p.add_argument("--image", default=None, help="image (required except for --compile-only with --xkv)")
    p.add_argument("--plan", required=True, help="decoder plan dir (blocks 0..13 + block_0_feedback)")
    p.add_argument("--enc-plan", default=None, help="encoder plan dir (XKV_METAS is read here); imports its limbs")
    p.add_argument("--xkv", default=None, help="fake encoder .xkv.npy for the twin's cross caches (optional)")
    p.add_argument("--enc-dir", default=None)
    p.add_argument("--tokens", type=int, default=W.MAX_NEW)
    p.add_argument("--entry", default=None, help="LEVEL:DEG forced entry for every token (default: fresh prompt row)")
    p.add_argument("--device", type=int, default=None)
    p.add_argument("--pt-rows", type=int, default=28)
    p.add_argument("--stc-cache", type=int, default=8)
    p.add_argument("--compile-only", action="store_true", help="record + compile on CPU, no device")
    p.add_argument("--allow-fallback-configs", action="store_true")
    p.add_argument("--debug", action="store_true", help="log per-position device top-k vs float top-k")
    p.add_argument("--debug-logits", default=None, metavar="NPZ",
                   help="dump per-step logits (lg_<pos>) and FP64 references (ref_<pos>)")
    _common(p)

    k = sub.add_parser("compile", help="alias of 'planned --compile-only'")
    k.add_argument("--image", default=None)
    k.add_argument("--plan", required=True)
    k.add_argument("--enc-plan", default=None)
    k.add_argument("--xkv", default=None)
    k.add_argument("--enc-dir", default=None)
    k.add_argument("--tokens", type=int, default=W.MAX_NEW)
    k.add_argument("--entry", default=None)
    k.add_argument("--device", type=int, default=None)
    k.add_argument("--pt-rows", type=int, default=28)
    k.add_argument("--stc-cache", type=int, default=8)
    k.add_argument("--compile-only", action="store_true", default=True)
    k.add_argument("--allow-fallback-configs", action="store_true")
    k.add_argument("--debug", action="store_true")
    _common(k)
    return ap


def main(argv=None):
    ap = build_parser()
    a = ap.parse_args(argv)
    if a.cmd == "fake":
        return cmd_fake(a)
    if a.cmd == "capture":
        return cmd_capture(a)
    if a.cmd == "planned":
        return cmd_planned(a)
    if a.cmd == "compile":
        a.compile_only = True
        return cmd_planned(a)
    return 2


if __name__ == "__main__":
    sys.exit(main())
