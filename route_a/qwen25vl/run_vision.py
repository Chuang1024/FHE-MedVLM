"""Qwen2.5-VL vision scaffold: CPU fake capture, magnitude fill, planned compile/run.

Server-side only (needs the compiled `perseus._pc`; run it with the Perseus venv).
The Windows workstation where this was written cannot import Perseus's fake
recorder, so this file is **syntax-checked only**; the first run is the CPU fake
capture below and may need a small iteration on rotation keys / mask shapes.

Typical sequence (from `work/route_a/repo`, with `$P` the Perseus venv python):

    # 0. structural capture on the CPU fake twin (no GPU): stem + block0 (window
    #    fallback) [+ block7 fullatt when --layers 8 ...]; synthetic weights and
    #    PLACEHOLDER configs are enough to prove the op stream.  Explicitly
    #    marked placeholder: no accuracy claim.
    $P -m route_a.qwen25vl.run_vision --fake --capture $RUN/graphs/qwen_vis_l8 \
        --layers 8 --synthetic --placeholder-configs --structure-only

    # 1. fill magnitudes from the same fake forward (needed by the planner)
    $P -m route_a.qwen25vl.run_vision --mags $RUN/graphs/qwen_vis_l8 --layers 8 \
        --synthetic --placeholder-configs

    # 2. real weights + fitted configs: capture WITH magnitudes and compare hidden
    #    against the NumPy reference at the end (do NOT pass --structure-only with
    #    --check: suppressed magnitudes make the comparison meaningless)
    $P -m route_a.qwen25vl.run_vision --fake --capture $RUN/graphs/qwen_vis \
        --layers 32 --checkpoint $CKPT --configs $CFG_VISION --check

    # 3. plan (CPU): copy shapes/recipe from the ViT plan, 32 blocks, tH=256 (not
    #    512); then compile+run on the GPU (lead).  --graphs conflicts with
    #    PC_PCMM_WEIGHTS_PER_PROGRAM=1; the vision tower does not need pooling.
    $P -m route_a.qwen25vl.run_vision --plan bootstrap_placements/qwen_vision \
        --layers 32 --checkpoint $CKPT --configs $CFG_VISION --compile-only
    $P -m route_a.qwen25vl.run_vision --plan bootstrap_placements/qwen_vision \
        --layers 32 --checkpoint $CKPT --configs $CFG_VISION --check

Everything that is *not* calibrated yet is a PLACEHOLDER: synthetic weights,
cloned Llama/ViT config coefficients, `PF_PCMM_SHIFT=0`.  Never report accuracy
from those runs; use them only to prove structure/memory/rotation keys.  Real
accuracy needs (a) real `visual.*` weights, (b) vision configs fitted on
synthetic calibration images (design §3), (c) `pcmm_calib.json` from the fake
`PF_PCMM_CALIB` pass.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np


def _parse_set(items):
    return {k: v for k, v in (s.split("=", 1) for s in items)}


def _runtime(plan=None, sets=()):
    from perseus.examples.gpt2 import env
    from .vision import VISION_RUNTIME
    if plan:
        from perseus._paths import resolve
        rt = dict(env.plan_runtime(resolve(plan), "n32"))
    else:
        rt = dict(VISION_RUNTIME)
    rt.update(_parse_set(sets))
    return rt


def _export_env(rt, capture=None, hide_gpu=True):
    """Set the process env the impl modules read (`PF_*`, `PC_*`, BTS) and the
    fake session's contract env; fakecap's Shadow then mirrors the real session.
    ``hide_gpu=False`` for the planned GPU run (the twin still uses the fake core;
    only the device run needs the GPU visible)."""
    from perseus.examples.gpt2 import env
    from perseus.impl import fakecap
    over = dict(rt)
    env.export_env(None, chain="n32", CKKS_COMPLEX="1", **over)
    fakecap.session_env(env.ENV, {"CKKS_COMPLEX": "1", **over})
    if hide_gpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if capture:
        os.environ["FHE_GRAPH_DIR"] = str(capture)


def _configs(a, run_dir):
    from .vision import load_vision_configs, write_placeholder_configs
    if a.configs:
        return load_vision_configs(a.configs), a.configs, False
    path = os.path.join(run_dir, "placeholder_configs.json")
    write_placeholder_configs(path, n_layers=a.layers)
    return load_vision_configs(path), path, True


def _load_rows(a):
    from . import positions, vision_ref
    plan = positions.window_plan((1, 16, 16))
    if a.patch_rows:
        rows_proc = np.load(a.patch_rows)
    else:
        rows_proc = vision_ref.synthetic_patch_rows(seed=a.seed)
    rows_win = rows_proc[plan.patch_order]          # public window permutation (client side)
    return rows_proc, rows_win, plan


def _store(a):
    from . import vision_ref
    if a.checkpoint:
        from pathlib import Path
        ck = Path(a.checkpoint)
        if (ck / "manifest.json").exists() and (ck / "tensors").is_dir():
            # the local BF16 + manifest cache used by the column-packed experiments
            from experiments.adaptive_column_fhe.vision_capture import LocalVisionWeights
            return LocalVisionWeights(ck)
        return vision_ref.SafetensorsVisionWeights(a.checkpoint)
    return vision_ref.SyntheticVisionWeights(seed=a.seed)


def _rotation_steps(all_steps=False):
    from .vision import vision_dims, vision_rot_steps
    d = vision_dims()
    if all_steps:
        return list(range(1, d.N))
    return vision_rot_steps(d)


def _compare(h, ref, label, placeholder):
    d = np.asarray(h, dtype=np.float64) - np.asarray(ref, dtype=np.float64)
    mx = float(np.abs(d).max())
    denom = max(float(np.abs(ref).max()), 1e-30)
    rel = mx / denom
    msg = (f"[vision] {label}: max|err|={mx:.3g} rel={rel:.3g} |ref|max={denom:.3g}")
    if placeholder:
        msg += "  [PLACEHOLDER configs/weights: not an accuracy result]"
    print(msg, flush=True)
    return {"max_abs": mx, "rel": rel, "ref_max": denom, "placeholder": bool(placeholder)}


def _build_model(a, inf, store, cfgs, core, n_layers):
    from .vision import QwenVisionPrefill
    return QwenVisionPrefill(inf, store, cfgs, core=core, n_layers=n_layers, profile=a.profile)


def _fake_capture(a, rows_proc, rows_win, store, cfgs, placeholder):
    from perseus.impl import fakecap
    from perseus.impl.magtape import save_rot_steps
    from .vision import vision_dims
    d = vision_dims()
    rot = _rotation_steps(a.all_rot_steps)
    _, inf = fakecap.make_session(d, rot)
    model = _build_model(a, inf, store, cfgs, fakecap.core, a.layers)
    if a.capture:
        model.set_capture(a.capture)
        save_rot_steps(a.capture, inf.fhe.loaded_rot_steps)
        if a.structure_only:
            inf.fhe.magnitude_suppressed = True
    t0 = time.time()
    tap_names = [int(s) for s in os.environ.get("VISION_TAPS", "").split(",") if s.strip()]
    on_block = None
    if tap_names:
        from perseus.impl import prefill as _pf
        tap_dir = a.capture or "."

        def on_block(b, x, _dt):
            if b in tap_names:
                chb = _pf.Chunks(len(rows_win), model.blocks_obj.t, bidir=True, keys=len(rows_win))
                hb = model.hidden(x, chb)
                np.save(os.path.join(tap_dir, f"hidden_b{b}.npy"), hb)
                print(f"[vision] tap b{b} {hb.shape}", flush=True)
    Xs, ch, rec = model.prefill(rows_win, on_block=on_block)
    dt = time.time() - t0
    print(f"[vision] fake capture {a.capture}: {a.layers} blocks, {len(inf.fhe.loaded_rot_steps)} rotation keys, "
          f"{dt:.1f}s", flush=True)
    h = model.hidden(Xs, ch)
    model.close()
    if a.check:
        from . import vision_ref
        # reference takes the processor-order rows and returns window-order hidden
        ref = vision_ref.vision_forward(rows_proc, store, layers=a.layers, merger=False)["window_order"]
        _compare(h, ref, "hidden(window order)", placeholder)
    if a.out:
        np.save(a.out, h)
        print(f"[vision] wrote {a.out} {h.shape}", flush=True)
    return 0


def _fake_mags(a, rows_win, store, cfgs):
    from perseus.impl import fake, magtape
    from .vision import vision_dims
    d = vision_dims()
    if not a.graph_dir:
        raise SystemExit("--mags needs the graph dir argument")
    rot = magtape.load_rot_steps(a.graph_dir, d.N)
    fhe, inf = fake.make_fake(N=d.N, hid=d.hid, dim=d.dim, H=d.H, H_real=d.H_real, E=d.E, E_real=d.E_real,
                              rot_steps=rot, complex_payload=True)
    model = _build_model(a, inf, store, cfgs, fake.core, a.layers)
    tape = magtape.attach(fhe, inf)
    tapes = magtape.tape_stages(model, tape, 0)
    t0 = time.time()
    model.prefill(rows_win)
    print(f"[vision] fake tape: {len(tapes)} stages, {sum(map(len, tapes.values()))} records, {time.time() - t0:.0f}s",
          flush=True)
    magtape.fill_dir(a.graph_dir, tapes)
    return 0


def _planned(a, rows_win, rows_proc, store, cfgs, placeholder):
    from perseus import _pc
    from perseus._paths import resolve
    from perseus.examples.bert.planned import plan_config
    from perseus.impl import fakecap
    from .vision import vision_dims
    from .vision_planned import QwenVisionPlannedPrefill
    plan = resolve(a.plan)
    d = vision_dims()
    rt = _runtime(plan, a.set)
    _export_env(rt, hide_gpu=False)
    # the plan's PCMM calibration, if the plan dir carries one (ViT/Llama convention)
    cal = os.path.join(plan, "pcmm_calib.json")
    if os.path.exists(cal) and not os.environ.get("PF_PCMM_CALIB_IN"):
        os.environ["PF_PCMM_CALIB_IN"] = cal
    rot = _rotation_steps(a.all_rot_steps)
    _, inf = fakecap.make_session(d, rot)
    model = _build_model(a, inf, store, cfgs, fakecap.core, a.layers)
    keys = _pc.KeySource.generate([], conj=True, layout=a.key_layout)
    work = a.work_dir or os.path.join(os.environ.get("PC_WORK_DIR", "/tmp"), f"qwen_vis_{os.getpid()}")
    run = QwenVisionPlannedPrefill(model, plan, plan_config(plan, a.graphs), keys, work_dir=work,
                                   pt_rows=a.pt_rows, stc_cache=a.stc_cache,
                                   schedule=os.environ.get("VISION_SCHEDULE", "siblings"),
                                   log=lambda m: print(m, flush=True))
    t0 = time.time()
    run.prepare(rows_win)
    print(f"[vision] compiled {len(run.progs)} blocks: record {run.record_s:.1f}s compile {run.compile_s:.1f}s "
          f"({time.time() - t0:.0f}s)", flush=True)
    if a.compile_only:
        return 0
    run.setup(rows_win)
    t1 = time.time()
    vals = run.input_values(rows_win)
    run.run(vals=vals)
    run.fhe.device_sync()
    wall = time.time() - t1
    h = run.hidden()
    print(f"[vision] planned run {wall:.1f}s; hidden {h.shape}", flush=True)
    if a.check:
        from . import vision_ref
        ref = vision_ref.vision_forward(rows_proc, store, layers=a.layers, merger=False)["window_order"]
        _compare(h, ref, "planned hidden(window order)", placeholder)
    if a.out:
        np.save(a.out, h)
    run.close()
    model.close()
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="Qwen2.5-VL vision scaffold: fake capture / mags / planned run")
    ap.add_argument("--fake", action="store_true", help="CPU fake twin (structure capture; no GPU)")
    ap.add_argument("--mags", metavar="GRAPH_DIR", default=None, help="fill a structure capture's magnitudes")
    ap.add_argument("--capture", default=None, help="graph dir for --fake")
    ap.add_argument("--structure-only", action="store_true", help="--fake: do not record magnitudes")
    ap.add_argument("--plan", default=None, help="planned run: plan dir (bootstrap_placements/<name>)")
    ap.add_argument("--compile-only", action="store_true", help="planned: record+compile on CPU then stop")
    ap.add_argument("--graphs", action="store_true", help="planned: CUDA graphs (incompatible with PCMM pooling)")
    ap.add_argument("--work-dir", default=None)
    ap.add_argument("--configs", default=None, help="vision configs.json (GPT-2-keyed); omit -> PLACEHOLDER")
    ap.add_argument("--placeholder-configs", action="store_true", help="explicitly use cloned placeholder configs")
    ap.add_argument("--checkpoint", default=None, help="checkpoint dir for real visual.* tensors")
    ap.add_argument("--synthetic", action="store_true", help="synthetic weights (structure only)")
    ap.add_argument("--patch-rows", default=None, help=".npy (256,588) processor-order patch rows")
    ap.add_argument("--layers", type=int, default=32, help="number of vision blocks (1, 8, 32 ...)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--check", action="store_true", help="compare hidden with the NumPy vision reference")
    ap.add_argument("--out", default=None, help="save hidden rows (.npy)")
    ap.add_argument("--all-rot-steps", action="store_true", help="fake only: load every rotation key (debug)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--key-layout", choices=("dense", "packed"), default="packed")
    ap.add_argument("--pt-rows", type=int, default=28)
    ap.add_argument("--stc-cache", type=int, default=8)
    ap.add_argument("--profile", action="store_true")
    a = ap.parse_args(argv)
    if a.mags:
        a.graph_dir = a.mags
    elif a.fake:
        a.graph_dir = a.capture
    elif a.plan:
        a.graph_dir = None
    else:
        raise SystemExit("choose one of --fake --capture DIR, --mags DIR, or --plan DIR")
    if a.check and a.structure_only:
        print("[vision] NOTE: --check compares values, which --structure-only suppresses; recording magnitudes",
              flush=True)
        a.structure_only = False

    # configs: explicit real configs, else placeholders (marked)
    run_dir = a.work_dir or os.path.join(os.environ.get("PC_WORK_DIR", "/tmp"), f"qwen_vis_cfg_{os.getpid()}")
    os.makedirs(run_dir, exist_ok=True)
    cfgs, cfg_path, placeholder = _configs(a, run_dir)
    if placeholder:
        print(f"[vision] PLACEHOLDER configs: {cfg_path} (cloned from Llama/ViT, NOT calibrated for Qwen; "
              f"structure only)", flush=True)
    if a.synthetic or not a.checkpoint:
        print("[vision] synthetic weights (structure only, NOT accuracy)", flush=True)
        placeholder = placeholder or True
    store = _store(a)
    rows_proc, rows_win, plan = _load_rows(a)

    if a.mags:
        rt = _runtime(None, a.set)
        if not a.configs:
            rt.setdefault("PF_PCMM_SHIFT", "0")
        _export_env(rt)
        return _fake_mags(a, rows_win, store, cfgs)
    if a.fake:
        rt = _runtime(None, a.set)
        if not a.configs:
            rt.setdefault("PF_PCMM_SHIFT", "0")        # placeholder: no pcmm_calib.json yet
        _export_env(rt, a.capture)
        n_full = len([b for b in range(a.layers) if b in (7, 15, 23, 31)])
        print(f"[vision] configs={cfg_path} placeholder={placeholder} layers={a.layers} "
              f"(fullatt blocks in range: {n_full}; window mode: 4xT=64 fallback)", flush=True)
        return _fake_capture(a, rows_proc, rows_win, store, cfgs, placeholder)
    return _planned(a, rows_win, rows_proc, store, cfgs, placeholder)


if __name__ == "__main__":
    sys.exit(main())
