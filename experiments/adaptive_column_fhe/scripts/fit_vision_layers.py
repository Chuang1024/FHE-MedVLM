#!/usr/bin/env python3
"""Fit vision configs for blocks 0..L-1 from a capture_layers.npz.

Uses only the calibration split.  Window blocks use T=64 softmax rows;
full-attention blocks (7,15,23,31) use T=256 rows.
"""
import argparse, json, sys, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from route_a.qwen25vl.vision import placeholder_configs
from perseus.examples.llama.calibrate import fit_norm, fit_silu, fit_softmax_llama, softmax_knobs
from perseus.impl.config import load_configs

FULLATT = {7, 15, 23, 31}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--capture", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--role", default="calibration")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    d = np.load(Path(a.capture) / "layers.npz")
    roles = np.array([str(r) for r in d["image_roles"]])
    cal = roles == a.role
    N = a.layers
    cfg = placeholder_configs(n_layers=N)
    args = SimpleNamespace(center_target=12.0, norm_absmax_margin=1.25, inv_y_max=3.0,
                           norm_safety=2.0, norm_err=1e-5)
    # Later blocks can have a narrow RMS range where the default degree-31
    # chain misses 1e-5; relax the target stepwise and report the fitted error.
    norm_targets = [1e-5, 2e-5, 5e-5, 1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 5e-3, 1e-2]
    knobs = softmax_knobs()
    knobs.range_margin = 0.3
    knobs.decode_window = None
    for b in range(N):
        t0 = time.time()
        x1 = d[f"norm1_in_{b}"][cal].astype(np.float64)
        x2 = d[f"norm2_in_{b}"][cal].astype(np.float64)
        def fit_rms(x):
            ms = (x * x).mean(-1).reshape(-1)
            am = np.abs(x).max(-1).reshape(-1)
            last = None
            for target in norm_targets:
                args.norm_err = target
                try:
                    fit = fit_norm(ms, am, 1e-6, args)
                    return fit, target
                except RuntimeError as exc:
                    last = exc
            raise last
        (n1, t1), (n2, t2) = fit_rms(x1), fit_rms(x2)
        gmax = float(d[f"gate_absmax_{b}"][cal].max())
        silu = fit_silu(gmax, 1.5, 31, 27)
        rows = d[f"scores_{b}"][cal].astype(np.float64)
        T = rows.shape[-1]
        rows = rows.reshape(-1, T)  # (n_cal*rows_per_image, T)
        rng = np.random.default_rng(a.seed + b)
        if len(rows) > 16384:
            rows = rows[rng.choice(len(rows), 16384, replace=False)]
        sm = fit_softmax_llama(rows, np.full(len(rows), T - 1, dtype=np.int64), T, knobs,
                               safety=2.0, target=1e-5, kc_max=T)
        cfg["norm"][f"transformer.h.{b}.ln_1"] = n1
        cfg["norm"][f"transformer.h.{b}.ln_2"] = n2
        cfg["softgelu"][f"transformer.h.{b}.mlp.act"] = silu
        cfg["softmax"][f"transformer.h.{b}.attn"] = sm
        print(f"[fit] block {b} T={T} norm {n1['fit_err']:.2e}/{n2['fit_err']:.2e} (target {t1:g}/{t2:g}) "
              f"silu gmax {gmax:.3f} err {silu['fit_err_max']:.2e} "
              f"sm clip [{sm['clip_lo']:.2f},{sm['clip_hi']:.2f}] "
              f"d1/d2 {sm['delta1']}/{sm['delta2']} ({time.time()-t0:.1f}s)", flush=True)
    cfg["meta"] = {"placeholder": False,
                   "source": f"fitted on {a.capture} role={a.role} ({int(cal.sum())} images), blocks 0..{N-1}",
                   "note": "merger ln_f/gelu still placeholders; full-attention blocks fitted at T=256"}
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(cfg, indent=1))
    loaded = load_configs(out)
    for b in range(N):
        loaded.block(b)
    print("wrote", out, "parse ok", flush=True)


if __name__ == "__main__":
    main()
