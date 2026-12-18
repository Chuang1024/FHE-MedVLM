#!/usr/bin/env python3
"""Build the public RMSNorm plan for the norm1 input of the partial block-0 chain.

Norm1 input variance spans 0.0044..0.87 on the calibration split.  The plan
uses a prior safety interval [cal_min*0.85, cal_max*1.20], degree 44 Chebyshev
seed and one Newton step (~1e-5 relative rsqrt error); this keeps test and
holdout2 values inside the interval without tuning on them.
"""
import argparse, hashlib, json, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.adaptive_column_fhe import spec, fit as fitlib


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--capture", required=True, help="main capture dir")
    ap.add_argument("--capture-holdout", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--degree", type=int, default=44)
    ap.add_argument("--newton", type=int, default=1)
    ap.add_argument("--low-margin", type=float, default=0.85)
    ap.add_argument("--high-margin", type=float, default=1.20)
    a = ap.parse_args(argv)
    d = np.load(Path(a.capture) / "block0.npz")
    roles = np.array([str(r) for r in d["image_roles"]])
    cal = roles == "calibration"
    X1 = d["block_in"].astype(np.float64)
    z = np.mean(X1 * X1, axis=-1) + spec.EPS
    z_cal = z[cal]
    zmin = float(z_cal.min()) * a.low_margin
    zmax = float(z_cal.max()) * a.high_margin
    coeffs = fitlib.cheb_fit_rsqrt(zmin, zmax, a.degree)

    def stats(zz):
        r = fitlib.cheb_eval(coeffs, zz, zmin, zmax)
        for _ in range(a.newton):
            r = r * (3.0 - zz * r * r) / 2.0
        rel = np.abs(r - 1.0 / np.sqrt(zz)) / (1.0 / np.sqrt(zz))
        return {"z_min": float(zz.min()), "z_max": float(zz.max()),
                "out_of_range": int(((zz < zmin) | (zz > zmax)).sum()),
                "rsqrt_rel_max": float(rel.max()),
                "rsqrt_rel_p999": float(np.quantile(rel, 0.999))}

    out = {
        "schema": "adaptive_column_fhe.block0_partial_plan.v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "norm1_rms": {"kind": "chebyshev_rsqrt", "zmin": zmin, "zmax": zmax,
                      "degree": a.degree, "coeffs": coeffs, "newton": a.newton,
                      "eps": spec.EPS, "mean_features": spec.INPUT,
                      "cal_z_min": float(z_cal.min()), "cal_z_max": float(z_cal.max()),
                      "fit_margin": [a.low_margin, a.high_margin]},
        "ranges": {"calibration": stats(z_cal),
                   "validation": stats(z[roles == "validation"]),
                   "test": stats(z[roles == "test"])},
        "window_order_note": "native taps are in window order; processor order = window[argsort(patch_order)]",
        "patch": "visual.patch_embed.proj.weight reshaped (1280,1176), applied to official pixel_values (C,T,H,W)",
        "qkv": "visual.blocks.0.attn.qkv.weight/bias applied to norm1 output",
        "source_capture_manifest_sha256": hashlib.sha256(
            (Path(a.capture) / "manifest.json").read_bytes()).hexdigest(),
    }
    if a.capture_holdout and (Path(a.capture_holdout) / "block0.npz").exists():
        dh = np.load(Path(a.capture_holdout) / "block0.npz")
        Xh = dh["block_in"].astype(np.float64)
        zh = np.mean(Xh * Xh, axis=-1) + spec.EPS
        out["ranges"]["holdout2"] = stats(zh)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({"zmin": zmin, "zmax": zmax, "degree": a.degree,
                      "newton": a.newton, "ranges": out["ranges"]}, indent=1))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
