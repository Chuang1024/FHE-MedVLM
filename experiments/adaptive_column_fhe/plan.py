"""Build and freeze the public approximation plan for the block-0 FFN.

Planning data are the 16 calibration and 4 validation synthetic images captured
by ``vision_capture.py``.  The 4 test images are never read here.  For each
variant the plan fixes, before any ciphertext run:

  * the hidden-channel permutation (identity or range-sorted),
  * per-package SiLU intervals and polynomial coefficients,
  * per-package degrees (uniform or greedy per-package on validation F/Y),
  * the RMSNorm rsqrt polynomial and Newton count.

Variants:
  B  hybrid column packing, original channel order, uniform SiLU degree
  C  hybrid column packing, original channel order, per-package degrees
  D  hybrid column packing, range-sorted order, per-package degrees
  D0 range-sorted order, uniform degree (control separating order from degree)
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from . import fit as fitlib
from . import layout, spec

CANDIDATES = (2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32)
# Frozen validation gates (decided on validation only; test remains held out).
TARGETS = {"F_rel_l2": 2.0e-3, "F_max_abs": 0.10,
           "Y_rel_l2_per_image": 5.0e-3, "silu_max_abs": 5.0e-2}
# Chebyshev rsqrt degree 28: 7.1e-5 relative error on the calibration interval,
# depth ~7 levels; no Newton iteration is needed at this accuracy.
RMS_DEGREE = 28
RMS_NEWTON = 0
RMS_MARGIN = 0.01


def load_capture(capture_dir: Path):
    d = np.load(Path(capture_dir) / "block0.npz")
    man = json.loads((Path(capture_dir) / "manifest.json").read_text())
    roles = np.array([str(r) for r in d["image_roles"]])
    names = [str(x) for x in d["image_names"]]
    return d, man, roles, names


def rms_plan_from_calibration(X, cal_mask, degree=RMS_DEGREE, newton=RMS_NEWTON,
                              margin=RMS_MARGIN):
    z = np.mean(X[cal_mask] ** 2, axis=-1) + spec.EPS
    zmin = float(z.min()) * (1.0 - margin)
    zmax = float(z.max()) * (1.0 + margin)
    coeffs = fitlib.cheb_fit_rsqrt(zmin, zmax, degree)
    return {"kind": "chebyshev_rsqrt", "zmin": zmin, "zmax": zmax,
            "degree": int(degree), "coeffs": coeffs, "newton": int(newton),
            "eps": spec.EPS, "mean_features": spec.INPUT,
            "cal_z_range": [float(z.min()), float(z.max())],
            "margin": margin}


def package_ranges(G_plan, order, margin=1.02):
    """Per-package gate radius from the planning set, symmetric [-R, R]."""
    Gp = G_plan[:, :, np.asarray(order)]
    r = []
    for k in range(spec.H_PACKS):
        block = Gp[:, :, k * spec.P:(k + 1) * spec.P]
        r.append(float(np.abs(block).max()) * margin)
    return r


def fit_variant(G_cal, U_cal, G_plan, order, degrees_by_pkg, radii, margin=1.02):
    """Fit all packages; ``degrees_by_pkg`` is a single int or a per-package list."""
    order = np.asarray(order)
    packs = []
    degs = ([int(degrees_by_pkg)] * spec.H_PACKS if isinstance(degrees_by_pkg, (int, np.integer))
            else [int(d) for d in degrees_by_pkg])
    if radii is None:
        radii = package_ranges(G_plan, order, margin)
    for k in range(spec.H_PACKS):
        grp = order[k * spec.P:(k + 1) * spec.P]
        packs.append(fitlib.fit_silu_package(G_cal[:, :, grp], degs[k], r=radii[k]))
    return {"order": order.tolist(), "packages": packs, "degree": degs,
            "radii": radii, "margin": margin}


def _pkg_contrib(S_pack, U_pack, Wd_pack):
    """(n, M, 1280) contribution of one hidden package to F (bias excluded)."""
    return np.einsum("nth,nh->nt", S_pack * U_pack, Wd_pack[:, :]) * 0.0  # placeholder never used


def f_contributions(S, U, Wd, order):
    """Per-package F contribution: (n, M, 1280) for each of the 27 packages."""
    out = []
    order = np.asarray(order)
    for k in range(spec.H_PACKS):
        grp = order[k * spec.P:(k + 1) * spec.P]
        out.append(np.einsum("nth,oh->nto", S[:, :, grp] * U[:, :, grp], Wd[:, grp]))
    return out


def plan_metrics(x, weights, order, packs, rms_plan, exact, masks=None):
    """Plaintext mirror metrics for a fixed plan (G/S compared in plan order)."""
    res = fitlib.eval_ffn_with_packages(x, weights, order, packs, spec.P, rms_plan=rms_plan)
    order = np.asarray(order)
    out = {
        "F": layout.error_metrics(res["F"], exact["F"]),
        "Y": layout.error_metrics(res["Y"], exact["Y"]),
        "G": layout.error_metrics(res["G"], exact["G"][:, :, order]),
        "S": layout.error_metrics(res["S"], exact["S"][:, :, order]),
    }
    # per-image Y relative L2 (the exploratory 1% gate is per image)
    n = x.shape[0]
    y_rel = []
    for i in range(n):
        y_rel.append(float(np.linalg.norm(res["Y"][i] - exact["Y"][i]) /
                           max(np.linalg.norm(exact["Y"][i]), 1e-30)))
    out["Y_per_image_rel_l2"] = y_rel
    out["Y_max_per_image_rel_l2"] = max(y_rel)
    return out, res


def greedy_degrees(G_val, U_val, Wd, S_exact_val, F_exact_val, Y_exact_val,
                   G_cal, G_plan, order, radii, candidates=CANDIDATES,
                   targets=TARGETS, log=print):
    """Pick per-package degrees greedily on validation F and Y errors.

    Precomputes each package's contribution difference for every candidate and
    then performs a best-improvement greedy until both frozen gates hold.
    """
    order = np.asarray(order)
    n, m = G_val.shape[0], G_val.shape[1]
    exact_contrib = f_contributions(S_exact_val, U_val, Wd, order)
    # diff[pkg][D] = F contribution with candidate degree - exact contribution
    diff = []
    fitted = {}
    for k in range(spec.H_PACKS):
        grp = order[k * spec.P:(k + 1) * spec.P]
        u = U_val[:, :, grp]
        wd = Wd[:, grp]
        row = {}
        for d in candidates:
            pack = fitlib.fit_silu_package(G_cal[:, :, grp], d, r=radii[k])
            s = fitlib.eval_silu_package(G_val[:, :, grp], pack)
            row[d] = np.einsum("nth,oh->nto", s * u, wd) - exact_contrib[k]
            fitted[(k, d)] = pack
        diff.append(row)
    f_norm = max(float(np.linalg.norm(F_exact_val)), 1e-30)
    y_norms = [max(float(np.linalg.norm(Y_exact_val[i])), 1e-30) for i in range(n)]
    degs = [candidates[0]] * spec.H_PACKS
    total = sum(diff[k][degs[k]] for k in range(spec.H_PACKS))
    n_changes = 0

    def metrics(total):
        f_rel = float(np.linalg.norm(total) / f_norm)
        y_rel = [float(np.linalg.norm(total[i]) / y_norms[i]) for i in range(n)]
        return f_rel, y_rel

    while True:
        f_rel, y_rel = metrics(total)
        if f_rel <= targets["F_rel_l2"] and max(y_rel) <= targets["Y_rel_l2_per_image"]:
            break
        best = None
        for k in range(spec.H_PACKS):
            for d in candidates:
                if d <= degs[k]:
                    continue
                cand = total - diff[k][degs[k]] + diff[k][d]
                cr = float(np.linalg.norm(cand) / f_norm)
                if best is None or cr < best[0]:
                    best = (cr, k, d, cand)
        if best is None:
            break
        _, k, d, total = best
        degs[k] = d
        n_changes += 1
        if n_changes % 5 == 0:
            log(f"  greedy {n_changes}: F_relL2={metrics(total)[0]:.3e} maxY={max(metrics(total)[1]):.3e}")
        if n_changes > 60:
            break
    f_rel, y_rel = metrics(total)
    return degs, {"F_rel_l2": f_rel, "Y_max_per_image_rel_l2": max(y_rel),
                  "Y_per_image_rel_l2": y_rel, "greedy_steps": n_changes}


def uniform_degree(G_val, U_val, Wd, S_exact_val, F_exact_val, Y_exact_val,
                   G_cal, G_plan, order, radii, candidates=CANDIDATES,
                   targets=TARGETS):
    order = np.asarray(order)
    n = G_val.shape[0]
    exact_contrib = f_contributions(S_exact_val, U_val, Wd, order)
    f_norm = max(float(np.linalg.norm(F_exact_val)), 1e-30)
    y_norms = [max(float(np.linalg.norm(Y_exact_val[i])), 1e-30) for i in range(n)]
    results = {}
    for d in candidates:
        total = None
        for k in range(spec.H_PACKS):
            grp = order[k * spec.P:(k + 1) * spec.P]
            pack = fitlib.fit_silu_package(G_cal[:, :, grp], d, r=radii[k])
            s = fitlib.eval_silu_package(G_val[:, :, grp], pack)
            c = np.einsum("nth,oh->nto", s * U_val[:, :, grp], Wd[:, grp]) - exact_contrib[k]
            total = c if total is None else total + c
        f_rel = float(np.linalg.norm(total) / f_norm)
        y_rel = [float(np.linalg.norm(total[i]) / y_norms[i]) for i in range(n)]
        results[d] = {"F_rel_l2": f_rel, "Y_max_per_image_rel_l2": max(y_rel)}
    chosen = None
    for d in candidates:
        if (results[d]["F_rel_l2"] <= targets["F_rel_l2"] and
                results[d]["Y_max_per_image_rel_l2"] <= targets["Y_rel_l2_per_image"]):
            chosen = d
            break
    return chosen, results


def build_variant(name, order, G_cal, U_cal, G_val, G_plan, order_for_range,
                  rms_plan, X_val, weights, exact_val, candidate_info):
    """Fit a variant once its degrees are selected and return a frozen plan."""
    if name in ("B", "D0"):
        d, results = candidate_info
        if d is None:
            d = CANDIDATES[-1]
        degs = [d] * spec.H_PACKS
        sel = {"uniform_degree": d, "selection": results[d]}
    else:
        degs, sel = candidate_info
    radii = package_ranges(G_plan, order)
    plan = fit_variant(G_cal, U_cal, G_plan, order, degs, radii)
    plan.update({"name": name, "rms": rms_plan, "selection": sel,
                 "targets": TARGETS, "candidates": list(CANDIDATES)})
    return plan, degs, sel


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--capture", required=True, help="dir with block0.npz and manifest.json")
    ap.add_argument("--weights", required=True, help="dir with manifest.json and tensors/")
    ap.add_argument("--out", required=True, help="plan JSON output")
    ap.add_argument("--variants", default="B,C,D,D0")
    ap.add_argument("--rms-degree", type=int, default=RMS_DEGREE)
    ap.add_argument("--rms-newton", type=int, default=RMS_NEWTON)
    a = ap.parse_args(argv)

    from .vision_capture import LocalVisionWeights
    d, man, roles, names = load_capture(Path(a.capture))
    cal, val = roles == "calibration", roles == "validation"
    test = roles == "test"
    X = d["norm2_in"].astype(np.float64)
    wts = LocalVisionWeights(Path(a.weights))
    weights = {k: wts.get(v) for k, v in spec.FFN_WEIGHTS.items()}
    exact = layout.ffn_exact(X, weights)
    G = exact["G"]
    U = exact["U"]
    Wd = weights["down_w"]
    G_plan = G[cal | val]
    rms_plan = rms_plan_from_calibration(X, cal, a.rms_degree, a.rms_newton)
    z_val = np.mean(X[val] ** 2, axis=-1) + spec.EPS
    rms_plan["val_z_range"] = [float(z_val.min()), float(z_val.max())]
    rms_plan["val_out_of_range"] = int(((z_val < rms_plan["zmin"]) | (z_val > rms_plan["zmax"])).sum())

    # channel ordering from the planning set (calibration + validation only)
    gmax = np.abs(G_plan).max(axis=0).max(axis=0)
    order_sorted = np.argsort(gmax)
    order_orig = np.arange(spec.HIDDEN)
    radii_sorted = package_ranges(G_plan, order_sorted)
    radii_orig = package_ranges(G_plan, order_orig)

    target_info = {k: {"F_rel_l2": TARGETS["F_rel_l2"],
                       "Y_max_per_image": TARGETS["Y_rel_l2_per_image"]}
                   for k in ("B", "C", "D", "D0")}
    plans = {}
    t0 = time.time()
    # B: original order, uniform degree
    chosen_B, res_B = uniform_degree(G[val], U[val], Wd, exact["S"][val], exact["F"][val],
                                     exact["Y"][val], G[cal], G_plan, order_orig, radii_orig)
    plans["B"], degs_B, sel_B = build_variant(
        "B", order_orig, G[cal], U[cal], G[val], G_plan, order_orig, rms_plan,
        X[val], weights, exact, (chosen_B, res_B))
    print("B uniform:", chosen_B, {k: round(v["F_rel_l2"], 5) for k, v in res_B.items()}, flush=True)
    # C: original order, per-package greedy
    degs_C, sel_C = greedy_degrees(G[val], U[val], Wd, exact["S"][val], exact["F"][val],
                                   exact["Y"][val], G[cal], G_plan, order_orig, radii_orig)
    plans["C"], degs_C, sel_C = build_variant(
        "C", order_orig, G[cal], U[cal], G[val], G_plan, order_orig, rms_plan,
        X[val], weights, exact, (degs_C, sel_C))
    print("C greedy:", degs_C, {k: round(v, 6) if isinstance(v, float) else v for k, v in sel_C.items()
                                if k != "Y_per_image_rel_l2"}, flush=True)
    # D: sorted order, per-package greedy
    degs_D, sel_D = greedy_degrees(G[val], U[val], Wd, exact["S"][val], exact["F"][val],
                                   exact["Y"][val], G[cal], G_plan, order_sorted, radii_sorted)
    plans["D"], degs_D, sel_D = build_variant(
        "D", order_sorted, G[cal], U[cal], G[val], G_plan, order_sorted, rms_plan,
        X[val], weights, exact, (degs_D, sel_D))
    print("D greedy:", degs_D, {k: round(v, 6) if isinstance(v, float) else v for k, v in sel_D.items()
                                if k != "Y_per_image_rel_l2"}, flush=True)
    # D0: sorted order, uniform degree (control)
    chosen_D0, res_D0 = uniform_degree(G[val], U[val], Wd, exact["S"][val], exact["F"][val],
                                       exact["Y"][val], G[cal], G_plan, order_sorted, radii_sorted)
    plans["D0"], degs_D0, sel_D0 = build_variant(
        "D0", order_sorted, G[cal], U[cal], G[val], G_plan, order_sorted, rms_plan,
        X[val], weights, exact, (chosen_D0, res_D0))
    print("D0 uniform:", chosen_D0, {k: round(v["F_rel_l2"], 5) for k, v in res_D0.items()}, flush=True)

    # validate every plan on the validation split (including RMSNorm)
    exact_val = {k: v[val] for k, v in exact.items() if isinstance(v, np.ndarray)}
    for name, plan in plans.items():
        packs = plan["packages"]
        metrics, _ = plan_metrics(X[val], weights, plan["order"], packs, rms_plan, exact_val)
        plan["val_metrics"] = metrics
        plan["val_pass"] = bool(
            metrics["F"]["rel_l2"] <= TARGETS["F_rel_l2"] and
            metrics["F"]["max_abs"] <= TARGETS["F_max_abs"] and
            metrics["Y_max_per_image_rel_l2"] <= TARGETS["Y_rel_l2_per_image"] and
            metrics["Y"]["nonfinite"] == 0)
        print(f"{name} val F={metrics['F']['rel_l2']:.3e}/{metrics['F']['max_abs']:.3e} "
              f"Y={metrics['Y']['rel_l2']:.3e} maxYimg={metrics['Y_max_per_image_rel_l2']:.3e} "
              f"pass={plan['val_pass']}", flush=True)

    out = {
        "schema": "adaptive_column_fhe.plan.v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "capture_dir": str(a.capture),
        "capture_manifest_sha256": __import__("hashlib").sha256(
            (Path(a.capture) / "manifest.json").read_bytes()).hexdigest(),
        "geometry": spec.check_geometry(),
        "candidates": list(CANDIDATES),
        "targets": TARGETS,
        "rms": rms_plan,
        "order_source": "absmax over calibration+validation Gate per channel",
        "test_used_for_planning": False,
        "variants": plans,
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(f"wrote {a.out} in {time.time()-t0:.1f}s", flush=True)
    return out


if __name__ == "__main__":
    main()
