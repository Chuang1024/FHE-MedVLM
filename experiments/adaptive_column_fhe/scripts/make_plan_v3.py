#!/usr/bin/env python3
"""Add the conservative Dsafe variant to a plan JSON.

Dsafe was defined after inspecting the original test split: it uses the same
range-sorted order as D, but fits each package on max(calibration,validation)
Gate * MARGIN and never uses a SiLU degree below MIN_DEGREE.  Evaluate it on a
fresh holdout set; do not tune it on the test split.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.adaptive_column_fhe import layout, spec, fit as fitlib, plan as planlib
from experiments.adaptive_column_fhe.vision_capture import LocalVisionWeights


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--capture", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--base-plan", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--margin", type=float, default=1.25)
    ap.add_argument("--min-degree", type=int, default=12)
    a = ap.parse_args(argv)
    base = json.loads(Path(a.base_plan).read_text())
    d = np.load(Path(a.capture) / "block0.npz")
    roles = np.array([str(r) for r in d["image_roles"]])
    cal, val, test = roles == "calibration", roles == "validation", roles == "test"
    X = d["norm2_in"].astype(np.float64)
    wts = LocalVisionWeights(Path(a.weights))
    w = {k: wts.get(v) for k, v in spec.FFN_WEIGHTS.items()}
    exact = layout.ffn_exact(X, w)
    G = exact["G"]
    order = np.array(base["variants"]["D"]["order"])
    degD = base["variants"]["D"]["degree"]
    packs, radii, degs = [], [], []
    for k in range(spec.H_PACKS):
        grp = order[k * spec.P:(k + 1) * spec.P]
        r = float(np.abs(G[cal | val][:, :, grp]).max()) * a.margin
        dk = max(int(degD[k]), a.min_degree)
        packs.append(fitlib.fit_silu_package(G[cal][:, :, grp], dk, r=r))
        radii.append(r)
        degs.append(dk)
    plan = {"order": order.tolist(), "packages": packs, "degree": degs,
            "radii": radii, "margin": a.margin, "name": "Dsafe", "rms": base["rms"],
            "selection": {"rule": f"sorted order, R=planning_max*{a.margin}, "
                                  f"degree=max(D-degree,{a.min_degree})"},
            "targets": base["targets"], "candidates": base["candidates"]}
    ex_val = {k: v[val] for k, v in exact.items() if isinstance(v, np.ndarray)}
    metrics, _ = planlib.plan_metrics(X[val], w, order, packs, base["rms"], ex_val)
    plan["val_metrics"] = metrics
    plan["val_pass"] = bool(
        metrics["F"]["rel_l2"] <= base["targets"]["F_rel_l2"] and
        metrics["F"]["max_abs"] <= base["targets"]["F_max_abs"] and
        metrics["Y_max_per_image_rel_l2"] <= base["targets"]["Y_rel_l2_per_image"] and
        metrics["Y"]["nonfinite"] == 0)
    print("Dsafe val", {k: metrics[k]["rel_l2"] for k in ("F", "Y")},
          "maxY", metrics["Y_max_per_image_rel_l2"], "pass", plan["val_pass"])
    if test.any():
        ex_test = {k: v[test] for k, v in exact.items() if isinstance(v, np.ndarray)}
        mt, _ = planlib.plan_metrics(X[test], w, order, packs, base["rms"], ex_test)
        plan["test_metrics_seen"] = mt
        print("Dsafe test (seen; not independent)", {k: mt[k]["rel_l2"] for k in ("F", "Y")},
              "maxY", mt["Y_max_per_image_rel_l2"])
    base["variants"]["Dsafe"] = plan
    base["revised_after_test_inspection"] = {
        "variant": "Dsafe",
        "reason": "D failed the 1% per-image Y gate on test geometry_300",
        "rule": f"sorted order, radius = max(calibration,validation)*{a.margin}, "
                f"minimum SiLU degree {a.min_degree}",
        "evaluated_on": "fresh holdout2, not used to fit or select",
    }
    base["created_utc_v3"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(base, indent=1))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
