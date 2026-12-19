#!/usr/bin/env python
"""One-site GELU refit for the decoder config (lead-approved OPTION A: transformer.h.2.mlp.act, deg 191 -> 255).

The cap-191 GELU ladder left the decoder's widest MLP site (h.2, max|u| = 49.9 -> X = 62.37) at 1.97e-3
absolute error vs gelu_new; native-ref's approx_report attributed ~0.59 % of the 0.60 % mean logit rel_l2 to
that single site (tokens still 16/16 on the validation dog).  The lead approved one exception: keep X = 62.37 and
raise ONLY that site to degree 255 (err 5.96e-5, 33x lower; +64 products on one of the 12 decoder MLPs).  All
other GELU sites stay at <= 191; the encoder config is not touched.

The script recomputes the site's Chebyshev series at the same X, re-runs the 8-image validation decoder pass to
recompute the decoder GELU holdout (exact out-of-band counts with the unchanged xmax), validates the config with
`check_configs`, updates the config meta (holdout.gelu, gelu_refit) and the sanitized stats (fit, holdout,
summary, config hash), and writes both atomically.

    PYTHONPATH=. OMP_NUM_THREADS=8 python -m experiments.perseus_vit_gpt2.scripts.refit_decoder_gelu_site
"""
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "8")

import numpy as np

_REPO = Path(__file__).resolve().parents[3]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from experiments.perseus_vit_gpt2 import calibration as C  # noqa: E402
from experiments.perseus_vit_gpt2 import weights as W  # noqa: E402

SITE = "transformer.h.2.mlp.act"


def _cli_module():
    path = Path(__file__).resolve().parent / "calibrate.py"
    spec = importlib.util.spec_from_file_location("vitgpt2_calibrate_cli", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(C.CONFIGS_DIR / "decoder_configs.json"))
    ap.add_argument("--stats", default=str(C.RESULTS_DIR / "calibration_stats.json"))
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--degree", type=int, default=255)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    t0 = time.time()
    CLI = _cli_module()
    cfg_path = Path(a.config)
    cfg = json.load(open(cfg_path, encoding="utf-8"))
    stats_path = Path(a.stats)
    stats = json.load(open(stats_path, encoding="utf-8"))
    old_entry = cfg["softgelu"][SITE]
    X = float(old_entry["xmax"])
    old_deg_eff = len(old_entry["cheb_coeffs"]) - 1
    old_fit = stats["decoder"]["fit"]["gelu"][SITE]
    old_err = float(old_fit["fit_err"])
    print(f"[refit] {SITE}: X={X:.4f} old deg {old_fit['degree']} err {old_err:.2e} -> new degree {a.degree}", flush=True)

    # ── the new series (same target/domain/floor; one-site exception to the 191 cap) ────────────────────────────────
    deg, coeffs, err, meets = C._fit_cheb_series(C._gelu_new, X, C.GELU_FLOOR, (int(a.degree),))
    if not meets:
        raise SystemExit(f"degree {a.degree} at X={X:.3f} does not meet the 4.7e-4 floor: err {err:.2e}")
    note = (f"degree-{deg} Chebyshev of gelu_new(X t)/X on [-1,1], X = {C.GELU_XS:g} x max|u| 49.898 "
            f"(S = max|u|, raw_max_safety 1.0, range_margin 0.0); max abs err {err:.1e} on [-X, X] after the "
            f"runtime trim; target {C.GELU_FLOOR:g} -- lead-approved one-site exception to the 191-degree cap "
            f"(degree 191 gave {old_err:.1e}); all other sites stay <= 191")
    new_entry = {"method": "chebyshev", "xmax": X, "cheb_coeffs": [float(v) for v in coeffs],
                 "cheb_a": -1.0, "cheb_b": 1.0, "cheb_eps": C.GELU_EPS, "note": note}
    new = copy.deepcopy(cfg)
    new["softgelu"][SITE] = new_entry

    # ── validation pass: 8 held-out images, fitted GELU domains (h.2's xmax unchanged -> exact OOB counts) ────────
    mpath = C.manifest_path(a.manifest)
    manifest = C.load_manifest(a.manifest)
    val = C.load_split("validation", manifest=manifest, data_root=a.data_root)
    val_paths = [p for _, p, _ in val]
    model_dir = str(W.model_dir())
    model = C.load_hf_model(model_dir)
    store_enc = W.VitGpt2Store("encoder", model_dir)
    store_dec = W.VitGpt2Store("decoder", model_dir)
    t1 = time.time()
    enc_refs = [W.encoder_ref(store_enc, W.patch_rows(W.preprocess_image(p)))[1] for p in val_paths]
    seqs, gval = CLI._greedy_block(store_dec, enc_refs, W.MAX_NEW, 0, model)
    xmax = {s: float(j["xmax"]) for s, j in new["softgelu"].items()}
    val_dec = C.collect_decoder(model, store_dec, val_paths, enc_refs, seqs, xmax=xmax, sample_seed=4321,
                                record_fp64_ref=False)
    gel_val = C.validate_gelu(new["softgelu"], val_dec["gelu"], target="gelu_new")
    gel_summary = C._summary_gelu(gel_val)
    print(f"[val] decoder pass + GELU holdout ({time.time() - t1:.1f}s): h.2 err on val sample "
          f"{gel_val[SITE]['err_on_val_sample_max']:.2e}, err up to val max {gel_val[SITE]['err_up_to_val_max']:.2e}, "
          f"domain err {gel_val[SITE]['err_domain_max']:.2e}, OOB {gel_val[SITE]['val_oob']}/{gel_val[SITE]['val_total']}",
          flush=True)
    print(f"[val] decoder GELU summary: max_domain_err {gel_summary['max_domain_err']:.2e} (was 1.97e-3), "
          f"max_err_on_val_sample {gel_summary['max_err_on_val_sample']:.2e}, oob {gel_summary['oob_total']}",
          flush=True)

    # ── config meta + checks ──────────────────────────────────────────────────────────────────────────────────────
    meta = new.setdefault("meta", {})
    created = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    meta.setdefault("holdout", {})["gelu"] = gel_summary
    meta["holdout_status"] = "validated"
    meta["gelu_refit"] = {
        "site": SITE, "approved_by": "lead (OPTION A)", "created": created,
        "xmax": X, "previous_degree": int(old_fit["degree"]), "previous_fit_err": old_err,
        "degree": int(deg), "fit_err": float(err), "target": C.GELU_FLOOR,
        "note": "one-site exception to the 191-degree cap; all other encoder/decoder GELU sites remain <= 191",
    }
    enc_cfg = json.load(open(C.CONFIGS_DIR / "encoder_configs.json", encoding="utf-8"))
    checks = C.check_configs(enc_cfg, new, nch=1024)
    print(f"[check] configs OK: {json.dumps(checks['counts'])}", flush=True)

    if a.dry_run:
        print("[dry-run] not writing", flush=True)
        return 0

    # ── atomic writes: config first, then stats ───────────────────────────────────────────────────────────────────
    CLI._write_json(cfg_path, new)
    new_sha = C.sha256_file(cfg_path)
    print(f"[write] {cfg_path} ({cfg_path.stat().st_size} B, sha256 {new_sha})", flush=True)

    # stats: decoder fit/holdout/summary for GELU, config hash, refit record; encoder section untouched
    stats["created"] = created
    stats["configs"]["decoder"] = {"path": str(cfg_path), "sha256": new_sha}
    gfit = stats["decoder"]["fit"]["gelu"][SITE]
    gfit["degree"] = int(deg)
    gfit["fit_err"] = float(err)
    gfit["fit_err_deg191"] = old_err
    gfit["meets_target"] = bool(meets)
    gfit["exception"] = "lead-approved OPTION A: degree 255 at the same X=62.372 (deg 191 err 1.97e-3)"
    stats["decoder"]["fit"]["gelu_refit"] = meta["gelu_refit"]
    stats["decoder"]["holdout"]["gelu"] = gel_val
    stats["decoder"]["holdout_summary"]["gelu"] = gel_summary
    stats["decoder"]["gelu_refit"] = meta["gelu_refit"]
    stats["config_checks"] = checks
    stats = C._round(C._jsonable(stats), 6)
    CLI._write_json(stats_path, stats)
    stat_sha = C.sha256_file(stats_path)
    print(f"[write] {stats_path} ({stats_path.stat().st_size} B, sha256 {stat_sha})", flush=True)

    print("\n=== DECODER GELU h.2 REFIT SUMMARY ===", flush=True)
    print(f"{SITE}: X={X:.4f} degree {old_fit['degree']} -> {deg}; err {old_err:.2e} -> {err:.2e}; meets 4.7e-4: {meets}",
          flush=True)
    print(f"decoder GELU holdout: max_domain_err {gel_summary['max_domain_err']:.2e}, "
          f"max_err_on_val_sample {gel_summary['max_err_on_val_sample']:.2e}, OOB {gel_summary['oob_total']}/"
          f"{gel_summary['n_total']}", flush=True)
    print(f"total {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
