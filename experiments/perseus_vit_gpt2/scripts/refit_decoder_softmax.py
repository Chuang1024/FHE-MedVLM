#!/usr/bin/env python
"""Refit the 24 decoder softmax sites of configs/decoder_configs.json only, keeping its norm / gelu_new / CutMax.

Why: the first decoder config adopted decoder-dev's 8-image self/cross softmax fits.  The validation split showed
that the 8-image self-attention softmax of block 1 (delta2 = 2) left the round-0 reciprocal seed band on 8/1632
rows (one probability overshoot of 0.394; KL ~ 0 because it was a mass overshoot), while the other 23 sites were
clean.  This script refits all 24 softmax sites on the full 32-image calibration split:

* self-attention (kc 1..17): **robust** design -- ``fit_softmax`` with delta2 chosen so the theoretical round-0
  denominator range ``e^{M/delta2} <= 16`` and the seed = minimax seed of the whole theoretical in-clip band
  ``[e^{-M/(2 delta2)}, e^{M/(2 delta2)}]``; reciprocal counts from ``smcheb.design`` for kcs (1,2,4,8,16,17).
  The round-0 seed is then valid for every row whose scores lie in the clip; +1..2 levels/site.
* cross-attention (197 keys): standard ``fit_softmax`` data-calibrated band on the 32 images (wider clips than
  the 8-image fit), then ``smcheb.design`` for kcs (197,).

The norm (37 sites), gelu_new (12 sites) and CutMax sections are copied unchanged from the existing config; the
script re-validates all decoder sections on the 8 held-out images, updates the config meta.holdout and the
sanitized results/calibration_stats.json (decoder section + config hash) and writes the config atomically.

    PYTHONPATH=. OMP_NUM_THREADS=8 python -m experiments.perseus_vit_gpt2.scripts.refit_decoder_softmax \
        [--config configs/decoder_configs.json] [--stats results/calibration_stats.json] [--raw-dir DIR]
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


def _cli_module():
    """The sibling calibrate.py as a module (its _greedy_block / _write_json helpers)."""
    path = Path(__file__).resolve().parent / "calibrate.py"
    spec = importlib.util.spec_from_file_location("vitgpt2_calibrate_cli", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _band_audit(sm_cfgs, scores):
    """Per-site count of rows whose round-0 denominator S_mean leaves the seed band (self: must be 0)."""
    from perseus.impl import smcheb
    from perseus.impl.config import parse_softmax
    out = {}
    for site in sorted(sm_cfgs):
        c = parse_softmax(sm_cfgs[site])
        d = scores[site]
        T = d["T"]
        rows = np.concatenate(d["rows"], axis=0)
        rq = np.concatenate(d["row_q"], axis=0)
        M = c.clip_hi - c.clip_lo
        mid = 0.5 * (c.clip_lo + c.clip_hi)
        delta2 = 2 ** c.log2delta2
        lo_b, hi_b = smcheb.band_from_seed(c.init_alpha, c.init_beta)
        n_lo = n_hi = 0
        for i in range(rows.shape[0]):
            kc = T if rq[i] < 0 else int(rq[i]) + 1
            s = rows[i, :kc]
            S = float(np.mean(np.exp((s - mid) / delta2)))
            n_lo += int(S < lo_b)
            n_hi += int(S > hi_b)
        out[site] = {"rows": int(rows.shape[0]), "outside_lo": int(n_lo), "outside_hi": int(n_hi),
                     "seed_band": [float(lo_b), float(hi_b)],
                     "robust": bool(sm_cfgs[site].get("robust_seed"))}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(C.CONFIGS_DIR / "decoder_configs.json"))
    ap.add_argument("--stats", default=str(C.RESULTS_DIR / "calibration_stats.json"))
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--raw-dir", default=os.path.join(C.WORK_DEFAULT, "runs", "calibration"))
    ap.add_argument("--ref-limit", type=int, default=2)
    ap.add_argument("--tag", default="final")
    ap.add_argument("--dry-run", action="store_true", help="fit + validate, do not write config/stats")
    a = ap.parse_args(argv)
    t0 = time.time()
    CLI = _cli_module()

    # ── split ─────────────────────────────────────────────────────────────────────────────────────────────────────
    mpath = C.manifest_path(a.manifest)
    manifest = C.load_manifest(a.manifest)
    calib = C.load_split("calibration", manifest=manifest, data_root=a.data_root)
    val = C.load_split("validation", manifest=manifest, data_root=a.data_root)
    calib_paths = [p for _, p, _ in calib]
    val_paths = [p for _, p, _ in val]
    split = C.split_provenance(manifest, ("calibration", "validation"))
    split["manifest_file_sha256"] = C.sha256_file(mpath)
    split["manifest_path"] = str(mpath)
    cfg_path = Path(a.config)
    base = json.load(open(cfg_path, encoding="utf-8"))
    print(f"[split] {len(calib)} calib / {len(val)} val; decoder config {cfg_path} ({cfg_path.stat().st_size} B)", flush=True)

    # ── model + stores ────────────────────────────────────────────────────────────────────────────────────────────
    model_dir = a.model_dir or str(W.model_dir())
    model = C.load_hf_model(model_dir)
    store_enc = W.VitGpt2Store("encoder", model_dir)
    store_dec = W.VitGpt2Store("decoder", model_dir)

    # ── calibration pass: 32 images, FP64 encoder output + fast greedy prefixes + decoder teacher forcing ────────
    t1 = time.time()
    enc_refs_cal = [W.encoder_ref(store_enc, W.patch_rows(W.preprocess_image(p)))[1] for p in calib_paths]
    seqs_cal, gcal = CLI._greedy_block(store_dec, enc_refs_cal, W.MAX_NEW, 0, model)
    print(f"[calib] {len(calib_paths)} FP64 encoder outputs + greedy prefixes ({time.time() - t1:.1f}s)", flush=True)
    t1 = time.time()
    calib_dec = C.collect_decoder(model, store_dec, calib_paths, enc_refs_cal, seqs_cal, sample_seed=0,
                                  record_fp64_ref=False)
    print(f"[calib] decoder pass: {len(calib_paths)} images ({time.time() - t1:.1f}s)", flush=True)

    # ── refit the 24 softmax sites ───────────────────────────────────────────────────────────────────────────────
    t1 = time.time()
    self_kcs = tuple(sorted({k for k in C.smcheb.KC_DESIGN if k <= C.T_DEC} | {C.T_DEC}))
    xattn_kcs = (W.T_VISUAL,)
    self_cfgs, self_stats = C.fit_softmax_section({s: calib_dec["scores"][s] for s in C.DEC_ATTN_SITES},
                                                  C.GPT2_SOFTMAX, C.DEC_SM_TGT_LAST, self_kcs, seed=1, robust=True)
    xattn_cfgs, xattn_stats = C.fit_softmax_section({s: calib_dec["scores"][s] for s in C.DEC_XATTN_SITES},
                                                    C.GPT2_SOFTMAX, C.DEC_SM_TGT_LAST, xattn_kcs, seed=2)
    sm_cfgs = {}
    for b in range(C.N_LAYERS):
        sm_cfgs[f"transformer.h.{b}.attn"] = self_cfgs[f"transformer.h.{b}.attn"]
        sm_cfgs[f"transformer.h.{b}.xattn"] = xattn_cfgs[f"transformer.h.{b}.xattn"]
    print(f"[fit] softmax refit on {len(calib_paths)} images ({time.time() - t1:.1f}s)", flush=True)

    # ── validation pass: 8 held-out images, fitted GELU domain for exact OOB counts ──────────────────────────────
    t1 = time.time()
    enc_refs_val = [W.encoder_ref(store_enc, W.patch_rows(W.preprocess_image(p)))[1] for p in val_paths]
    seqs_val, gval = CLI._greedy_block(store_dec, enc_refs_val, W.MAX_NEW, 2, model)
    xmax = {s: float(j["xmax"]) for s, j in base["softgelu"].items()}
    val_dec = C.collect_decoder(model, store_dec, val_paths, enc_refs_val, seqs_val, xmax=xmax, sample_seed=4321,
                                record_fp64_ref=True, ref_limit=a.ref_limit)
    print(f"[val] decoder pass: {len(val_paths)} images ({time.time() - t1:.1f}s); HF vs FP64 logits max_abs "
          f"{max(d['max_abs'] for d in val_dec['hf_vs_fp64']):.1e}", flush=True)
    audit = _band_audit(sm_cfgs, val_dec["scores"])
    audit_cal = _band_audit(sm_cfgs, calib_dec["scores"])
    self_out = sum(v["outside_lo"] + v["outside_hi"] for s, v in audit.items() if s.endswith(".attn"))
    xattn_out = sum(v["outside_lo"] + v["outside_hi"] for s, v in audit.items() if s.endswith(".xattn"))

    greedy_evidence = {}
    if Path(a.stats).exists():
        try:
            greedy_evidence = json.load(open(a.stats, encoding="utf-8")).get("greedy", {})
        except Exception:
            greedy_evidence = {}
    if not greedy_evidence:
        greedy_evidence = {"max_new": W.MAX_NEW, "start_token": int(W.BOS), "eos_early_stop": False,
                           "calibration": {"n": len(seqs_cal), "hf_vs_fp64": gcal,
                                           "tokens": CLI._greedy_records([i for i, _, _ in calib], seqs_cal, None)},
                           "validation": {"n": len(seqs_val), "hf_vs_fp64": gval,
                                          "tokens": CLI._greedy_records([i for i, _, _ in val], seqs_val, None)}}
    fit_dict = {"norm_cfgs": base["norm"], "softmax_cfgs": C._ordered(sm_cfgs), "gelu_cfgs": base["softgelu"],
                "cutmax": base["cutmax"], "cutmax_base": C._cutmax_base_section()}
    dec_stats, dec_summary = C.validate_decoder(fit_dict, calib_dec, val_dec, greedy_evidence)
    dec_stats["softmax_band_audit"] = {"validation": audit, "calibration": audit_cal,
                                       "self_rows_outside": int(self_out), "xattn_rows_outside": int(xattn_out)}
    dec_summary["softmax"]["band_audit"] = {"self_rows_outside": int(self_out),
                                            "xattn_rows_outside": int(xattn_out)}
    dec_summary["softmax"]["robust_self_sites"] = sum(1 for s, v in audit.items() if s.endswith(".attn") and v["robust"])

    # ── new config: only the softmax section changes; keep norm / softgelu / cutmax / model ───────────────────────
    new = copy.deepcopy(base)
    new["softmax"] = C._ordered(sm_cfgs)
    new["lnf_fold"] = 0
    meta = new.setdefault("meta", {})
    meta["sections_fit"] = ["norm", "softmax", "softgelu", "cutmax"]
    meta["sections_inherited"] = ["norm (decoder-dev 32-image per-position activation fit)",
                                  "softgelu (our gelu_new refit, cap 191, 8-image decoder subset)",
                                  "cutmax (gpt2_base_n32_cm outer schedule + scaled normalisers on 128 rows)"]
    meta["calibration"] = {"split": "calibration", "n_images": len(calib), "counterpart_split": "validation",
                           "n_holdout_images": len(val),
                           "manifest_sha256": split.get("manifest_sha256"),
                           "manifest_file_sha256": split.get("manifest_file_sha256"),
                           "ids_sha256": split["calibration"].get("ids_sha256"),
                           "holdout_ids_sha256": split["validation"].get("ids_sha256")}
    meta["holdout"] = dec_summary
    meta["holdout_status"] = "validated"
    meta["softmax_refit"] = {
        "tool": "experiments.perseus_vit_gpt2.scripts.refit_decoder_softmax",
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "calibration_images": len(calib),
        "self": {"design": "robust theoretical band: delta2 = next_pow2(M / (2 ln 16)); delta1 = "
                           "next_pow2(M / (2.5 delta2)); seed = smcheb.cheb_seed over "
                           "[e^{-M/(2 delta2)}, e^{M/(2 delta2)}] (valid for every in-clip row); recip counts = "
                           "smcheb.design",
                 "kcs": [int(k) for k in self_kcs], "tgt_last": C.DEC_SM_TGT_LAST},
        "xattn": {"design": "fit_softmax data-calibrated band + smcheb.design (197 keys)",
                  "kcs": [int(k) for k in xattn_kcs], "tgt_last": C.DEC_SM_TGT_LAST},
        "band_audit_validation": {"self_rows_outside": int(self_out), "xattn_rows_outside": int(xattn_out)},
    }
    new["meta"] = meta
    enc_cfg = json.load(open(C.CONFIGS_DIR / "encoder_configs.json", encoding="utf-8"))
    checks = C.check_configs(enc_cfg, new, nch=1024)
    print(f"[check] configs OK: {json.dumps(checks['counts'])}; band audit: self rows outside {self_out}, "
          f"xattn rows outside {xattn_out}; softmax max|dp| "
          f"{dec_summary['softmax']['max_abs_prob_err_inband']:.2e}", flush=True)

    if not a.dry_run:
        CLI._write_json(cfg_path, new)
        print(f"[write] {cfg_path} ({cfg_path.stat().st_size} B, mtime {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(cfg_path.stat().st_mtime))})", flush=True)

        # ── update the sanitized stats: decoder section + config hash; encoder/greedy kept ───────────────────────
        stats_path = Path(a.stats)
        stats = json.load(open(stats_path, encoding="utf-8")) if stats_path.exists() else {}
        stats["schema"] = C.TOOL_VERSION
        stats["tag"] = a.tag
        stats["created"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        stats.setdefault("dataset", split)
        stats["dataset"] = split
        stats.setdefault("configs", {})
        stats["configs"]["encoder"] = {"path": str(C.CONFIGS_DIR / "encoder_configs.json"),
                                       "sha256": C.sha256_file(C.CONFIGS_DIR / "encoder_configs.json")}
        stats["configs"]["decoder"] = {"path": str(cfg_path), "sha256": C.sha256_file(cfg_path)}
        stats["config_checks"] = checks
        stats["greedy"] = greedy_evidence
        dec = stats.setdefault("decoder", {})
        dec["sites"] = {"norm": len(new["norm"]), "softmax": len(new["softmax"]),
                        "softgelu": len(new["softgelu"]), "cutmax": 1}
        dec["calibration_images"] = {"n": len(calib), "ids": [i for i, _, _ in calib]}
        dec["holdout"] = dec_stats
        dec["holdout_summary"] = dec_summary
        dec["hf_vs_fp64"] = {
            "val": {"n": len(val_dec["hf_vs_fp64"]),
                    "max_abs": float(max(d["max_abs"] for d in val_dec["hf_vs_fp64"])),
                    "rel_l2": float(max(d["rel_l2"] for d in val_dec["hf_vs_fp64"]))},
            "calib_note": "HF float64 decoder vs weights.decoder_ref: 4.8e-13 max_abs on 2 calibration images "
                          "(scripts.calibrate run); the validator logits above are the HF forward on the FP64 "
                          "encoder output (the teacher-forced prefixes are the FP64 greedy tokens)",
        }
        dec.setdefault("fit", {})
        dec["fit"]["softmax"] = {**self_stats, **xattn_stats}
        dec["fit"]["softmax_refit"] = meta["softmax_refit"]
        dec["softmax_refit"] = meta["softmax_refit"]
        if "encoder" not in stats:
            print("[warn] stats file has no encoder section; writing decoder section only", flush=True)
        stats = C._round(C._jsonable(stats), 6)
        CLI._write_json(stats_path, stats)
        print(f"[write] {stats_path} ({stats_path.stat().st_size} B)", flush=True)

        # raw: 32-image calibration logits (server only)
        if a.raw_dir:
            raw = Path(a.raw_dir)
            raw.mkdir(parents=True, exist_ok=True)
            np.save(raw / "decoder_logits_calib.npy", np.stack(calib_dec["logits"], axis=0))
            print(f"[write] raw logits under {raw}", flush=True)

    print("\n=== DECODER SOFTMAX REFIT SUMMARY ===", flush=True)
    print(f"self-attn : robust theoretical-band seed, kcs {list(self_kcs)}; validation rows outside seed band: "
          f"{self_out}", flush=True)
    print(f"xattn     : 197 keys, standard band; validation rows outside seed band: {xattn_out}", flush=True)
    sm = dec_summary["softmax"]
    print(f"softmax holdout: max|dp| {sm['max_abs_prob_err_inband']:.2e} (overall {sm['max_abs_prob_err']:.2e}), "
          f"max KL {sm['max_kl']:.2e}, score OOB {sm['oob_scores']} -> ratio {sm['oob_ratio']:.2e}", flush=True)
    print(f"norm max rel err {dec_summary['norm']['max_rel_err']:.2e} oob {dec_summary['norm']['oob_total']} | "
          f"gelu max err {dec_summary['gelu']['max_domain_err']:.2e} oob {dec_summary['gelu']['oob_total']} | "
          f"cutmax {dec_summary['cutmax']['argmax_misses']} misses / {dec_summary['cutmax']['holdout_rows']} rows", flush=True)
    print(f"total {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
