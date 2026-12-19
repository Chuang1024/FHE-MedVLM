#!/usr/bin/env python
"""Fit and validate the ViT-GPT2 approximation configs on the frozen calibration split.

    PYTHONPATH=. OMP_NUM_THREADS=8 python -m experiments.perseus_vit_gpt2.scripts.calibrate \
        [--parts encoder,decoder] [--validate | --no-validate] [--decoder-limit 8] \
        [--decoder-base PATH] [--tag draft|final] [--greedy-check-n 2] [--ref-limit 2]

The run is staged so capture/planning can start as soon as possible:

* encoder: the 32-image calibration split through the HF float64 ViT (collect norms / pre-softmax scores /
  GELU inputs), fit 25 norms (flat-centring, zladder=1, Chebyshev seed + Newton), 12 bidirectional softmax
  (197 keys, SM_CHEB_GS design up to 197, exp_mask_fold=2) and 12 erf-GELU Chebyshev series (degree <= 191),
  report the xkv K/V ranges, and **write encoder_configs.json immediately**;
* decoder: teacher-forced GPT-2 forward on the FP64 greedy prefixes ([BOS] + 16 generated tokens, no EOS
  early stop) of the selected calibration images, then either (a) the full activation fit (37 per-position
  norms, 24 softmax: self kc<=17 / cross 197, 12 gelu_new series, CutMax scaled normalisers on the full
  50257 logits) or (b) ``--decoder-base``: adopt a supplied decoder activation fit's norm + softmax sections
  (e.g. decoder-dev's tmp/decoder_configs_cal.json), add the SM_CHEB_GS reciprocal design, refit the GELU
  sites to the gelu_new target at the 191-degree cap, and refit CutMax on our logits; **write
  decoder_configs.json immediately**;
* validation (``--validate``, default): the 8-image validation split with the fitted domains (exact
  out-of-band counts), held-out norm / softmax_ref / GELU errors, CutMax argmax/mass/band checks, HF-vs-FP64
  and greedy cross-checks; then rewrites the configs' meta.holdout and the sanitized stats JSON.

Raw artifacts (logit rows, per-channel maxima) go to ``--raw-dir`` on the server and are never committed.
"""
from __future__ import annotations

import argparse
import json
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


# ── helpers ───────────────────────────────────────────────────────────────────────────────────────────────────────────
def _write_json(path, obj):
    """Atomic JSON write (temp file in the same directory + os.replace) so a reader never sees a partial config."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(C._jsonable(obj), f, indent=1)
        f.write("\n")
    os.replace(tmp, path)
    return path


def _decode_text(tokenizer, toks):
    if tokenizer is None:
        return None
    try:
        return tokenizer.decode([int(t) for t in toks], skip_special_tokens=False)
    except Exception:
        return None


def _greedy_block(store_dec, enc_refs, max_new, check_n, model):
    """FP64 greedy sequences (incremental fast_greedy) + weights.greedy / HF greedy cross-checks on check_n."""
    seqs, eos_early = [], 0
    for enc_ref in enc_refs:
        toks = C.greedy_tokens(store_dec, enc_ref, max_new=max_new)
        seqs.append(toks)
        if W.EOS in toks[1:-1]:
            eos_early += 1
    n_chk = min(check_n, len(enc_refs))
    ref_agree = hf_agree = 0
    for i in range(n_chk):
        ref_toks = C.greedy_tokens(store_dec, enc_refs[i], max_new=max_new, reference=True)
        ref_agree += int(ref_toks == seqs[i])
        hf_toks = C.hf_greedy_tokens(model, enc_refs[i], max_new=max_new)
        hf_agree += int(hf_toks == seqs[i])
    return seqs, {"n": len(seqs), "checked": n_chk, "weights_greedy_agree": ref_agree,
                  "hf_greedy_agree": hf_agree, "eos_before_last_step": eos_early}


def _greedy_records(ids, seqs, tokenizer):
    recs = []
    for iid, toks in zip(ids, seqs):
        gen = toks[1:]
        recs.append({"id": iid, "tokens": [int(t) for t in gen], "text": _decode_text(tokenizer, gen),
                     "eos_positions": [j for j, t in enumerate(gen) if int(t) == W.EOS]})
    return recs


def _select_decoder_images(ids, n, manifest=None):
    """Indices of n diverse calibration images (round-robin over content tags when the manifest is available)."""
    if not n or n >= len(ids):
        return list(range(len(ids)))
    if manifest is not None:
        tag = {r["id"]: r.get("content_tag", "?") for r in manifest["images"]}
        order, seen = [], set()
        buckets = {}
        for i, iid in enumerate(ids):
            buckets.setdefault(tag.get(iid, "?"), []).append(i)
        k = 0
        while len(order) < n and any(li for li in buckets.values()):
            for tg in sorted(buckets):
                li = buckets[tg]
                if k < len(li) and len(order) < n:
                    order.append(li[k])
            k += 1
        return sorted(order)
    step = max(1, len(ids) // n)
    return sorted(range(0, len(ids), step)[:n])


def _base_gelu_check(base_softgelu, calib_gelu):
    """Compare a supplied GELU section with our observed decoder inputs (domain coverage + gelu_new error)."""
    out = {}
    for site, sec in base_softgelu.items():
        g = calib_gelu.get(site)
        if g is None:
            continue
        X = float(sec.get("xmax", 0.0))
        m = float(g["max_abs"])
        sample = np.asarray(g["sample"], dtype=np.float64)
        err = float(np.abs(C._eval_gelu_cfg(sample, sec) - C._gelu_new(sample)).max())
        out[site] = {"base_xmax": X, "calib_max_abs_u": m, "ratio": m / X if X else None,
                     "calib_oob_sample": int((np.abs(sample) > X).sum()) if X else None,
                     "err_vs_gelu_new_on_sample": err,
                     "degree": len(sec["cheb_coeffs"]) - 1, "method": sec.get("method")}
    return out


def _add_recip_design(sm_softmax_dict):
    """Add the SM_CHEB_GS reciprocal design (absent from decoder-dev's fallback config) to every softmax site."""
    from perseus.impl import smcheb
    from perseus.impl.config import parse_softmax
    out = {}
    for site, j in sm_softmax_dict.items():
        cfg = parse_softmax(j)
        if site.endswith(".xattn"):
            kcs = (W.T_VISUAL,)
        else:
            kcs = tuple(sorted({k for k in smcheb.KC_DESIGN if k <= C.T_DEC} | {C.T_DEC}))
        ks, tg = smcheb.design(cfg.init_alpha, cfg.init_beta, cfg.log2delta2, C.DEC_SM_TGT_LAST, kcs)
        j = dict(j)
        j["recip_iters_cheb"] = [int(k) for k in ks]
        j["recip_targets"] = [float(t) for t in tg]
        out[site] = j
    return out


def _truncate_css(norm_dict, T=C.T_DEC):
    """Per-position centring arrays to the T positions the decode executes (0..T-1)."""
    out = {}
    for site, j in norm_dict.items():
        j = dict(j)
        css = list(j.get("center_scale_sq") or [])
        if css and len(css) != T:
            j["center_scale_sq"] = (css + [css[-1]] * max(0, T - len(css)))[:T]
        out[site] = j
    return out


# ── main ──────────────────────────────────────────────────────────────────────────────────────────────────────────────
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parts", default="encoder,decoder", help="encoder, decoder, or encoder,decoder")
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--calib-dir", default=None, help="bring-up: directory of calibration images instead of the manifest")
    ap.add_argument("--val-dir", default=None, help="bring-up: directory of validation images instead of the manifest")
    ap.add_argument("--limit-calib", type=int, default=None)
    ap.add_argument("--limit-val", type=int, default=None)
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--out-dir", default=str(C.CONFIGS_DIR))
    ap.add_argument("--stats-out", default=str(C.RESULTS_DIR / "calibration_stats.json"))
    ap.add_argument("--raw-dir", default=os.path.join(C.WORK_DEFAULT, "runs", "calibration"))
    ap.add_argument("--decoder-limit", type=int, default=0,
                    help="decoder calibration images (0 = all; 8 diverse is enough for the decoder fit)")
    ap.add_argument("--decoder-base", default=None,
                    help="adopt a decoder activation fit's norm+softmax sections (e.g. decoder-dev's "
                         "decoder_configs_cal.json); GELU (cap 191, gelu_new) and CutMax are refitted on our data")
    ap.add_argument("--greedy-check-n", type=int, default=2,
                    help="images per split cross-checked against weights.greedy and HF greedy (0 disables)")
    ap.add_argument("--ref-limit", type=int, default=2,
                    help="images per split whose HF decoder logits are also recomputed with weights.decoder_ref")
    ap.add_argument("--max-new", type=int, default=W.MAX_NEW)
    ap.add_argument("--nch", type=int, default=1024, help="encoder PCMM output-block width (PF_NCH)")
    ap.add_argument("--validate", dest="validate", action="store_true", default=True)
    ap.add_argument("--no-validate", dest="validate", action="store_false")
    ap.add_argument("--tag", default="final")
    a = ap.parse_args(argv)
    if a.max_new != W.MAX_NEW:
        raise SystemExit(f"this calibration is for max_new={W.MAX_NEW} (got {a.max_new})")
    parts = [p.strip() for p in a.parts.split(",") if p.strip()]
    if not set(parts) <= {"encoder", "decoder"}:
        raise SystemExit(f"unknown --parts {a.parts!r}")
    do_enc, do_dec = "encoder" in parts, "decoder" in parts
    t0 = time.time()

    # ── frozen split ──────────────────────────────────────────────────────────────────────────────────────────────
    manifest = None
    if a.calib_dir or a.val_dir:
        if not (a.calib_dir and a.val_dir):
            raise SystemExit("--calib-dir and --val-dir must be given together")
        calib = C.load_dir_split(a.calib_dir, a.limit_calib)
        val = C.load_dir_split(a.val_dir, a.limit_val)
        split = {"schema": "directory-bring-up", "frozen_at": None, "manifest_sha256": None,
                 "calibration": {"count": len(calib), "ids": [c[0] for c in calib],
                                 "ids_sha256": C.sha256_json([{"id": c[0], "sha256": c[2]} for c in calib])},
                 "validation": {"count": len(val), "ids": [v[0] for v in val],
                                "ids_sha256": C.sha256_json([{"id": v[0], "sha256": v[2]} for v in val])}}
    else:
        mpath = C.manifest_path(a.manifest)
        manifest = C.load_manifest(a.manifest)
        calib = C.load_split("calibration", manifest=manifest, data_root=a.data_root, limit=a.limit_calib)
        val = C.load_split("validation", manifest=manifest, data_root=a.data_root, limit=a.limit_val)
        split = C.split_provenance(manifest, ("calibration", "validation"))
        split["manifest_file_sha256"] = C.sha256_file(mpath)
        split["manifest_path"] = str(mpath)
        split["calibration"]["count"] = len(calib)
        split["validation"]["count"] = len(val)
    calib_paths = [p for _, p, _ in calib]
    val_paths = [p for _, p, _ in val]
    calib_ids = [i for i, _, _ in calib]
    val_ids = [i for i, _, _ in val]
    print(f"[split] frozen at {split.get('frozen_at')} manifest {str(split.get('manifest_file_sha256') or split.get('manifest_sha256'))[:16]}..: "
          f"{len(calib)} calib / {len(val)} val", flush=True)

    # ── model, stores, tokenizer ──────────────────────────────────────────────────────────────────────────────────
    model_dir = a.model_dir or str(W.model_dir())
    model = C.load_hf_model(model_dir)
    store_enc = W.VitGpt2Store("encoder", model_dir)
    store_dec = W.VitGpt2Store("decoder", model_dir)
    tokenizer = None
    try:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    except Exception as e:  # tokenizer only renders the public greedy text
        print(f"[warn] tokenizer unavailable: {e}", flush=True)
    print(f"[model] HF VisionEncoderDecoderModel float64 loaded ({time.time() - t0:.1f}s) from {model_dir}", flush=True)

    enc_fit = enc_stats = enc_summary = None
    dec_fit = dec_stats = dec_summary = None
    greedy_evidence = {"max_new": a.max_new, "start_token": int(W.BOS), "eos_early_stop": False}
    val_enc = val_dec = None
    out_dir = Path(a.out_dir)
    enc_path, dec_path = out_dir / "encoder_configs.json", out_dir / "decoder_configs.json"

    # ══ ENCODER ═══════════════════════════════════════════════════════════════════════════════════════════════════
    if do_enc:
        t1 = time.time()
        calib_enc = C.collect_encoder(model, store_enc, calib_paths, sample_seed=0)
        print(f"[enc] calibration pass: {len(calib_paths)} images ({time.time() - t1:.1f}s); HF vs FP64 encoder "
              f"rel_l2 max {max(d['rel_l2'] for d in calib_enc['hf_vs_fp64']):.1e}", flush=True)
        t1 = time.time()
        enc_fit = C.fit_encoder(calib_enc, store_dec, nch=a.nch)
        print(f"[fit] encoder fitted ({time.time() - t1:.1f}s)", flush=True)
        enc_xkv = {b: {k: {kk: vv[kk] for kk in ("min", "max", "abs_max")} for k, vv in kv.items()}
                   for b, kv in enc_fit["fit_stats"]["xkv"].items()}
        enc_extra = {
            "runtime": {"LN_CHEB": 1, "SM_CHEB_GS": 1, "SM_GS_FIRST": 1, "GELU_FOLD": 1, "zladder": 1,
                        "exp_mask_fold": 2, "PF_LAYOUT": "blocked", "PF_NCH": int(a.nch), "PF_LAST_QUERY": 0,
                        "note": "encoder: 197 bidirectional keys; xkv = ln_f + 12 K/V projections; flat LN centring"},
            "xkv": enc_xkv,
            "xkv_note": "per-layer cross-attention K/V min/max/abs_max over the calibration images "
                        "(weights.cross_kv of the FP64 encoder output); full per-head/per-key stats in the stats JSON",
            "sites": {"norm": len(enc_fit["norm_cfgs"]), "softmax": len(enc_fit["softmax_cfgs"]),
                      "softgelu": len(enc_fit["gelu_cfgs"])},
            "gelu_degree_cap": 191,
            "holdout_status": "pending" if a.validate else "skipped (draft)",
        }
        enc_cfg = {**enc_fit["config"], "meta": C._config_meta("encoder", split, len(calib), len(val), {}, enc_extra)}
        _check_enc_only(enc_cfg, a.nch)
        _write_json(enc_path, enc_cfg)
        print(f"[write] {enc_path} ({enc_path.stat().st_size} B) -- encoder config is usable now", flush=True)
        if do_dec:
            # greedy prefixes for the decoder calibration (calibration images)
            t1 = time.time()
            dec_idx = _select_decoder_images(calib_ids, a.decoder_limit, manifest)
            dec_paths = [calib_paths[i] for i in dec_idx]
            dec_ids = [calib_ids[i] for i in dec_idx]
            enc_refs_dec = [calib_enc["enc_refs"][i] for i in dec_idx]
            seqs_cal, gcal = _greedy_block(store_dec, enc_refs_dec, a.max_new, a.greedy_check_n, model)
            print(f"[dec] FP64 greedy prefixes: {len(seqs_cal)} x {a.max_new} tokens ({time.time() - t1:.1f}s); "
                  f"cross-checks on {gcal['checked']}: weights.greedy {gcal['weights_greedy_agree']}/{gcal['checked']}, "
                  f"HF {gcal['hf_greedy_agree']}/{gcal['checked']}; EOS before last step in "
                  f"{gcal['eos_before_last_step']}", flush=True)
            greedy_evidence["calibration"] = {"n": len(seqs_cal), "hf_vs_fp64": gcal,
                                              "eos_before_last_step": gcal["eos_before_last_step"],
                                              "tokens": _greedy_records(dec_ids, seqs_cal, tokenizer)}
    elif do_dec:
        # decoder-only: no HF encoder pass; the FP64 encoder output is the decoder's conditioning
        dec_idx = _select_decoder_images(calib_ids, a.decoder_limit, manifest)
        dec_paths = [calib_paths[i] for i in dec_idx]
        dec_ids = [calib_ids[i] for i in dec_idx]
        enc_refs_dec = [W.encoder_ref(store_enc, W.patch_rows(W.preprocess_image(p)))[1] for p in dec_paths]
        t1 = time.time()
        seqs_cal, gcal = _greedy_block(store_dec, enc_refs_dec, a.max_new, a.greedy_check_n, model)
        print(f"[dec] FP64 greedy prefixes: {len(seqs_cal)} x {a.max_new} tokens ({time.time() - t1:.1f}s); "
              f"cross-checks on {gcal['checked']}: weights.greedy {gcal['weights_greedy_agree']}/{gcal['checked']}, "
              f"HF {gcal['hf_greedy_agree']}/{gcal['checked']}", flush=True)
        greedy_evidence["calibration"] = {"n": len(seqs_cal), "hf_vs_fp64": gcal,
                                          "eos_before_last_step": gcal["eos_before_last_step"],
                                          "tokens": _greedy_records(dec_ids, seqs_cal, tokenizer)}

    # ══ DECODER ═══════════════════════════════════════════════════════════════════════════════════════════════════
    if do_dec:
        t1 = time.time()
        calib_dec = C.collect_decoder(model, store_dec, dec_paths, enc_refs_dec, seqs_cal,
                                      sample_seed=0, record_fp64_ref=True, ref_limit=a.ref_limit)
        print(f"[dec] calibration pass: {len(dec_paths)} images ({time.time() - t1:.1f}s); HF vs FP64 decoder logits "
              f"max_abs {max(d['max_abs'] for d in calib_dec['hf_vs_fp64']):.1e}", flush=True)
        t1 = time.time()
        if a.decoder_base:
            base = json.load(open(a.decoder_base))
            base_sha = C.sha256_file(a.decoder_base)
            base_norm = _truncate_css(base["norm"])
            base_sm = _add_recip_design(base["softmax"])
            base_gelu = base.get("softgelu", {})
            gelu_check = _base_gelu_check(base_gelu, calib_dec["gelu"]) if base_gelu else {}
            gel_cfgs, gel_stats = C.fit_decoder_gelu(calib_dec["gelu"])      # cap 191, gelu_new on our maxima
            base_cut = C._cutmax_base_section()
            rows_cal = C.cutmax_rows(calib_dec["logits"], used_only=True)
            cut = C.fit_cutmax_rows(rows_cal, base_cut)
            print(f"[fit] decoder adopted {a.decoder_base} (sha {base_sha[:12]}..): norm {len(base_norm)} sites, "
                  f"softmax {len(base_sm)} sites (recip design added); GELU refitted to gelu_new cap 191 "
                  f"({len(gel_cfgs)} sites); CutMax scaled normalisers refitted on {rows_cal.shape[0]} x {C.VOCAB} rows "
                  f"({time.time() - t1:.1f}s)", flush=True)
            dec_fit = {"config": None, "norm_cfgs": base_norm, "softmax_cfgs": base_sm, "gelu_cfgs": gel_cfgs,
                       "cutmax": cut, "cutmax_base": base_cut,
                       "xmax": {s: float(g["xmax"]) for s, g in gel_cfgs.items()},
                       "fit_stats": {"norm": base.get("meta", {}), "softmax": {}, "gelu": gel_stats,
                                     "cutmax": {"base_schedule": {k: base_cut[k] for k in ("entry_scale", "p", "c", "m")},
                                                "fit": {k: cut[k] for k in ("x_scale", "newton", "sum_scale", "sum_newton")},
                                                "rows_fitted": int(rows_cal.shape[0]), "vocab": int(C.VOCAB),
                                                "used_positions": "0..15"},
                                     "residual": {s: C._compact_residual(v) for s, v in calib_dec["residual"].items()},
                                     "decoder_base": {"path": str(a.decoder_base), "sha256": base_sha,
                                                      "adopted": ["norm", "softmax"], "gelu_base_check": gelu_check}}}
            dec_extra = {
                "runtime": {"LN_CHEB": 1, "SM_CHEB_GS": 1, "SM_GS_FIRST": 1, "GELU_FOLD": 1, "lnf_fold": 0,
                            "GPT2_PACKING": "cachemir_complex", "CKKS_COMPLEX": 1,
                            "note": "decoder: full 50257 vocab, BOS=EOS=50256, 16 generated tokens, cross keys=197"},
                "lnf_fold": 0,
                "decoder_base": {"path": str(a.decoder_base), "sha256": base_sha,
                                 "adopted": ["norm", "softmax"], "refitted": ["softgelu", "cutmax"]},
                "sites": {"norm": len(base_norm), "softmax": len(base_sm), "softgelu": len(gel_cfgs), "cutmax": 1},
                "holdout_status": "pending" if a.validate else "skipped (draft)",
            }
        else:
            dec_fit = C.fit_decoder(calib_dec)
            dec_extra = {
                "runtime": {"LN_CHEB": 1, "SM_CHEB_GS": 1, "SM_GS_FIRST": 1, "GELU_FOLD": 1, "lnf_fold": 0,
                            "GPT2_PACKING": "cachemir_complex", "CKKS_COMPLEX": 1,
                            "note": "decoder: full 50257 vocab, BOS=EOS=50256, 16 generated tokens, cross keys=197"},
                "lnf_fold": 0,
                "sites": {"norm": len(dec_fit["norm_cfgs"]), "softmax": len(dec_fit["softmax_cfgs"]),
                          "softgelu": len(dec_fit["gelu_cfgs"]), "cutmax": 1},
                "holdout_status": "pending" if a.validate else "skipped (draft)",
            }
            print(f"[fit] decoder fitted ({time.time() - t1:.1f}s)", flush=True)
        dec_cfg = {**(dec_fit["config"] if dec_fit["config"] else {
            "model": C._decoder_model_block(), "norm": C._ordered(base_norm), "softmax": C._ordered(base_sm),
            "softgelu": C._ordered(gel_cfgs), "cutmax": cut}), "lnf_fold": 0,
            "meta": C._config_meta("decoder", split, len(calib), len(val), {}, dec_extra)}
        _check_dec_only(dec_cfg, a.nch)
        _write_json(dec_path, dec_cfg)
        print(f"[write] {dec_path} ({dec_path.stat().st_size} B) -- decoder config is usable now", flush=True)

    # ══ VALIDATION ═════════════════════════════════════════════════════════════════════════════════════════════════
    val_enc_stats = dec_val_stats = None
    if a.validate:
        t1 = time.time()
        if do_enc:
            val_enc = C.collect_encoder(model, store_enc, val_paths, xmax=enc_fit["xmax"], sample_seed=4321)
            enc_refs_val = val_enc["enc_refs"]
            print(f"[val] encoder pass: {len(val_paths)} images ({time.time() - t1:.1f}s)", flush=True)
        else:
            enc_refs_val = [W.encoder_ref(store_enc, W.patch_rows(W.preprocess_image(p)))[1] for p in val_paths]
        t1 = time.time()
        seqs_val, gval = _greedy_block(store_dec, enc_refs_val, a.max_new, a.greedy_check_n, model)
        print(f"[val] FP64 greedy prefixes ({time.time() - t1:.1f}s); cross-checks on {gval['checked']}: "
              f"weights.greedy {gval['weights_greedy_agree']}/{gval['checked']}, "
              f"HF {gval['hf_greedy_agree']}/{gval['checked']}", flush=True)
        greedy_evidence["validation"] = {"n": len(seqs_val), "hf_vs_fp64": gval,
                                         "eos_before_last_step": gval["eos_before_last_step"],
                                         "tokens": _greedy_records(val_ids, seqs_val, tokenizer)}
        t1 = time.time()
        val_dec = C.collect_decoder(model, store_dec, val_paths, enc_refs_val, seqs_val,
                                    xmax=(dec_fit["xmax"] if do_dec else None), sample_seed=4321,
                                    record_fp64_ref=True, ref_limit=a.ref_limit)
        print(f"[val] decoder pass: {len(val_paths)} images ({time.time() - t1:.1f}s); HF vs FP64 logits max_abs "
              f"{max(d['max_abs'] for d in val_dec['hf_vs_fp64']):.1e}", flush=True)
        if do_enc:
            enc_val_stats, enc_summary = C.validate_encoder(enc_fit, val_enc, calib_enc["hf_vs_fp64"],
                                                            val_enc["hf_vs_fp64"])
        # decoder validation (against the config just written)
        if not do_dec:
            # decoder-only validation: load the fitted decoder config as the reference fit
            dec_cfg_disk = json.load(open(dec_path))
            base_cut = C._cutmax_base_section()
            dec_fit_v = {"norm_cfgs": dec_cfg_disk["norm"], "softmax_cfgs": dec_cfg_disk["softmax"],
                         "gelu_cfgs": dec_cfg_disk["softgelu"], "cutmax": dec_cfg_disk["cutmax"],
                         "cutmax_base": base_cut}
            dec_val_stats, dec_summary = C.validate_decoder(dec_fit_v, calib_dec, val_dec, greedy_evidence)
        else:
            dec_val_stats, dec_summary = C.validate_decoder(dec_fit, calib_dec, val_dec, greedy_evidence)

    # ══ FINAL CONFIGS (meta.holdout) AND STATS ═════════════════════════════════════════════════════════════════════
    if do_enc:
        enc_extra.update({"holdout_status": "validated" if a.validate else "skipped (draft)"})
        enc_cfg = {**enc_fit["config"], "meta": C._config_meta("encoder", split, len(calib), len(val),
                                                               enc_summary or {}, enc_extra)}
        _write_json(enc_path, enc_cfg)
    if do_dec:
        dec_extra.update({"holdout_status": "validated" if a.validate else "skipped (draft)"})
        if dec_fit["config"]:
            dec_cfg = {**dec_fit["config"], "lnf_fold": 0,
                       "meta": C._config_meta("decoder", split, len(calib), len(val), dec_summary or {}, dec_extra)}
        else:
            dec_cfg = {"model": C._decoder_model_block(), "norm": C._ordered(dec_fit["norm_cfgs"]),
                       "softmax": C._ordered(dec_fit["softmax_cfgs"]),
                       "softgelu": C._ordered(dec_fit["gelu_cfgs"]), "cutmax": dec_fit["cutmax"],
                       "lnf_fold": 0,
                       "meta": C._config_meta("decoder", split, len(calib), len(val), dec_summary or {}, dec_extra)}
        _write_json(dec_path, dec_cfg)
    checks = None
    if do_enc and do_dec:
        checks = C.check_configs(json.load(open(enc_path)), json.load(open(dec_path)), nch=a.nch)
        print(f"[check] configs: {json.dumps(checks['counts'])}; OK", flush=True)
    elif do_enc:
        _check_enc_only(json.load(open(enc_path)), a.nch)
    elif do_dec:
        _check_dec_only(json.load(open(dec_path)), a.nch)

    stats = {
        "schema": C.TOOL_VERSION, "tag": a.tag,
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": {"package": C.PACKAGE, "revision": C.MODEL_REVISION, "weights_sha256": C.WEIGHTS_SHA256,
                  "perseus_commit": C.PERSEUS_COMMIT},
        "dataset": split,
        "runtime": {"torch": _ver("torch"), "transformers": _ver("transformers"), "numpy": np.__version__,
                    "float64": True, "attn_implementation": "eager", "ln_cheb": 1, "sm_cheb_gs": 1,
                    "sm_gs_first": 1, "gelu_fold": 1, "omp_threads": os.environ.get("OMP_NUM_THREADS")},
        "configs": {p: {"path": str(path), "sha256": C.sha256_file(path)}
                    for p, path in (("encoder", enc_path), ("decoder", dec_path)) if path.exists()},
        "greedy": greedy_evidence,
        "config_checks": checks,
    }
    if do_enc:
        stats["encoder"] = {"sites": enc_extra["sites"], "fit": enc_fit["fit_stats"],
                            "holdout": enc_val_stats, "holdout_summary": enc_summary,
                            "hf_vs_fp64": {"calib": {"max_abs": max(d["max_abs"] for d in calib_enc["hf_vs_fp64"]),
                                                     "rel_l2": max(d["rel_l2"] for d in calib_enc["hf_vs_fp64"])},
                                           **({"val": {"max_abs": max(d["max_abs"] for d in val_enc["hf_vs_fp64"]),
                                                       "rel_l2": max(d["rel_l2"] for d in val_enc["hf_vs_fp64"])}}
                                              if val_enc is not None else {})}}
        stats["encoder"]["decoder_calib_images"] = dec_ids if do_dec else None
    if do_dec:
        stats["decoder"] = {"sites": dec_extra["sites"], "fit": dec_fit["fit_stats"],
                            "holdout": dec_val_stats, "holdout_summary": dec_summary,
                            "calibration_images": {"n": len(dec_ids), "ids": dec_ids}}
        if a.decoder_base:
            stats["decoder"]["decoder_base"] = dec_extra["decoder_base"]
    stats = C._round(C._jsonable(stats), 6)
    stats_path = _write_json(a.stats_out, stats)
    print(f"[write] {stats_path} ({stats_path.stat().st_size} B)", flush=True)

    # ── private raw artifacts (server only) ──────────────────────────────────────────────────────────────────────
    if a.raw_dir and do_dec:
        raw = Path(a.raw_dir)
        raw.mkdir(parents=True, exist_ok=True)
        np.save(raw / "decoder_logits_calib.npy", np.stack(calib_dec["logits"], axis=0))
        for part, col in (("encoder", calib_enc if do_enc else None), ("decoder", calib_dec)):
            if col is None:
                continue
            full = {s: {"per_channel_max": v["full"]["per_channel_max"],
                        "per_channel_pos": v["full"]["per_channel_pos"],
                        "per_channel_img": v["full"]["per_channel_img"],
                        "var_quantiles": v["var_quantiles"]}
                    for s, v in col["residual"].items()}
            _write_json(raw / f"residual_{part}_full.json", full)
        if a.validate and val_dec is not None:
            np.save(raw / "decoder_logits_val.npy", np.stack(val_dec["logits"], axis=0))
        _write_json(raw / "greedy_tokens.json", greedy_evidence)
        print(f"[write] raw artifacts under {raw}", flush=True)

    # ── summary ───────────────────────────────────────────────────────────────────────────────────────────────────
    print("\n=== CALIBRATION SUMMARY ===", flush=True)
    if enc_summary:
        print(f"encoder  sites {enc_extra['sites']} | norm max rel err {enc_summary['norm']['max_rel_err']:.2e} "
              f"oob {enc_summary['norm']['oob_total']}/{enc_summary['norm']['n_total']} | "
              f"softmax max |dp| {enc_summary['softmax']['max_abs_prob_err_inband']:.2e} "
              f"oob {enc_summary['softmax']['oob_scores']} | gelu max err {enc_summary['gelu']['max_domain_err']:.2e} "
              f"oob {enc_summary['gelu']['oob_total']}/{enc_summary['gelu']['n_total']}", flush=True)
    if dec_summary:
        print(f"decoder  sites {dec_extra['sites']} | norm max rel err {dec_summary['norm']['max_rel_err']:.2e} "
              f"oob {dec_summary['norm']['oob_total']}/{dec_summary['norm']['n_total']} | "
              f"softmax max |dp| {dec_summary['softmax']['max_abs_prob_err_inband']:.2e} "
              f"oob {dec_summary['softmax']['oob_scores']} | gelu max err {dec_summary['gelu']['max_domain_err']:.2e} "
              f"oob {dec_summary['gelu']['oob_total']}/{dec_summary['gelu']['n_total']}", flush=True)
        cm = dec_summary["cutmax"]
        print(f"cutmax   holdout {cm['holdout_rows']} rows: {cm['argmax_misses']} argmax misses "
              f"(base schedule {cm['baseline_argmax_misses']}), least top mass {cm['least_top_mass']:.4f}, "
              f"most off-mass {cm['most_off_mass']:.3g}, max band ratio {cm['max_band_ratio']:.3f}", flush=True)
    print(f"total {time.time() - t0:.1f}s; configs at {out_dir}", flush=True)
    return 0


def _check_enc_only(enc_cfg, nch):
    """Validate the encoder half only (check_configs needs both; use a minimal decoder placeholder)."""
    from perseus.impl import smcheb
    from perseus.impl.config import parse_gelu, parse_norm, parse_softmax
    issues = []
    if sorted(enc_cfg["norm"]) != sorted(C.ENC_NORM_SITES):
        issues.append(f"encoder norm sites {len(enc_cfg['norm'])}")
    for s, j in enc_cfg["norm"].items():
        cfg = parse_norm(j)
        if cfg.zladder != 1 or cfg.center_scale_sq or not cfg.cheb_coeffs:
            issues.append(f"encoder norm {s}: zladder/centering/cheb")
        if not (j["cheb_lo"] < j["cheb_hi"]):
            issues.append(f"encoder norm {s}: cheb band")
    if sorted(enc_cfg["softmax"]) != sorted(C.ENC_ATTN_SITES):
        issues.append(f"encoder softmax sites {len(enc_cfg['softmax'])}")
    for s, j in enc_cfg["softmax"].items():
        cfg = parse_softmax(j)
        if cfg.exp_mask_fold != 2:
            issues.append(f"encoder softmax {s}: exp_mask_fold")
        try:
            smcheb.rounds(cfg, 197)
        except Exception as e:  # noqa: BLE001
            issues.append(f"encoder softmax {s}: {e}")
    if sorted(enc_cfg["softgelu"]) != sorted(C.ENC_GELU_SITES):
        issues.append(f"encoder softgelu sites {len(enc_cfg['softgelu'])}")
    for s, j in enc_cfg["softgelu"].items():
        cfg = parse_gelu(j)
        e = C._check_gelu_entry(s, j, C._gelu_erf, 5e-3, nch=nch)
        if e > 5e-3:
            issues.append(f"encoder softgelu {s}: err {e:.2e}")
    if issues:
        raise ValueError("encoder config checks failed:\n  - " + "\n  - ".join(issues))
    return {"ok": True, "sites": {"norm": len(enc_cfg["norm"]), "softmax": len(enc_cfg["softmax"]),
                                  "softgelu": len(enc_cfg["softgelu"])}}


def _check_dec_only(dec_cfg, nch):
    from perseus.impl import smcheb
    from perseus.impl.config import parse_cutmax, parse_gelu, parse_norm, parse_softmax
    issues = []
    if sorted(dec_cfg["norm"]) != sorted(C.DEC_NORM_SITES):
        issues.append(f"decoder norm sites {len(dec_cfg['norm'])}")
    for s, j in dec_cfg["norm"].items():
        cfg = parse_norm(j)
        if not cfg.cheb_coeffs or not (j["cheb_lo"] < j["cheb_hi"]):
            issues.append(f"decoder norm {s}: cheb")
        if len(cfg.center_scale_sq) != C.T_DEC:
            issues.append(f"decoder norm {s}: center_scale_sq len {len(cfg.center_scale_sq)}")
    if sorted(dec_cfg["softmax"]) != sorted(C.DEC_ATTN_SITES + C.DEC_XATTN_SITES):
        issues.append(f"decoder softmax sites {len(dec_cfg['softmax'])}")
    for s, j in dec_cfg["softmax"].items():
        cfg = parse_softmax(j)
        if cfg.ref_keys:
            issues.append(f"decoder softmax {s}: ref_keys")
        kc = 197 if s.endswith(".xattn") else 17
        try:
            smcheb.rounds(cfg, kc)
        except Exception as e:  # noqa: BLE001
            issues.append(f"decoder softmax {s}: {e}")
    if sorted(dec_cfg["softgelu"]) != sorted(C.DEC_GELU_SITES):
        issues.append(f"decoder softgelu sites {len(dec_cfg['softgelu'])}")
    for s, j in dec_cfg["softgelu"].items():
        cfg = parse_gelu(j)
        e = C._check_gelu_entry(s, j, C._gelu_new, 5e-3, nch=nch)
        if e > 5e-3:
            issues.append(f"decoder softgelu {s}: err {e:.2e}")
    if "cutmax" not in dec_cfg:
        issues.append("decoder cutmax missing")
    else:
        cm = parse_cutmax(dec_cfg["cutmax"])
        if not cm.iters or any(not it.newton for it in cm.iters) or not cm.sum_newton:
            issues.append("decoder cutmax: scaled normalisers missing")
    if int(dec_cfg.get("lnf_fold", 0)) != 0:
        issues.append(f"decoder lnf_fold {dec_cfg.get('lnf_fold')}")
    if issues:
        raise ValueError("decoder config checks failed:\n  - " + "\n  - ".join(issues))
    return {"ok": True, "sites": {"norm": len(dec_cfg["norm"]), "softmax": len(dec_cfg["softmax"]),
                                  "softgelu": len(dec_cfg["softgelu"]), "cutmax": 1}}


def _ver(mod):
    try:
        return __import__(mod).__version__
    except Exception:
        return None


if __name__ == "__main__":
    sys.exit(main())
