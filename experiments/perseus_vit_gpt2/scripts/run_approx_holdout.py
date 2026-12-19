#!/usr/bin/env python3
"""Run the polynomial-approximation reference on the validation + test holdout sets.

For each image: exact FP64 reference (weights.py) vs the approximate float64 graph
(reference.approx_report with the fitted Perseus-format configs).  Saves
* a sanitized summary JSON (default ``results/approx_reference.json``) with per-image and
  aggregate metrics, CutMax behaviour, and per-site out-of-band ratios;
* optional markdown (``--md``);
* private raw reports under ``$WORK/runs/approx/<image_id>.json`` (when ``--out-dir`` is set).

Run on the server (OMP_NUM_THREADS=4; the configs' mirror switches are set automatically):
    OMP_NUM_THREADS=4 .venv/bin/python experiments/perseus_vit_gpt2/scripts/run_approx_holdout.py
Diagnostic variant that uses the exact (trivially 1.0) BOS kc=1 softmax:
    ... --kc1-exact --out results/approx_reference_kc1_exact.json
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import sys
import time
from pathlib import Path

_EXP_DIR = Path(__file__).resolve().parent.parent
if str(_EXP_DIR) not in sys.path:
    sys.path.insert(0, str(_EXP_DIR))

import data as D  # noqa: E402
import reference as R  # noqa: E402
import weights as W  # noqa: E402

WORK_DEFAULT = W.WORK_DEFAULT
SUMMARY_DEFAULT = _EXP_DIR / "results" / "native_ref_summary.json"
OUT_DEFAULT = _EXP_DIR / "results" / "approx_reference.json"
MD_DEFAULT = _EXP_DIR / "results" / "approx_reference.md"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n", encoding="utf-8")
    tmp.replace(path)


def _oob_merge(acc: dict, oob: dict) -> None:
    """Accumulate one pass's per-site OOB stats into acc[site]."""
    for site, e in oob.get("per_site", {}).items():
        a = acc.setdefault(site, {"kind": e["kind"], "n": 0, "oob": 0,
                                  "min": float("inf"), "max": float("-inf")})
        a["n"] += int(e["n"])
        a["oob"] += int(e["oob"])
        if e["kind"] == "norm":
            a["min"] = min(a["min"], e["z_min"])
            a["max"] = max(a["max"], e["z_max"])
            a["band"] = e["band"]
        elif e["kind"] == "gelu":
            a["min"] = min(a["min"], 0.0)
            a["max"] = max(a["max"], e["max_abs"])
            a["xmax"] = e["xmax"]
        else:
            a["min"] = min(a["min"], e["score_min"])
            a["max"] = max(a["max"], e["score_max"])
            a["clip"] = e["clip"]


def _oob_finalize(acc: dict) -> dict:
    out = {}
    for site, a in sorted(acc.items()):
        e = {"kind": a["kind"], "n": a["n"], "oob": a["oob"],
             "oob_ratio": float(a["oob"] / max(a["n"], 1))}
        if a["kind"] == "norm":
            lo, hi = a["band"]
            # band usage: <= 1 inside [lo, hi]; closer to 1 = closer to an edge
            usage = max(a["max"] / hi if hi > 0 else float("inf"),
                        lo / a["min"] if a["min"] > 0 else float("inf"))
            e.update({"min": a["min"], "max": a["max"], "band": a["band"],
                      "band_usage": float(usage)})
        elif a["kind"] == "gelu":
            e.update({"max_abs": a["max"], "xmax": a["xmax"], "max_ratio": float(a["max"] / a["xmax"])})
        else:
            e.update({"score_min": a["min"], "score_max": a["max"], "clip": a["clip"]})
        out[site] = e
    return out


def _entry(rep: dict, rec: dict, exact_tokens: list[int]) -> dict:
    ex = rep["exact"]["tokens"]
    ap = rep["approx"]["tokens"]
    lr = rep["logits_approx_vs_exact_on_exact_prefix"]
    lra = lr["aggregate"]
    enc = rep["encoder_approx_vs_exact"]
    kv = rep["cross_kv_approx_vs_exact"]
    toks = rep["tokens_approx_vs_exact"]
    cut = rep["cutmax"]
    cut_entry = {"ran": bool(cut.get("ran"))}
    if cut.get("ran"):
        cm_tokens = cut.get("argmax_tokens", [])
        it_ratios = [float(i["max_ratio"]) for i in cut.get("iters", [])]
        cut_entry.update({
            "used_for_argmax": bool(cut.get("used_for_argmax")),
            "argmax_hit_rate": cut["argmax_hit_rate"],
            "argmax_misses": int(cut["rows"] - cut["argmax_hits"]),
            "iter_max_ratio": it_ratios,
            "sum_max_ratio": float(cut["sum"]["max_ratio"]),
            "sum_frac_over": float(cut["sum"]["frac_over"]),
            "band_max_ratio": float(max(it_ratios + [cut["sum"]["max_ratio"]])),
            "band_frac_over_max": float(max([i["frac_over"] for i in cut.get("iters", [])] + [cut["sum"]["frac_over"]])),
            "tokens": cm_tokens,
            "tokens_equal_exact": bool(cm_tokens == ex),
        })
    else:
        cut_entry["reason"] = cut.get("reason", cut.get("error"))
    return {
        "id": rec["id"], "split": rec["split"],
        "content_tag": rec["content_tag"], "content_subtag": rec["content_subtag"],
        "caption_exact": rep["exact"]["caption"],
        "caption_approx": rep["approx"]["caption"],
        "caption_approx_argmax": rep["approx"].get("argmax_caption", ""),
        "exact_tokens": ex, "approx_tokens": ap,
        "approx_argmax_tokens": rep["approx"]["argmax_tokens"],
        "tokens_equal": toks["equal"],
        "first_divergence": toks["first_divergence"],
        "common_prefix_len": toks["common_prefix_len"],
        "top1_agreement": lra["top1_agreement"],
        "mean_top5_overlap": lra["mean_top5_overlap"],
        "encoder": {
            "ln_rel_l2": enc["ln"]["rel_l2"], "ln_max_abs": enc["ln"]["max_abs"],
            "worst_block_rel_l2": enc["worst_block_rel_l2"],
            "mean_block_rel_l2": enc["mean_block_rel_l2"],
            "block_rel_l2": [enc["blocks"][f"block_{li:02d}"]["rel_l2"] for li in range(12)],
        },
        "cross_kv": {"worst_rel_l2": kv["worst_rel_l2"], "mean_rel_l2": kv["mean_rel_l2"]},
        "logits": {
            "mean_rel_l2": lra["mean_rel_l2"], "max_rel_l2": lra["max_rel_l2"],
            "mean_max_abs": lra["mean_max_abs"], "max_max_abs": lra["max_max_abs"],
            "pooled_rel_l2": lra["pooled_rel_l2"], "pooled_cosine": lra["pooled_cosine"],
            "top1_agreement": lra["top1_agreement"],
            "mean_top5_overlap": lra["mean_top5_overlap"],
            "first_divergence": lra.get("first_divergence"),
            "per_step_rel_l2": [s["rel_l2"] for s in lr["per_step"]],
            "per_step_max_abs": [s["max_abs"] for s in lr["per_step"]],
            "per_step_top1_agree": [s["top1_agree"] for s in lr["per_step"]],
            "per_step_margin_ref": [s["margin_reference"] for s in lr["per_step"]],
            "per_step_margin_ap": [s["margin_candidate"] for s in lr["per_step"]],
        },
        "cutmax": cut_entry,
        "oob": {k: rep["oob"][k]["aggregate"] for k in ("encoder", "decoder_greedy", "decoder_teacher_forced")},
        "timings_s": {k: round(float(v), 3) for k, v in rep["timings"].items()},
    }


def _aggregate(entries: list[dict], oob_sites: dict) -> dict:
    def mean(v):
        v = [x for x in v if x is not None]
        return float(sum(v) / len(v)) if v else None
    def mx(v):
        v = [x for x in v if x is not None]
        return float(max(v)) if v else None
    per_step_rel = [s for e in entries for s in e["logits"]["per_step_rel_l2"]]
    per_step_top1 = [s for e in entries for s in e["logits"]["per_step_top1_agree"]]
    cut_entries = [e for e in entries if e["cutmax"].get("ran")]
    if cut_entries:
        cut_agg = {
            "ran": True, "rows": sum(len(e["exact_tokens"]) for e in cut_entries),
            "argmax_miss_total": sum(e["cutmax"]["argmax_misses"] for e in cut_entries),
            "argmax_hit_rate": mean([e["cutmax"]["argmax_hit_rate"] for e in cut_entries]),
            "min_hit_rate": min(e["cutmax"]["argmax_hit_rate"] for e in cut_entries),
            "max_band_ratio": mx([e["cutmax"]["band_max_ratio"] for e in cut_entries]),
            "max_band_frac_over": mx([e["cutmax"]["band_frac_over_max"] for e in cut_entries]),
            "tokens_equal_exact": sum(1 for e in cut_entries if e["cutmax"]["tokens_equal_exact"]),
        }
    else:
        cut_agg = {"ran": False}
    return {
        "num_images": len(entries),
        "splits": {s: sum(1 for e in entries if e["split"] == s) for s in ("validation", "test")},
        "tokens_equal": sum(1 for e in entries if e["tokens_equal"]),
        "first_divergence_none": sum(1 for e in entries if e["first_divergence"] is None),
        "top1_agreement_mean": mean([e["top1_agreement"] for e in entries]),
        "top1_agreement_min": min(e["top1_agreement"] for e in entries),
        "mean_top5_overlap_mean": mean([e["mean_top5_overlap"] for e in entries]),
        "encoder_ln_rel_l2_mean": mean([e["encoder"]["ln_rel_l2"] for e in entries]),
        "encoder_ln_rel_l2_max": mx([e["encoder"]["ln_rel_l2"] for e in entries]),
        "encoder_worst_block_rel_l2_mean": mean([e["encoder"]["worst_block_rel_l2"] for e in entries]),
        "encoder_worst_block_rel_l2_max": mx([e["encoder"]["worst_block_rel_l2"] for e in entries]),
        "cross_kv_worst_rel_l2_mean": mean([e["cross_kv"]["worst_rel_l2"] for e in entries]),
        "cross_kv_worst_rel_l2_max": mx([e["cross_kv"]["worst_rel_l2"] for e in entries]),
        "logits_mean_rel_l2_mean": mean([e["logits"]["mean_rel_l2"] for e in entries]),
        "logits_mean_rel_l2_max": mx([e["logits"]["mean_rel_l2"] for e in entries]),
        "logits_max_rel_l2_max": mx([e["logits"]["max_rel_l2"] for e in entries]),
        "logits_mean_max_abs_mean": mean([e["logits"]["mean_max_abs"] for e in entries]),
        "logits_max_max_abs_max": mx([e["logits"]["max_max_abs"] for e in entries]),
        "logits_per_step_rel_l2_mean": mean(per_step_rel),
        "logits_per_step_rel_l2_max": mx(per_step_rel),
        "logits_per_step_top1_agree_min": min(per_step_top1) if per_step_top1 else None,
        "cutmax": cut_agg,
        "oob": {
            "encoder_oob": sum(e["oob"]["encoder"]["oob"] for e in entries),
            "encoder_n": sum(e["oob"]["encoder"]["n"] for e in entries),
            "decoder_greedy_oob": sum(e["oob"]["decoder_greedy"]["oob"] for e in entries),
            "decoder_greedy_n": sum(e["oob"]["decoder_greedy"]["n"] for e in entries),
            "decoder_tf_oob": sum(e["oob"]["decoder_teacher_forced"]["oob"] for e in entries),
            "decoder_tf_n": sum(e["oob"]["decoder_teacher_forced"]["n"] for e in entries),
        },
        "oob_per_site": {k: _oob_finalize(v) for k, v in oob_sites.items()},
        "timings_s": {
            "approx_encoder_s_mean": mean([e["timings_s"]["approx_encoder_s"] for e in entries]),
            "approx_greedy_s_mean": mean([e["timings_s"]["approx_greedy_s"] for e in entries]),
            "approx_tf_s_mean": mean([e["timings_s"]["approx_tf_s"] for e in entries]),
            "exact_s_mean": mean([e["timings_s"]["exact_s"] for e in entries]),
            "total_s_mean": mean([e["timings_s"]["total_s"] for e in entries]),
            "total_s_max": mx([e["timings_s"]["total_s"] for e in entries]),
        },
    }


def _write_md(summary: dict, path: Path) -> None:
    run, agg = summary["run"], summary["aggregates"]
    lines = ["# Polynomial-approximation reference on the holdout sets (fitted configs)\n"]
    lines.append(f"Configs: encoder sha256 `{run['configs']['encoder_sha256']}`, decoder sha256 "
                 f"`{run['configs']['decoder_sha256']}` (Perseus-format; `perseus.impl.config.load_configs`).  "
                 f"Mirror env: {run['settings']['mirror_env']}; kc1_exact={run['settings']['kc1_exact']}.")
    lines.append(f"Model `{W.MODEL_ID}` @ `{W.MODEL_REV}`; reference = exact FP64 (`weights.py`), "
                 f"candidate = approximate float64 graph (`reference.approx_report`); "
                 f"images = {agg['num_images']} ({agg['splits']}); run {run['started_at']} → {run['finished_at']} "
                 f"({run['run_seconds']:.0f} s).\n")
    lines.append("## Aggregate\n")
    lines.append("| quantity | value |\n|---|---|")
    lines.append(f"| greedy tokens identical (16/16) | {agg['tokens_equal']}/{agg['num_images']} |")
    lines.append(f"| first divergence | none on {agg['first_divergence_none']}/{agg['num_images']} |")
    lines.append(f"| per-step top-1 agreement (mean / min) | {agg['top1_agreement_mean']:.4f} / {agg['top1_agreement_min']:.4f} |")
    lines.append(f"| mean top-5 overlap | {agg['mean_top5_overlap_mean']:.4f} |")
    lines.append(f"| encoder final LN rel_l2 (mean / max) | {agg['encoder_ln_rel_l2_mean']:.3e} / {agg['encoder_ln_rel_l2_max']:.3e} |")
    lines.append(f"| encoder worst block rel_l2 (mean / max) | {agg['encoder_worst_block_rel_l2_mean']:.3e} / {agg['encoder_worst_block_rel_l2_max']:.3e} |")
    lines.append(f"| cross K/V worst rel_l2 (mean / max) | {agg['cross_kv_worst_rel_l2_mean']:.3e} / {agg['cross_kv_worst_rel_l2_max']:.3e} |")
    lines.append(f"| logits rel_l2 per step (mean / max) | {agg['logits_mean_rel_l2_mean']:.4f} / {agg['logits_mean_rel_l2_max']:.4f} |")
    lines.append(f"| worst single-step logits rel_l2 | {agg['logits_max_rel_l2_max']:.4f} |")
    lines.append(f"| logits max_abs (mean of per-image means / worst) | {agg['logits_mean_max_abs_mean']:.3f} / {agg['logits_max_max_abs_max']:.3f} |")
    lines.append(f"| logits rel_l2 over all image-steps (mean / max) | {agg['logits_per_step_rel_l2_mean']:.4f} / {agg['logits_per_step_rel_l2_max']:.4f} |")
    lines.append(f"| per-step top-1 agreement minimum | {agg['logits_per_step_top1_agree_min']:.4f} |")
    c = agg["cutmax"]
    if c.get("ran"):
        lines.append(f"| CutMax argmax hit rate (rows) | {c['argmax_hit_rate']:.4f} ({c['rows'] - c['argmax_miss_total']}/{c['rows']}); misses {c['argmax_miss_total']} |")
        lines.append(f"| CutMax band max ratio / max frac over | {c['max_band_ratio']:.3f} / {c['max_band_frac_over']:.3f} |")
        lines.append(f"| CutMax argmax tokens == exact | {c['tokens_equal_exact']}/{agg['num_images']} |")
    oob = agg["oob"]
    lines.append(f"| OOB encoder | {oob['encoder_oob']}/{oob['encoder_n']} |")
    lines.append(f"| OOB decoder (greedy pass) | {oob['decoder_greedy_oob']}/{oob['decoder_greedy_n']} |")
    lines.append(f"| OOB decoder (teacher-forced pass) | {oob['decoder_tf_oob']}/{oob['decoder_tf_n']} |")
    t = agg["timings_s"]
    lines.append(f"| wall time per image (mean encoder / greedy / tf / total) | {t['approx_encoder_s_mean']:.1f} / {t['approx_greedy_s_mean']:.1f} / {t['approx_tf_s_mean']:.1f} / {t['total_s_mean']:.1f} s |")
    lines.append("")
    lines.append("## Per image\n")
    lines.append("| id | split | tag | token eq | mean logits rel_l2 | max step rel_l2 | top1 | enc LN rel_l2 | worst block | KV worst | CutMax hit/band | OOB (enc/dec) |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for e in summary["images"]:
        cm = e["cutmax"]
        cm_s = (f"{cm['argmax_hit_rate']:.2f}/{cm['band_max_ratio']:.2f}" if cm.get("ran") else "-")
        lines.append(f"| {e['id']} | {e['split']} | {e['content_tag']} | {'yes' if e['tokens_equal'] else 'no@'+str(e['first_divergence'])} | "
                     f"{e['logits']['mean_rel_l2']:.4f} | {e['logits']['max_rel_l2']:.4f} | {e['top1_agreement']:.3f} | "
                     f"{e['encoder']['ln_rel_l2']:.2e} | {e['encoder']['worst_block_rel_l2']:.2e} | {e['cross_kv']['worst_rel_l2']:.2e} | "
                     f"{cm_s} | {e['oob']['encoder']['oob']}/{e['oob']['decoder_greedy']['oob']} |")
    lines.append("")
    lines.append("## Out-of-band ratios per site (aggregated over all holdout images)\n")
    for pass_name, label in (("encoder", "encoder"), ("decoder_greedy", "decoder (greedy pass)"),
                             ("decoder_teacher_forced", "decoder (teacher-forced pass)")):
        sites = agg["oob_per_site"].get(pass_name, {})
        if not sites:
            continue
        total_n = sum(s["n"] for s in sites.values())
        total_oob = sum(s["oob"] for s in sites.values())
        lines.append(f"### {label}: OOB {total_oob}/{total_n} (ratio {total_oob / max(total_n,1):.2e})\n")
        worst = sorted(((k, v) for k, v in sites.items() if v["oob"]), key=lambda kv: -kv[1]["oob_ratio"])[:8]
        if worst:
            lines.append("| site | kind | oob/n | ratio | worst range vs band |\n|---|---|---|---|---|")
            for k, v in worst:
                if v["kind"] == "norm":
                    rng = f"z [{v['min']:.3g},{v['max']:.3g}] vs [{v['band'][0]:.3g},{v['band'][1]:.3g}]"
                elif v["kind"] == "gelu":
                    rng = f"max|u| {v['max_abs']:.3g} vs xmax {v['xmax']:.3g}"
                else:
                    rng = f"score [{v['score_min']:.3g},{v['score_max']:.3g}] vs [{v['clip'][0]:.3g},{v['clip'][1]:.3g}]"
                lines.append(f"| {k} | {v['kind']} | {v['oob']}/{v['n']} | {v['oob_ratio']:.2e} | {rng} |")
            lines.append("")
        else:
            lines.append("No out-of-band values at any site.\n")
    lines.append("Per-site details for every site are in `results/approx_reference.json` → `aggregates.oob_per_site`.\n")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits", default="validation,test")
    ap.add_argument("--ids", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--configs-dir", default=str(_EXP_DIR / "configs"))
    ap.add_argument("--summary", default=str(SUMMARY_DEFAULT), help="native reference summary (exact tokens/captions)")
    ap.add_argument("--out", default=str(OUT_DEFAULT))
    ap.add_argument("--md", default=str(MD_DEFAULT), help="markdown path ('' to skip)")
    ap.add_argument("--out-dir", default=os.path.join(WORK_DEFAULT, "runs", "approx"), help="private per-image raw reports ('' to skip)")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--max-new", type=int, default=W.MAX_NEW)
    ap.add_argument("--use-cutmax", action="store_true", default=True)
    ap.add_argument("--no-cutmax", dest="use_cutmax", action="store_false")
    ap.add_argument("--kc1-exact", action="store_true", help="diagnostic: exact (1.0) BOS kc=1 softmax")
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    cfg_dir = Path(args.configs_dir)
    enc_path, dec_path = cfg_dir / "encoder_configs.json", cfg_dir / "decoder_configs.json"
    for p in (enc_path, dec_path):
        if not p.exists():
            raise SystemExit(f"config missing: {p}")
    # snapshot the config hashes before loading so the summary names exactly the files used
    cfg_hashes = {"encoder_sha256": _sha256(enc_path), "decoder_sha256": _sha256(dec_path),
                  "encoder_bytes": enc_path.stat().st_size, "decoder_bytes": dec_path.stat().st_size}
    enc_cfg, dec_cfg = R._approx_load_configs(str(enc_path)), R._approx_load_configs(str(dec_path))
    R._configure_mirror_env(enc_cfg, dec_cfg)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(W.model_dir()), local_files_only=True)

    manifest = D.load_manifest(args.manifest)
    data_root = D.data_root(args.data_root)
    native = json.loads(Path(args.summary).read_text(encoding="utf-8"))
    native_by_id = {e["id"]: e for e in native["images"]}
    if args.ids:
        recs = [D.record(i.strip(), manifest) for i in args.ids.split(",") if i.strip()]
    else:
        recs = [r for s in args.splits.split(",") if s.strip() for r in D.records(s.strip(), manifest)]
    if args.limit is not None:
        recs = recs[: args.limit]

    out_dir = Path(args.out_dir) if args.out_dir else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    started_at = _dt.datetime.now().astimezone().isoformat(timespec="seconds")
    t0 = time.perf_counter()
    entries: list[dict] = []
    oob_sites: dict = {"encoder": {}, "decoder_greedy": {}, "decoder_teacher_forced": {}}
    failures = []
    for i, rec in enumerate(recs, 1):
        iid = rec["id"]
        raw_path = (out_dir / f"{iid}.json") if out_dir else None
        try:
            if args.skip_existing and raw_path is not None and raw_path.exists():
                rep = json.loads(raw_path.read_text(encoding="utf-8"))
            else:
                img = D.image_path(rec, root=data_root, manifest=manifest)
                exact_tokens = native_by_id[iid]["fixed16_ids"]
                t1 = time.perf_counter()
                rep = R.approx_report(img, enc_configs=enc_cfg, dec_configs=dec_cfg,
                                      max_new=args.max_new, use_cutmax=args.use_cutmax,
                                      exact_tokens=exact_tokens, tokenizer=tok,
                                      kc1_exact=args.kc1_exact)
                rep["wall_seconds"] = round(time.perf_counter() - t1, 3)
                if raw_path is not None:
                    _atomic_json(raw_path, rep)
            e = _entry(rep, rec, native_by_id[iid]["fixed16_ids"])
            entries.append(e)
            for k in oob_sites:
                _oob_merge(oob_sites[k], rep["oob"][k])
            print(f"[{i}/{len(recs)}] {iid} [{rec['split']}/{rec['content_tag']}] "
                  f"tokens={'eq' if e['tokens_equal'] else 'DIV@'+str(e['first_divergence'])} "
                  f"logits mean={e['logits']['mean_rel_l2']:.4f} max={e['logits']['max_rel_l2']:.4f} "
                  f"top1={e['top1_agreement']:.2f} enc_ln={e['encoder']['ln_rel_l2']:.2e} "
                  f"cutmax_hit={e['cutmax'].get('argmax_hit_rate', '-')} oob_enc={e['oob']['encoder']['oob']} "
                  f"oob_dec={e['oob']['decoder_greedy']['oob']} t={e['timings_s']['total_s']:.1f}s", flush=True)
        except Exception as ex:  # keep going, report at end
            failures.append({"id": iid, "error": f"{type(ex).__name__}: {ex}"})
            print(f"[{i}/{len(recs)}] {iid} FAILED: {type(ex).__name__}: {ex}", flush=True)
            import traceback
            traceback.print_exc()

    finished_at = _dt.datetime.now().astimezone().isoformat(timespec="seconds")
    changed = [k for k, p in (("encoder_sha256", enc_path), ("decoder_sha256", dec_path))
               if _sha256(p) != cfg_hashes[k]]
    if changed:
        print(f"[WARN] config files changed during the run: {changed}; rerun with stable configs", flush=True)
        cfg_hashes["changed_during_run"] = changed
    summary = {
        "schema": "medveil-vitgpt2-approx-holdout/v1",
        "run": {
            "started_at": started_at, "finished_at": finished_at,
            "status": "completed" if not failures else "completed_with_failures",
            "run_seconds": round(time.perf_counter() - t0, 1),
            "configs": {
                "encoder": "experiments/perseus_vit_gpt2/configs/encoder_configs.json",
                "decoder": "experiments/perseus_vit_gpt2/configs/decoder_configs.json",
                **cfg_hashes,
            },
            "settings": {"max_new": args.max_new, "use_cutmax": bool(args.use_cutmax),
                         "kc1_exact": bool(args.kc1_exact),
                         "mirror_env": {k: os.environ.get(k) for k in ("SM_CHEB_GS", "LN_CHEB", "SM_GS_FIRST", "OMP_NUM_THREADS")},
                         "sites": ["norm", "softmax", "gelu"]},
            "reference": "exact FP64 weights.py (encoder_ref/cross_kv/decoder_ref/greedy); approx = reference.approx_report",
            "exact_tokens_source": "results/native_ref_summary.json (fixed16 ids; HF == FP64 on all 48 images)",
            "raw_reports_private": "$WORK/runs/approx/<id>.json" if out_dir else None,
        },
        "config_notes": {
            "encoder_norm_sites": len(enc_cfg.norm), "encoder_softmax_sites": len(enc_cfg.softmax),
            "encoder_gelu_sites": len(enc_cfg.gelu),
            "decoder_norm_sites": len(dec_cfg.norm), "decoder_softmax_sites": len(dec_cfg.softmax),
            "decoder_gelu_sites": len(dec_cfg.gelu), "decoder_cutmax": dec_cfg.cutmax is not None,
            "lnf_fold": getattr(dec_cfg, "lnf_fold", 0),
        },
        "images": entries,
        "aggregates": _aggregate(entries, oob_sites),
        "failures": failures,
    }
    _atomic_json(Path(args.out), summary)
    if args.md:
        _write_md(summary, Path(args.md))
        # keep the earlier smoke report as a separate artifact untouched
    print(f"[done] {len(entries)}/{len(recs)} images in {summary['run']['run_seconds']:.0f}s; -> {args.out}", flush=True)
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
