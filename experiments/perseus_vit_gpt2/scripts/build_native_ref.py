#!/usr/bin/env python3
"""Build the native HF + FP64 reference bundle for the frozen MedVeil-I2T image sets.

Outputs
-------
* ``$WORK/runs/ref/<image_id>/`` (private): 7 npz files with every official intermediate tensor
  and all 50257 logits per step, plus ``meta.json`` (per-image metrics, sequences, timings).
* ``$WORK/runs/ref/RUN_META.json`` (private): run-level checkpoint/version info and full
  checkpoint report.
* ``experiments/perseus_vit_gpt2/results/native_ref_summary.json`` (sanitized, committed):
  per-image captions, fixed-16 sequences, FP64-vs-HF per-stage metrics, timings; aggregate stats.
* ``experiments/perseus_vit_gpt2/results/checkpoint_report.json`` (sanitized, committed):
  bin/safetensors sha256 verification and tied-LM-head evidence.

Usage (server, from the repo root):
    .venv/bin/python experiments/perseus_vit_gpt2/scripts/build_native_ref.py
    ... --splits validation,test              # only those splits (in that order)
    ... --ids coco_airplane_000000005477,...  # specific frozen image ids
    ... --skip-existing                       # resume: reuse runs/ref/<id>/meta.json
    ... --checkpoint-only                     # verify/convert checkpoint and exit
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import sys
import time
from pathlib import Path

_REPO_DIR = Path(__file__).resolve().parent.parent
if str(_REPO_DIR) not in sys.path:
    sys.path.insert(0, str(_REPO_DIR))

import data as D  # noqa: E402
import metrics as M  # noqa: E402
import reference as R  # noqa: E402
import weights as W  # noqa: E402

WORK_DEFAULT = W.WORK_DEFAULT
REF_ROOT_DEFAULT = os.path.join(WORK_DEFAULT, "runs", "ref")
SUMMARY_DEFAULT = _REPO_DIR / "results" / "native_ref_summary.json"
CHECKPOINT_REPORT_DEFAULT = _REPO_DIR / "results" / "checkpoint_report.json"
MD_DEFAULT = _REPO_DIR / "results" / "native_ref_summary.md"
DEFAULT_SPLITS = "validation,test,calibration"  # holdouts first


def _sanitize_checkpoint(report: dict) -> dict:
    """Strip absolute private paths from the committed checkpoint report."""
    r = json.loads(json.dumps(report))
    r["model_dir"] = "weights/hf_vit_gpt2_dc68f91"
    r["pytorch_model_bin"]["file"] = "pytorch_model.bin"
    r["model_safetensors"]["file"] = "model.safetensors"
    wm = r.get("model_safetensors", {}).get("weights_meta")
    if isinstance(wm, dict):
        wm.pop("converted_by", None)
    return r


def _atomic_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n", encoding="utf-8")
    tmp.replace(path)


def _aggregate(entries: list[dict]) -> dict:
    if not entries:
        return {}
    def mean(vals):
        vals = [v for v in vals if v is not None]
        return float(sum(vals) / len(vals)) if vals else None
    def median(vals):
        vals = sorted(v for v in vals if v is not None)
        if not vals:
            return None
        n = len(vals)
        return float(vals[n // 2] if n % 2 else 0.5 * (vals[n // 2 - 1] + vals[n // 2]))
    stages = ["preprocess_hf_s", "preprocess_weights_s", "encoder_hf_s", "generate_hf_s",
              "decoder_fixed_hf_s", "fp64_encoder_s", "fp64_cross_kv_s", "fp64_greedy_decoder_s",
              "fp64_greedy_fn_verify_s", "save_s", "total_s"]
    timings = {s: {"mean": mean([e["timings_s"].get(s) for e in entries]),
                   "median": median([e["timings_s"].get(s) for e in entries]),
                   "min": min([e["timings_s"][s] for e in entries if s in e["timings_s"]], default=None),
                   "max": max([e["timings_s"][s] for e in entries if s in e["timings_s"]], default=None)}
               for s in stages}
    lr = [e["fp64_vs_hf"]["logits"] for e in entries]
    per_step_rel = [v for e in entries for v in e["fp64_vs_hf"]["logits"]["per_step_rel_l2"]]
    return {
        "num_images": len(entries),
        "splits": {s: sum(1 for e in entries if e["split"] == s) for s in D.SPLITS},
        "hf_generate_ended_with_eos": sum(1 for e in entries if e["hf_generate_eos_step"] is not None),
        "fixed16_eos_step_distribution": {
            str(k): sum(1 for e in entries if e["fixed16_eos_step"] == k)
            for k in sorted({e["fixed16_eos_step"] for e in entries}, key=lambda x: (x is None, x))
        },
        "hf_generate_stopped_at_first_eos": sum(
            1 for e in entries if e["hf_generate_vs_fixed"]["generate_stopped_at_first_eos"]),
        "hf_generate_matches_fixed_prefix": sum(
            1 for e in entries if e["hf_generate_vs_fixed"]["generate_ids_match_fixed_prefix"]),
        "tokens_fp64_vs_hf_equal": sum(1 for e in entries if e["tokens_fp64_vs_hf"]["equal"]),
        "tokens_fp64_vs_hf_first_divergence_none": sum(
            1 for e in entries if e["tokens_fp64_vs_hf"]["first_divergence"] is None),
        "fp64_greedy_stepwise_fallback_used": sum(
            1 for e in entries if e.get("fp64_greedy_stepwise_used")),
        "fp64_greedy_verified_against_weights_greedy": sum(
            1 for e in entries if e.get("fp64_greedy_verified_against_weights_greedy")),
        "fp64_greedy_verification_failed": sum(
            1 for e in entries if e.get("fp64_greedy_verified_against_weights_greedy") is False),
        "pixels_max_abs_max": max((e["fp64_vs_hf"]["pixels"]["max_abs"] for e in entries), default=None),
        "pixels_rel_l2_mean": mean([e["fp64_vs_hf"]["pixels"]["rel_l2"] for e in entries]),
        "encoder_patch_embed_rel_l2_mean": mean([e["fp64_vs_hf"]["encoder_patch_embed"]["rel_l2"] for e in entries]),
        "encoder_embeddings_rel_l2_mean": mean([e["fp64_vs_hf"]["encoder_embeddings"]["rel_l2"] for e in entries]),
        "encoder_block_rel_l2_mean": mean([v for e in entries for v in e["fp64_vs_hf"]["encoder_block_rel_l2"]]),
        "encoder_block_rel_l2_max": max((v for e in entries for v in e["fp64_vs_hf"]["encoder_block_rel_l2"]), default=None),
        "encoder_ln_rel_l2_mean": mean([e["fp64_vs_hf"]["encoder_ln"]["rel_l2"] for e in entries]),
        "encoder_ln_rel_l2_max": max((e["fp64_vs_hf"]["encoder_ln"]["rel_l2"] for e in entries), default=None),
        "cross_kv_rel_l2_mean_of_worst": mean([e["fp64_vs_hf"]["cross_kv_worst_rel_l2"] for e in entries]),
        "cross_kv_rel_l2_max_of_worst": max((e["fp64_vs_hf"]["cross_kv_worst_rel_l2"] for e in entries), default=None),
        "logits_mean_rel_l2_mean": mean([x["mean_rel_l2"] for x in lr]),
        "logits_mean_rel_l2_max": max((x["mean_rel_l2"] for x in lr), default=None),
        "logits_per_step_rel_l2_mean": mean(per_step_rel),
        "logits_per_step_rel_l2_max": max(per_step_rel, default=None),
        "logits_top1_agreement_mean": mean([x["top1_agreement"] for x in lr]),
        "logits_top1_agreement_min": min((x["top1_agreement"] for x in lr), default=None),
        "logits_mean_top5_overlap_mean": mean([x["mean_top5_overlap"] for x in lr]),
        "logits_mean_max_abs_max": max((x["max_max_abs"] for x in lr), default=None),
        "timings_s": timings,
    }


def _write_markdown(summary: dict, path: Path) -> None:
    run = summary["run"]
    agg = summary["aggregates"]
    t = agg.get("timings_s", {})
    def tm(k):
        v = t.get(k, {})
        return f"{v.get('mean', 0):.3f} / {v.get('median', 0):.3f}" if v.get("mean") is not None else "-"
    lines = []
    lines.append("# Native HF / FP64 reference summary (ViT-GPT2)\n")
    lines.append(f"Model: `{W.MODEL_ID}` @ `{W.MODEL_REV}`; checkpoint sha256 `{run['checkpoint']['pytorch_model_bin_sha256']}`")
    lines.append(f"(safetensors `{run['checkpoint']['model_safetensors_sha256']}`), tied LM head: "
                 f"{run['checkpoint']['lm_head_tied']}.\n")
    lines.append(f"Environment: torch {run['versions']['torch']}, transformers {run['versions']['transformers']}, "
                 f"processor {run['versions']['processor_class']}, tokenizer {run['versions']['tokenizer_class']}, "
                 f"CPU.  Run: {run['started_at']} → {run['finished_at']}.\n")
    lines.append(f"Images: {agg['num_images']} ({agg['splits']}); HF generate ended with EOS on "
                 f"{agg['hf_generate_ended_with_eos']}/{agg['num_images']} images; HF generate matched the fixed-16 prefix "
                 f"on {agg['hf_generate_matches_fixed_prefix']}/{agg['num_images']} and stopped at the first EOS on "
                 f"{agg['hf_generate_stopped_at_first_eos']}/{agg['num_images']}.\n")
    lines.append("Greedy rule: BOS = EOS = 50256, do_sample=False, num_beams=1, full vocabulary, no suppression. "
                 "`fixed16` ignores EOS and always runs 16 steps; `hf_generate` stops at EOS; the client truncates at "
                 "the first EOS of the fixed-16 sequence.\n")
    lines.append("## FP64 (weights.py) vs HF native (float32)\n")
    lines.append("| stage | metric | value |\n|---|---|---|")
    lines.append(f"| pixels HF processor vs weights.preprocess_image | max abs | {agg['pixels_max_abs_max']:.3e} |")
    lines.append(f"| pixels | mean rel_l2 | {agg['pixels_rel_l2_mean']:.3e} |")
    lines.append(f"| encoder patch embedding | mean rel_l2 | {agg['encoder_patch_embed_rel_l2_mean']:.3e} |")
    lines.append(f"| encoder pre-block embeddings | mean rel_l2 | {agg['encoder_embeddings_rel_l2_mean']:.3e} |")
    lines.append(f"| encoder 12 blocks | mean / max rel_l2 | {agg['encoder_block_rel_l2_mean']:.3e} / {agg['encoder_block_rel_l2_max']:.3e} |")
    lines.append(f"| encoder final LN | mean / max rel_l2 | {agg['encoder_ln_rel_l2_mean']:.3e} / {agg['encoder_ln_rel_l2_max']:.3e} |")
    lines.append(f"| cross K/V (per-layer worst) | mean / max rel_l2 | {agg['cross_kv_rel_l2_mean_of_worst']:.3e} / {agg['cross_kv_rel_l2_max_of_worst']:.3e} |")
    lines.append(f"| decoder logits (16 steps, 50257) | mean-step / max-step rel_l2 | {agg['logits_mean_rel_l2_mean']:.3e} / {agg['logits_mean_rel_l2_max']:.3e} |")
    lines.append(f"| decoder logits, all steps pooled | mean / max per-step rel_l2 | {agg['logits_per_step_rel_l2_mean']:.3e} / {agg['logits_per_step_rel_l2_max']:.3e} |")
    lines.append(f"| decoder logits | top1 agreement mean / min | {agg['logits_top1_agreement_mean']:.4f} / {agg['logits_top1_agreement_min']:.4f} |")
    lines.append(f"| decoder logits | mean top5 overlap | {agg['logits_mean_top5_overlap_mean']:.4f} |")
    lines.append(f"| FP64 greedy vs HF fixed-16 | identical token ids | {agg['tokens_fp64_vs_hf_equal']}/{agg['num_images']} |")
    lines.append("")
    lines.append("## Wall times (CPU, seconds per image; mean / median)\n")
    lines.append("| stage | mean / median |\n|---|---|")
    for k, label in [("preprocess_hf_s", "HF AutoImageProcessor preprocessing"),
                     ("preprocess_weights_s", "weights.preprocess_image"),
                     ("encoder_hf_s", "HF encoder forward"),
                     ("generate_hf_s", "HF model.generate (EOS stop)"),
                     ("decoder_fixed_hf_s", "HF fixed-16 greedy loop (hooks on)"),
                     ("fp64_encoder_s", "FP64 encoder (weights.py)"),
                     ("fp64_cross_kv_s", "FP64 cross K/V"),
                     ("fp64_greedy_decoder_s", "FP64 greedy 16 steps (one teacher-forced pass + rare fallback)"),
                     ("fp64_greedy_fn_verify_s", "slow weights.greedy step-by-step verification (first image only)"),
                     ("save_s", "save reference bundle"),
                     ("total_s", "total per image (reference)")]:
        lines.append(f"| {label} | {tm(k)} |")
    lines.append("")
    lines.append("## Per-image captions and FP64 agreement\n")
    lines.append("| id | split | tag | HF generate caption | fixed-16 EOS step | FP64==HF | mean logits rel_l2 | worst enc block rel_l2 |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for e in summary["images"]:
        cap = e["caption_hf_generate"].replace("|", "\\|")
        eos = "-" if e["fixed16_eos_step"] is None else str(e["fixed16_eos_step"])
        eq = "yes" if e["tokens_fp64_vs_hf"]["equal"] else f"no@{e['tokens_fp64_vs_hf']['first_divergence']}"
        lines.append(f"| {e['id']} | {e['split']} | {e['content_tag']} | {cap} | {eos} | {eq} | "
                     f"{e['fp64_vs_hf']['logits']['mean_rel_l2']:.2e} | {max(e['fp64_vs_hf']['encoder_block_rel_l2']):.2e} |")
    lines.append("")
    lines.append("Per-image activation dumps (private, not committed): `$WORK/runs/ref/<image_id>/` — "
                 "`pixels.npz`, `encoder_hf.npz`, `encoder_fp64.npz`, `cross_kv_hf.npz`, `cross_kv_fp64.npz`, "
                 "`decoder_hf.npz`, `decoder_fp64.npz`, `meta.json`.  See `reference.py` for the tensor conventions.\n")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default=None, help="private image root (default $VITGPT2_DATA_ROOT / $WORK/datasets/vitgpt2)")
    ap.add_argument("--manifest", default=None, help="image manifest (default data.manifest_path())")
    ap.add_argument("--model-dir", default=None, help="official checkpoint dir (default $WORK/weights/hf_vit_gpt2_dc68f91)")
    ap.add_argument("--out-root", default=REF_ROOT_DEFAULT, help="private reference bundle root")
    ap.add_argument("--summary", default=str(SUMMARY_DEFAULT), help="sanitized summary JSON path")
    ap.add_argument("--markdown", default=str(MD_DEFAULT), help="sanitized markdown summary path ('' to skip)")
    ap.add_argument("--checkpoint-report", default=str(CHECKPOINT_REPORT_DEFAULT), help="sanitized checkpoint report path")
    ap.add_argument("--splits", default=DEFAULT_SPLITS, help=f"comma separated splits, in run order (default {DEFAULT_SPLITS})")
    ap.add_argument("--ids", default=None, help="comma separated frozen image ids (overrides --splits)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-new", type=int, default=W.MAX_NEW)
    ap.add_argument("--skip-existing", action="store_true", help="reuse runs/ref/<id>/meta.json when present")
    ap.add_argument("--no-warmup", action="store_true")
    ap.add_argument("--checkpoint-only", action="store_true")
    ap.add_argument("--no-full-compare", action="store_true", help="skip the full bin==safetensors tensor comparison")
    ap.add_argument("--verify-greedy-first", action="store_true", default=True,
                    help="run the slow step-by-step weights.greedy rule on the first image and assert the fast FP64 path equals it (default on)")
    ap.add_argument("--no-verify-greedy-first", dest="verify_greedy_first", action="store_false")
    ap.add_argument("--verify-greedy-all", action="store_true",
                    help="run the slow step-by-step weights.greedy rule on every image (~10 s/image)")
    args = ap.parse_args()

    model_dir = Path(args.model_dir) if args.model_dir else W.model_dir()
    out_root = Path(args.out_root)
    summary_path = Path(args.summary)
    ckpt_report_path = Path(args.checkpoint_report)
    out_root.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    started_at = _dt.datetime.now().astimezone().isoformat(timespec="seconds")

    # 1. checkpoint verification (+ safetensors hash, tied LM head)
    print("[checkpoint] verifying official checkpoint ...", flush=True)
    ckpt = R.verify_checkpoint(model_dir, full_compare=not args.no_full_compare)
    _atomic_json(out_root / "CHECKPOINT_REPORT_full.json", ckpt)
    _atomic_json(ckpt_report_path, _sanitize_checkpoint(ckpt))
    print(f"[checkpoint] bin sha256 ok={ckpt['pytorch_model_bin']['sha256_verified']} "
          f"safetensors sha256 ok={ckpt['model_safetensors']['sha256_verified']} "
          f"lm_head tied={ckpt['lm_head_tie']['bitwise_equal']} bin==safetensors={ckpt['bin_vs_safetensors']['bitwise_equal']} "
          f"tensors={ckpt['n_tensors']}", flush=True)
    if args.checkpoint_only:
        print("[checkpoint] done (--checkpoint-only)", flush=True)
        return

    if not ckpt["verified"]:
        raise RuntimeError("checkpoint verification failed; refusing to build references")

    # 2. image selection
    manifest = D.load_manifest(args.manifest if args.manifest else None)
    by_id = {r["id"]: r for r in manifest["images"]}
    if args.ids:
        ids = [i.strip() for i in args.ids.split(",") if i.strip()]
        missing = [i for i in ids if i not in by_id]
        if missing:
            raise SystemExit(f"unknown image ids: {missing}")
        recs = [by_id[i] for i in ids]
    else:
        splits = [s.strip() for s in args.splits.split(",") if s.strip()]
        for s in splits:
            if s not in D.SPLITS:
                raise SystemExit(f"unknown split {s!r}")
        recs = [r for s in splits for r in D.records(s, manifest)]
    if args.limit is not None:
        recs = recs[: args.limit]
    if not recs:
        raise SystemExit("no images selected")
    data_root = D.data_root(args.data_root)
    errs = D.verify(root=data_root, manifest=manifest)
    if errs:
        raise SystemExit("frozen image verification failed:\n  " + "\n  ".join(errs[:10]))

    # 3. load the native model
    print(f"[model] loading {model_dir} ...", flush=True)
    bundle = R.HFBundle(model_dir)
    print(f"[model] loaded in {bundle.load_model_s:.1f}s; versions={bundle.versions}", flush=True)

    run_info = {
        "model_id": W.MODEL_ID,
        "model_revision": W.MODEL_REV,
        "checkpoint": {
            "pytorch_model_bin_sha256": ckpt["pytorch_model_bin"]["sha256"],
            "pytorch_model_bin_bytes": ckpt["pytorch_model_bin"]["bytes"],
            "model_safetensors_sha256": ckpt["model_safetensors"]["sha256"],
            "model_safetensors_bytes": ckpt["model_safetensors"]["bytes"],
            "lm_head_tied": ckpt["lm_head_tie"]["bitwise_equal"],
            "n_tensors": ckpt["n_tensors"],
            "total_params": ckpt["total_params"],
        },
        "versions": bundle.versions,
        "max_new_tokens": args.max_new,
        "greedy": {"do_sample": False, "num_beams": 1, "decoder_start_token_id": W.BOS,
                   "eos_token_id": W.EOS, "pad_token_id": W.BOS, "vocab_size": W.VOCAB,
                   "suppression": "none"},
        "fp64_reference": "weights.py encoder_ref/cross_kv/decoder_ref/greedy (float64)",
        "manifest": {"schema": manifest.get("schema"), "frozen_at": manifest.get("frozen_at"),
                     "path": "experiments/perseus_vit_gpt2/data/manifest.json"},
    }

    # 4. warm-up (kernels, lazy imports) on the first image, discarded
    warm: dict = {}
    if not args.no_warmup:
        r0 = recs[0]
        p0 = data_root / r0["path"]
        t0 = time.perf_counter()
        hw = R.capture_hf(bundle, p0, max_new=2)
        fw = R.run_fp64(hw["pixels"]["patch_rows"], hw["fixed"]["ids"], max_new=2)
        _ = R.compare_references(hw, fw, max_new=2)
        warm = {"image_id": r0["id"], "seconds": round(time.perf_counter() - t0, 3),
                "note": "HF encoder + generate + fixed-2 and FP64 pipeline; discarded"}
        print(f"[warmup] {warm['seconds']:.2f}s on {r0['id']}", flush=True)

    # 5. per-image reference
    entries: list[dict] = []
    failures: list[dict] = []
    t_run = time.perf_counter()
    for i, rec in enumerate(recs, 1):
        img_id = rec["id"]
        img_path = data_root / rec["path"]
        img_dir = out_root / img_id
        try:
            if args.skip_existing and (img_dir / "meta.json").exists():
                meta = json.loads((img_dir / "meta.json").read_text(encoding="utf-8"))
                entry = R.sanitized_entry(rec, meta)
                print(f"[{i}/{len(recs)}] {img_id} (reused existing meta.json)", flush=True)
            else:
                reused = args.skip_existing and (img_dir / "meta.json").exists()
                verify_greedy = bool(args.verify_greedy_all or (args.verify_greedy_first and i == 1 and not reused))
                res = R.run_image(rec, img_path, bundle, max_new=args.max_new, out_dir=img_dir,
                                  verify_greedy=verify_greedy,
                                  run_info={"model_id": W.MODEL_ID, "model_revision": W.MODEL_REV,
                                            "checkpoint_sha256": ckpt["model_safetensors"]["sha256"],
                                            "torch": bundle.versions["torch"],
                                            "transformers": bundle.versions["transformers"]})
                meta = res["meta"]
                entry = meta["_entry"]
                lg = entry["fp64_vs_hf"]["logits"]
                print(f"[{i}/{len(recs)}] {img_id} [{rec['split']}/{rec['content_tag']}] "
                      f"cap={entry['caption_hf_generate']!r} fixed_eos={entry['fixed16_eos_step']} "
                      f"logits rel_l2 mean={lg['mean_rel_l2']:.2e} max={lg['max_rel_l2']:.2e} "
                      f"tokens_equal={entry['tokens_fp64_vs_hf']['equal']} "
                      f"t={entry['timings_s']['total_s']:.2f}s", flush=True)
            entries.append(entry)
        except Exception as e:  # keep going; report at the end
            failures.append({"id": img_id, "error": f"{type(e).__name__}: {e}"})
            print(f"[{i}/{len(recs)}] {img_id} FAILED: {type(e).__name__}: {e}", flush=True)
            import traceback
            traceback.print_exc()

        # incremental summary checkpoint after every image
        partial = {
            "schema": "medveil-vitgpt2-native-ref/v1",
            "run": {
                "started_at": started_at,
                "finished_at": None,
                "status": "in_progress" if i < len(recs) else ("completed" if not failures else "completed_with_failures"),
                "host": os.uname().nodename if hasattr(os, "uname") else "server",
                "warmup": warm,
                "checkpoint": run_info["checkpoint"],
                "versions": bundle.versions,
                "max_new_tokens": args.max_new,
                "greedy": run_info["greedy"],
                "fp64_reference": run_info["fp64_reference"],
                "manifest": run_info["manifest"],
            },
            "config": {"out_root_private": "$WORK/runs/ref", "images_total": len(recs)},
            "images": entries,
            "aggregates": _aggregate(entries),
            "failures": failures,
        }
        _atomic_json(summary_path, partial)

    run_seconds = time.perf_counter() - t_run
    finished_at = _dt.datetime.now().astimezone().isoformat(timespec="seconds")
    summary = {
        "schema": "medveil-vitgpt2-native-ref/v1",
        "run": {
            "started_at": started_at,
            "finished_at": finished_at,
            "status": "completed" if not failures else "completed_with_failures",
            "host": os.uname().nodename if hasattr(os, "uname") else "server",
            "warmup": warm,
            "model_load_seconds": round(bundle.load_model_s, 3),
            "run_seconds": round(run_seconds, 2),
            "mean_seconds_per_image": round(run_seconds / max(1, len(entries)), 3),
            "checkpoint": run_info["checkpoint"],
            "versions": bundle.versions,
            "max_new_tokens": args.max_new,
            "greedy": run_info["greedy"],
            "fp64_reference": run_info["fp64_reference"],
            "manifest": run_info["manifest"],
            "tensor_conventions": {
                "encoder": "patch_embed (196,768) before CLS/pos; embeddings (197,768); block_00..11 post-residual (197,768); ln final encoder LN (197,768)",
                "cross_kv": "per decoder layer K,V before head split (197,768) in official HF head order; HF from crossattention.c_attn split",
                "decoder": "per step: input_embeds (768); per layer self_attn/cross_attn/mlp module outputs (pre-residual) and block_out (post-residual); ln_f final LN; logits (50257)",
                "prefix_rule": "step s is fed BOS at s=0 then the previous generated token; fixed16 ignores EOS; hf_generate stops at EOS; client truncates at first EOS",
            },
        },
        "config": {
            "out_root_private": "$WORK/runs/ref",
            "summary_path": "experiments/perseus_vit_gpt2/results/native_ref_summary.json",
            "images_total": len(recs),
            "image_selection": "ids" if args.ids else f"splits={args.splits}",
        },
        "images": entries,
        "aggregates": _aggregate(entries),
        "failures": failures,
    }
    _atomic_json(summary_path, summary)
    _atomic_json(out_root / "RUN_META.json", {
        "schema": "medveil-vitgpt2-reference-run/v1",
        "run": summary["run"],
        "config": summary["config"],
        "full_checkpoint_report": "CHECKPOINT_REPORT_full.json",
        "image_dirs": sum(1 for r in recs if (out_root / r["id"] / "meta.json").exists()),
    })
    if args.markdown:
        _write_markdown(summary, Path(args.markdown))
    print(f"[done] {len(entries)}/{len(recs)} images in {run_seconds:.1f}s "
          f"({run_seconds / max(1, len(entries)):.2f}s/image); summary -> {summary_path}", flush=True)
    if failures:
        print(f"[warn] {len(failures)} failures: {[f['id'] for f in failures]}", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
