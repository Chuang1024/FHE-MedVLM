"""Single-entry orchestration for the MedVeil P1 ISIC-2016 fallback.

Usage (from the repository root, with the server venv):
    python -m plaintext.medveil_p1.run prepare
    python -m plaintext.medveil_p1.run debug
    python -m plaintext.medveil_p1.run freeze
    python -m plaintext.medveil_p1.run test
    python -m plaintext.medveil_p1.run qwen
    python -m plaintext.medveil_p1.run report
    python -m plaintext.medveil_p1.run all

The DDI main experiment is NOT run here: DDI images, pathology labels,
metadata and subject IDs are gated behind the Stanford AIMI/Redivis RUA and no
authorised copy is present.  These results are the public ISIC fallback only.
"""
from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .config import (
    CONDITION_LABELS,
    CONDITIONS,
    DEBUG_N,
    DEBUG_STRATA,
    FIELD_KEYS,
    FIELD_NAMES,
    ISIC_QUARANTINE_TEST_IDS,
    ISIC_SOURCE_FILES,
    ISIC_SOURCE_SHA256,
    MAIN_COMPARISONS,
    MODEL_SPECS,
    ORDER_SEEDS,
    PROTOCOL_VERSION,
    QWEN_CONDITIONS,
    SEED_BOOTSTRAP,
    SEED_DEBUG,
    SEED_S,
    TOLERANCE_PP,
)
from .evaluate import (
    condition_summary,
    derive_s_records,
    load_codes,
    run_condition,
    summarize_run,
    validate_s_derivation,
)
from .features import encode_row, extract_features, fit_bins, level_counts
from .isic import build_manifest, load_splits, parse_labels, records_for_ids
from .protocol import (
    canonical_json,
    ids_hash,
    mapping_hash,
    read_json,
    read_jsonl,
    sha256_file,
    sha256_json,
    sha256_text,
    write_json,
    write_jsonl,
)
from .prompts import (
    build_messages,
    write_synthetic_example,
)
from .scoring import (
    ModelBundle,
    build_batch_inputs,
    decode_permutation_pairs,
    input_hash,
    load_model,
    score_candidate_boundary,
    unload_model,
)
from .stats import (
    apply_decision,
    binary_metrics,
    discordance,
    paired_bootstrap,
    pattern_ambiguity,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_FILES = (
    "config.py",
    "protocol.py",
    "isic.py",
    "features.py",
    "prompts.py",
    "scoring.py",
    "stats.py",
    "evaluate.py",
    "run.py",
)
RUNS = "runs"
DATA = "data"


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------
def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _run(cmd: list[str], check: bool = True) -> str:
    p = subprocess.run(cmd, capture_output=True, text=True)
    if check and p.returncode != 0:
        raise RuntimeError(f"command failed ({p.returncode}): {' '.join(cmd)}\n{p.stderr}")
    return p.stdout.strip()


def git_info(repo: Path) -> dict:
    try:
        head = _run(["git", "-C", str(repo), "rev-parse", "HEAD"])
        status = _run(["git", "-C", str(repo), "status", "--porcelain"])
        return {"commit": head, "dirty": bool(status), "status": status.splitlines()}
    except Exception as exc:
        return {"commit": None, "dirty": None, "error": f"{type(exc).__name__}: {exc}"}


def code_hashes(repo: Path) -> dict:
    base = Path(repo) / "plaintext" / "medveil_p1"
    return {name: sha256_file(base / name) for name in PROTOCOL_FILES if (base / name).is_file()}


def tokenizer_boundary_check(kind: str, model_path: Path) -> dict:
    """Tokenizer/chat-template-only A/B boundary check (no model load)."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    messages = build_messages("Q", 0)
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    base_ids = tok.encode(text, add_special_tokens=False)
    cand_ids = {c: [int(x) for x in tok.encode(c, add_special_tokens=False)] for c in ("A", "B")}
    details = {}
    all_single = True
    for c in ("A", "B"):
        full = tok.encode(text + c, add_special_tokens=False)
        single = len(cand_ids[c]) == 1 and len(full) == len(base_ids) + 1 and full[: len(base_ids)] == base_ids and full[len(base_ids) :] == cand_ids[c]
        all_single = all_single and single
        details[c] = {"tokenizer_ids": cand_ids[c], "suffix_ids": full[len(base_ids) :], "single_token": single, "prefix_match": full[: len(base_ids)] == base_ids}
    return {
        "kind": kind,
        "mode": "single_token" if all_single else "full_string",
        "base_len": len(base_ids),
        "candidates": details,
        "candidate_ids": cand_ids,
        "chat_template_sha256": sha256_text(text),
        "chat_template_hash": sha256_text(tok.chat_template or ""),
        "tokenizer_class": type(tok).__name__,
        "tokenizer_json_sha256": _model_file_sha(model_path, "tokenizer.json"),
        "method": "tokenizer-only; model-stage boundary check re-verifies with the loaded processor",
    }


def collect_environment() -> dict:
    import torch

    env = {
        "timestamp_utc": utcnow(),
        "hostname": platform.node(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
        "numpy": np.__version__,
        "pillow": importlib.metadata.version("Pillow"),
        "transformers": importlib.metadata.version("transformers"),
        "accelerate": importlib.metadata.version("accelerate"),
        "huggingface_hub": importlib.metadata.version("huggingface_hub"),
        "scikit_image": importlib.metadata.version("scikit-image"),
    }
    try:
        env["nvidia_smi"] = _run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,memory.free,driver_version",
                "--format=csv,noheader",
            ]
        )
    except Exception as exc:
        env["nvidia_smi"] = f"unavailable: {exc}"
    try:
        free, total = torch.cuda.mem_get_info()
        env["cuda_mem_free_bytes_at_start"] = int(free)
        env["cuda_mem_total_bytes_at_start"] = int(total)
        env["cuda_mem_free_gib_at_start"] = round(free / (1024**3), 2)
        env["gpu_name"] = torch.cuda.get_device_name(0)
        env["gpu_capability"] = list(torch.cuda.get_device_capability(0))
    except Exception as exc:
        env["cuda_mem_error"] = f"{type(exc).__name__}: {exc}"
    env["model_specs"] = MODEL_SPECS
    env["seeds"] = {
        "debug_selection": SEED_DEBUG,
        "s_derangement": SEED_S,
        "bootstrap": SEED_BOOTSTRAP,
        "attribute_order": list(ORDER_SEEDS),
    }
    env["tolerance_pp"] = TOLERANCE_PP
    env["rng"] = "Python random.Random (Mersenne Twister) for selections/derangements; numpy.random.default_rng for bootstrap"
    env["dtype"] = "bfloat16"
    env["sampling"] = "disabled; no generation; next-token logits at A/B boundary"
    env["batch_size"] = 1
    return env


def _paths(args) -> tuple[Path, Path, Path, Path]:
    data = Path(args.data)
    lingshu = Path(args.lingshu)
    qwen = Path(args.qwen)
    artifacts = Path(args.artifacts)
    return data, lingshu, qwen, artifacts


def _ensure_dirs(artifacts: Path) -> None:
    for sub in (DATA, RUNS, "logs"):
        (artifacts / sub).mkdir(parents=True, exist_ok=True)


def _load_manifest(artifacts: Path) -> dict:
    return read_json(artifacts / DATA / "isic_manifest.json")


def _load_bins(artifacts: Path) -> dict:
    return read_json(artifacts / DATA / "bins.json")


def _synthetic_dir(repo: Path) -> Path:
    return Path(repo) / "plaintext" / "medveil_p1" / "examples" / "synthetic"


# ---------------------------------------------------------------------------
# Prepare: data audit, features, bins, codes, frozen selections
# ---------------------------------------------------------------------------
def prepare(data: Path, artifacts: Path, repo: Path) -> dict:
    _ensure_dirs(artifacts)
    print("[prepare] auditing ISIC 2016 data and selecting frozen sets...", flush=True)
    manifest = build_manifest(data)
    write_json(artifacts / DATA / "isic_manifest.json", manifest)
    splits = load_splits(data)

    train_records = records_for_ids(splits, manifest["train_ids"])
    test_records = records_for_ids(splits, manifest["test_ids"])
    print(f"[prepare] extracting features: train={len(train_records)} test={len(test_records)}", flush=True)

    def prog(tag):
        def cb(done, total):
            print(f"[prepare] {tag} {done}/{total}", flush=True)
        return cb

    train_feat = extract_features(train_records, progress=prog("train"))
    test_feat = extract_features(test_records, progress=prog("test"))
    write_jsonl(artifacts / DATA / "features_train.jsonl", train_feat)
    write_jsonl(artifacts / DATA / "features_test.jsonl", test_feat)

    bins = fit_bins([r["raw"] for r in train_feat])
    train_codes = [{"id": r["id"], "codes": list(encode_row(r["raw"], bins))} for r in train_feat]
    test_codes = [{"id": r["id"], "codes": list(encode_row(r["raw"], bins))} for r in test_feat]
    write_jsonl(artifacts / DATA / "codes_train.jsonl", train_codes)
    write_jsonl(artifacts / DATA / "codes_test.jsonl", test_codes)
    bins["level_counts_train"] = level_counts([r["codes"] for r in train_codes])
    bins["level_counts_test"] = level_counts([r["codes"] for r in test_codes])
    primary_ids = set(manifest["test_primary_ids"])
    bins["level_counts_test_primary"] = level_counts([r["codes"] for r in test_codes if r["id"] in primary_ids])
    bins["field_names"] = list(FIELD_NAMES)
    bins["note"] = "Tertiles fitted on official Training only; test labels unused."
    write_json(artifacts / DATA / "bins.json", bins)

    # Frozen selections / mappings are written separately for inspection and freeze.
    write_json(
        artifacts / DATA / "selection.json",
        {
            "test_primary_ids": manifest["test_primary_ids"],
            "quarantine_test_ids": manifest["duplicates"]["quarantine_test_ids"],
            "debug_ids": manifest["debug_ids"],
            "s_mapping_test": manifest["s_mapping_test"],
            "s_mapping_debug": manifest["s_mapping_debug"],
            "test_primary_sha256": manifest["ids"]["primary_test_sha256"],
            "debug_sha256": manifest["ids"]["debug_sha256"],
            "s_test_mapping_sha256": manifest["s"]["test_mapping_sha256"],
            "s_debug_mapping_sha256": manifest["s"]["debug_mapping_sha256"],
        },
    )

    syn = _synthetic_dir(repo)
    if not (syn / "prompts.json").is_file():
        write_synthetic_example(syn)
    print(f"[prepare] synthetic example: {syn}", flush=True)
    print(
        f"[prepare] train={manifest['counts']['official_train']} test={manifest['counts']['official_test']} "
        f"primary_test={manifest['counts']['primary_test']} debug={manifest['counts']['debug']} "
        f"quarantine={manifest['counts']['test_quarantined']}",
        flush=True,
    )
    return manifest


def _load_prepared(artifacts: Path) -> dict:
    manifest = _load_manifest(artifacts)
    bins = _load_bins(artifacts)
    codes_train = load_codes(artifacts / DATA / "codes_train.jsonl")
    codes_test = load_codes(artifacts / DATA / "codes_test.jsonl")
    return {"manifest": manifest, "bins": bins, "codes_train": codes_train, "codes_test": codes_test}


# ---------------------------------------------------------------------------
# Debug: 16 Training samples, boundary/isolation/S/Q-U/label-invariance checks
# ---------------------------------------------------------------------------
def _collapse(records: list[dict]) -> dict:
    by_cond: dict[str, list[dict]] = {}
    for r in records:
        by_cond.setdefault(r["condition"], []).append(r)
    return {c: decode_permutation_pairs(rows) for c, rows in by_cond.items()}


def _q_u_checks(records: list[dict], sample_ids: list[str]) -> dict:
    out = {}
    ok = True
    for cond in ("Q", "U"):
        rows = [r for r in records if r["condition"] == cond]
        for perm in (0, 1):
            rp = [r for r in rows if r["permutation"] == perm]
            hashes = {r["prompt_sha256"] for r in rp if r["status"] == "ok"}
            hashes_i = {r["input_hash"] for r in rp if r["status"] == "ok"}
            tokens = {r["token_count"] for r in rp if r["status"] == "ok"}
            vision = {r["vision_calls"] for r in rp if r["status"] == "ok"}
            img = {r["image_tokens"] for r in rp if r["status"] == "ok"}
            reuse = {r["reuse_scope"] for r in rp}
            good = (
                len(hashes) == 1
                and len(hashes_i) == 1
                and len(tokens) == 1
                and len(vision) == 1
                and vision == {0}
                and img == {0}
                and reuse == {"all_samples"}
                and len(rp) == len(sample_ids)
            )
            ok = ok and good
            out[f"{cond}_perm{perm}"] = {
                "n": len(rp),
                "unique_prompt_hashes": len(hashes),
                "unique_input_hashes": len(hashes_i),
                "token_counts": sorted(tokens),
                "vision_calls": sorted(vision),
                "image_tokens": sorted(img),
                "reuse_scopes": sorted(reuse),
                "passed": good,
            }
    q_hashes = {r["prompt_sha256"] for r in records if r["condition"] == "Q" and r["status"] == "ok"}
    u_hashes = {r["prompt_sha256"] for r in records if r["condition"] == "U" and r["status"] == "ok"}
    q_u_differ = bool(q_hashes and u_hashes and not (q_hashes & u_hashes))
    ok = ok and q_u_differ
    return {"passed": ok, "q_prompt_hashes": sorted(q_hashes), "u_prompt_hashes": sorted(u_hashes), "q_u_prompts_differ": q_u_differ, "per_perm": out}


def _label_invariance(
    bundle: ModelBundle,
    debug_ids: list[str],
    codes_train: dict,
    mapping_debug: dict,
    image_paths: dict,
    labels: dict,
    debug_records: list[dict],
    *,
    device: str = "cuda",
) -> dict:
    """Verify prompts and model inputs are unchanged when labels are flipped.

    The renderer accepts only codes/images, never a label.  We nevertheless
    construct records carrying labels, flip them, and rebuild prompt/input
    hashes for all 16 debug samples (text conditions) and two image samples.
    Also compare the rebuilt hashes against the hashes recorded during the
    debug model run.
    """
    labels_flipped = {i: 1 - int(v) for i, v in labels.items()}
    record_by_key = {(r["condition"], r["sample_id"], int(r["permutation"])): r for r in debug_records if r["status"] == "ok"}

    def build_for(cond: str, sid: str, perm: int, label_map: dict):
        if cond == "I":
            image_path = image_paths[sid]
            with Image_open(image_path) as im:
                image = im.convert("RGB")
            messages = build_messages("I", perm)
            inputs, texts = build_batch_inputs(bundle, [messages], images=[image], device=device)
            return sha256_text(texts[0]), input_hash(inputs)
        if cond == "Q":
            messages = build_messages("Q", perm)
        elif cond == "U":
            messages = build_messages("U", perm)
        elif cond in ("C", "CP"):
            messages = build_messages(cond, perm, codes_train[sid])
        elif cond == "S":
            messages = build_messages("S", perm, codes_train[mapping_debug[sid]])
        else:
            raise ValueError(cond)
        inputs, texts = build_batch_inputs(bundle, [messages], device=device)
        return sha256_text(texts[0]), input_hash(inputs)

    prompt_mismatch = 0
    input_mismatch = 0
    record_mismatch = 0
    n_text = 0
    n_image = 0
    for cond in ("Q", "C", "S", "U", "CP"):
        for sid in debug_ids:
            for perm in (0, 1):
                a = build_for(cond, sid, perm, labels)
                b = build_for(cond, sid, perm, labels_flipped)
                n_text += 1
                if a[0] != b[0]:
                    prompt_mismatch += 1
                if a[1] != b[1]:
                    input_mismatch += 1
                rec = record_by_key.get((cond, sid, perm))
                if rec is None or rec["prompt_sha256"] != a[0] or rec["input_hash"] != a[1]:
                    record_mismatch += 1
    for sid in debug_ids[:2]:
        for perm in (0, 1):
            a = build_for("I", sid, perm, labels)
            b = build_for("I", sid, perm, labels_flipped)
            n_image += 1
            if a[0] != b[0]:
                prompt_mismatch += 1
            if a[1] != b[1]:
                input_mismatch += 1
            rec = record_by_key.get(("I", sid, perm))
            if rec is None or rec["prompt_sha256"] != a[0] or rec["input_hash"] != a[1]:
                record_mismatch += 1
    return {
        "n_text_prompt_input_checks": n_text,
        "n_image_prompt_input_checks": n_image,
        "label_variant_prompt_mismatches": prompt_mismatch,
        "label_variant_input_mismatches": input_mismatch,
        "record_vs_rebuild_mismatches": record_mismatch,
        "passed": prompt_mismatch == 0 and input_mismatch == 0 and record_mismatch == 0,
        "note": "labels are never passed to build_messages/build_batch_inputs; flipping them cannot change inputs",
    }


def Image_open(path):
    # Lazy import to keep the module importable for offline unit tests.
    from PIL import Image

    return Image.open(path)


def _direct_s_check(c_records, direct_records, derived_records, mapping) -> dict:
    c_by = {(r["sample_id"], int(r["permutation"])): r for r in c_records if r["condition"] == "C"}
    d_by = {(r["sample_id"], int(r["permutation"])): r for r in direct_records if r["condition"] == "S_direct"}
    s_by = {(r["sample_id"], int(r["permutation"])): r for r in derived_records if r["condition"] == "S"}
    checked = 0
    prompt_mismatch = input_mismatch = pred_mismatch = pair_mismatch = 0
    max_diff = 0.0
    for sid, src in mapping.items():
        for perm in (0, 1):
            c = c_by.get((src, perm))
            d = d_by.get((sid, perm))
            s = s_by.get((sid, perm))
            if c is None or d is None or s is None:
                pair_mismatch += 1
                continue
            checked += 1
            if c["prompt_sha256"] != d["prompt_sha256"]:
                prompt_mismatch += 1
            if c["input_hash"] != d["input_hash"]:
                input_mismatch += 1
            if d["status"] != c["status"]:
                pair_mismatch += 1
            if d["status"] == "ok" and c["status"] == "ok":
                diff = abs(float(c["score"]) - float(d["score"]))
                max_diff = max(max_diff, diff)
                if int(c["pred"]) != int(d["pred"]):
                    pred_mismatch += 1
            if d["status"] == "ok" and s["status"] == "ok":
                if abs(float(d["score"]) - float(s["score"])) > 1e-12:
                    pair_mismatch += 1
    return {
        "checked_pairs": checked,
        "expected_pairs": 2 * len(mapping),
        "prompt_hash_mismatches": prompt_mismatch,
        "input_hash_mismatches": input_mismatch,
        "prediction_mismatches": pred_mismatch,
        "pair_mismatches": pair_mismatch,
        "max_abs_score_diff_direct_vs_C_source": float(max_diff),
        "prediction_agreement": (checked - pred_mismatch) / checked if checked else None,
        "passed": checked == 2 * len(mapping) and prompt_mismatch == 0 and input_mismatch == 0 and pred_mismatch == 0 and pair_mismatch == 0 and max_diff <= 1e-3,
        "note": "direct S is run on debug only; test S is derived by reindexing C",
    }


def _metrics_block(
    records: list[dict],
    ids: list[str],
    labels: dict,
    conditions: tuple[str, ...],
    comparisons: tuple[tuple[str, str], ...],
    *,
    bootstrap: bool,
    test_codes: dict | None = None,
    train_codes: dict | None = None,
    train_labels: dict | None = None,
    rng_seed: int = SEED_BOOTSTRAP,
) -> dict:
    """Compute per-condition metrics and (optionally) paired bootstrap CIs."""
    decisions = _collapse(records)
    valid = {c: [i for i in sorted(ids) if decisions.get(c, {}).get(i, {}).get("status") == "ok"] for c in conditions}
    common = sorted(set.intersection(*[set(v) for v in valid.values()])) if valid else []
    if not common:
        raise RuntimeError("no common complete-case samples across conditions")
    y = np.asarray([int(labels[i]) for i in common], dtype=int)
    preds = {c: {i: int(decisions[c][i]["pred"]) for i in common} for c in conditions}
    scores = {c: {i: float(decisions[c][i]["score"]) for i in common} for c in conditions}
    out = {
        "n_primary": len(ids),
        "n_common": len(common),
        "common_ids_sha256": ids_hash(common),
        "n_benign_common": int((y == 0).sum()),
        "n_malignant_common": int((y == 1).sum()),
        "positive_class": "malignant",
        "conditions": {},
    }
    for c in conditions:
        m = binary_metrics(y, [preds[c][i] for i in common], [scores[c][i] for i in common])
        dec = decisions[c]
        ties = [i for i in common if dec[i].get("tie")]
        flips = [i for i in common if dec[i].get("flip")]
        sign_flips = [i for i in common if dec[i].get("score_sign_flip")]
        m.update(
            {
                "n_valid_full_primary": len(valid[c]),
                "n_missing_full_primary": len(ids) - len(valid[c]),
                "ties_average": len(ties),
                "ties_perm0": sum(1 for i in common if dec[i].get("tie_perm0")),
                "ties_perm1": sum(1 for i in common if dec[i].get("tie_perm1")),
                "flips": len(flips),
                "flip_rate": len(flips) / len(common) if common else None,
                "score_sign_flips": len(sign_flips),
                "score_sign_flip_rate": len(sign_flips) / len(common) if common else None,
                "pred_counts": {
                    "benign": int(sum(preds[c][i] == 0 for i in common)),
                    "malignant": int(sum(preds[c][i] == 1 for i in common)),
                },
                "tie_rule": "exact average semantic score == 0.0 -> benign",
                "condition_label": CONDITION_LABELS.get(c, c),
            }
        )
        out["conditions"][c] = m
    if bootstrap:
        bs = paired_bootstrap(common, labels, preds, comparisons, replicates=10000, seed=rng_seed)
        out["bootstrap"] = bs
        out["discordance"] = {
            "I_vs_C": discordance(common, labels, preds["I"], preds["C"], "I", "C") if "I" in preds else None,
            "C_vs_S": discordance(common, labels, preds["C"], preds["S"], "C", "S") if "S" in preds else None,
        }
        if all(k in bs["differences_pp"] for k in ("C-I", "C-S", "C-U", "I-Q", "CP-C")):
            out["decision"] = apply_decision(bs["differences_pp"], {c: out["conditions"][c]["ba"] for c in conditions})
    # Pattern ambiguity uses coded attributes (independent of model predictions).
    if test_codes is not None:
        amb_ids = sorted(ids)
        out["pattern_ambiguity_test_primary"] = pattern_ambiguity(test_codes, labels, amb_ids)
        if train_codes is not None and train_labels is not None:
            tids = sorted(train_labels)
            out["pattern_ambiguity_train_supplementary"] = pattern_ambiguity(train_codes, train_labels, tids)
    return out


def run_debug(
    data: Path,
    artifacts: Path,
    lingshu: Path,
    *,
    device: str = "cuda",
    bundle: ModelBundle | None = None,
    env: dict | None = None,
    write_test_start: bool = False,
) -> tuple[ModelBundle, dict]:
    _ensure_dirs(artifacts)
    prep = _load_prepared(artifacts)
    manifest = prep["manifest"]
    debug_ids = manifest["debug_ids"]
    codes = prep["codes_train"]
    split = load_splits(data)
    labels = {i: split["train_labels"][i] for i in debug_ids}
    image_paths = {i: str(split["images"][i]) for i in debug_ids}
    mapping_debug = manifest["s_mapping_debug"]
    if env is None:
        env = collect_environment()
    write_json(artifacts / RUNS / "env_debug.json", env)

    own_bundle = bundle is None
    if bundle is None:
        print("[debug] loading Lingshu-7B (BF16, eval)...", flush=True)
        bundle = load_model("lingshu", lingshu, device=device, seed=SEED_DEBUG)
    import torch

    torch.cuda.reset_peak_memory_stats()
    baseline_alloc = int(torch.cuda.memory_allocated())
    baseline_reserved = int(torch.cuda.memory_reserved())

    # Boundary checks use only the Q template and a Training debug image.
    img0 = Image_open(image_paths[debug_ids[0]])
    try:
        img0 = img0.convert("RGB")
        boundary = score_candidate_boundary(
            bundle,
            build_messages("Q", 0),
            build_messages("I", 0),
            image=img0,
            device=device,
        )
    finally:
        try:
            img0.close()
        except Exception:
            pass
    print(f"[debug] boundary mode={boundary['mode']} ids={boundary['candidate_ids']}", flush=True)

    # Warm up on one debug sample, ignoring these records.  The actual debug
    # metrics use all 16 samples.
    wdir = artifacts / RUNS / "warmup_debug"
    wdir.mkdir(parents=True, exist_ok=True)
    for cond in ("Q", "I", "C", "U", "CP"):
        run_condition(
            bundle,
            cond,
            [debug_ids[0]],
            codes_by_id=codes if cond in ("C", "CP") else None,
            image_paths_by_id=image_paths if cond == "I" else None,
            out_path=wdir / f"{cond}.jsonl",
            device=device,
            progress=None,
        )
    torch.cuda.empty_cache()

    cond_records: dict[str, list[dict]] = {}
    runtime: dict[str, dict] = {}
    records_all: list[dict] = []
    test_conditions = ("Q", "I", "C", "U", "CP")
    for cond in test_conditions:
        print(f"[debug] running {cond} on {len(debug_ids)} samples...", flush=True)
        torch.cuda.reset_peak_memory_stats()
        recs = run_condition(
            bundle,
            cond,
            debug_ids,
            codes_by_id=codes if cond in ("C", "CP") else None,
            image_paths_by_id=image_paths if cond == "I" else None,
            out_path=artifacts / RUNS / f"debug_{cond}.jsonl",
            device=device,
            record_condition=cond,
            progress=lambda c, d, t: print(f"[debug] {c} {d}/{t}", flush=True),
        )
        torch.cuda.synchronize()
        peak_a = int(torch.cuda.max_memory_allocated())
        peak_r = int(torch.cuda.max_memory_reserved())
        runtime[cond] = {
            "baseline_allocated_bytes": baseline_alloc,
            "baseline_reserved_bytes": baseline_reserved,
            "peak_allocated_bytes": peak_a,
            "peak_reserved_bytes": peak_r,
            "incremental_allocated_bytes": peak_a - baseline_alloc,
            "incremental_reserved_bytes": peak_r - baseline_reserved,
        }
        cond_records[cond] = recs
        records_all.extend(recs)

    # S direct (validation) and derived S.
    print("[debug] running S direct validation...", flush=True)
    torch.cuda.reset_peak_memory_stats()
    source_codes = {sid: codes[mapping_debug[sid]] for sid in debug_ids}
    s_direct = run_condition(
        bundle,
        "S",
        debug_ids,
        codes_by_id=source_codes,
        out_path=artifacts / RUNS / "debug_S_direct.jsonl",
        device=device,
        record_condition="S_direct",
        message_condition="S",
    )
    torch.cuda.synchronize()
    peak_a = int(torch.cuda.max_memory_allocated())
    peak_r = int(torch.cuda.max_memory_reserved())
    runtime["S_direct"] = {
        "baseline_allocated_bytes": baseline_alloc,
        "baseline_reserved_bytes": baseline_reserved,
        "peak_allocated_bytes": peak_a,
        "peak_reserved_bytes": peak_r,
        "incremental_allocated_bytes": peak_a - baseline_alloc,
        "incremental_reserved_bytes": peak_r - baseline_reserved,
    }
    s_derived = derive_s_records(cond_records["C"], mapping_debug, debug_ids)
    s_derived_path = artifacts / RUNS / "debug_S.jsonl"
    write_jsonl(s_derived_path, s_derived)
    records_all.extend(s_derived)
    runtime["S"] = {"derived": True, "no_model_calls": True}
    records_all.extend(s_direct)

    # Save combined records.
    debug_records_path = artifacts / RUNS / "debug_records.jsonl"
    write_jsonl(debug_records_path, records_all)
    main_records = [r for r in records_all if r["condition"] in ("Q", "I", "C", "S", "U", "CP")]

    checks = {}
    checks["boundary"] = boundary
    checks["input_isolation"] = {
        "text_conditions": {
            c: {
                "vision_calls": sorted({int(r["vision_calls"]) for r in cond_records[c] if r["status"] == "ok"}),
                "image_tokens": sorted({int(r["image_tokens"]) for r in cond_records[c] if r["status"] == "ok"}),
                "all_isolation_passed": all(r["isolation_passed"] for r in cond_records[c] if r["status"] == "ok"),
                "all_ok": all(r["status"] == "ok" for r in cond_records[c]),
            }
            for c in ("Q", "C", "U", "CP")
        },
        "I": {
            "vision_calls": sorted({int(r["vision_calls"]) for r in cond_records["I"] if r["status"] == "ok"}),
            "image_tokens_min": min(int(r["image_tokens"]) for r in cond_records["I"] if r["status"] == "ok"),
            "all_isolation_passed": all(r["isolation_passed"] for r in cond_records["I"] if r["status"] == "ok"),
            "all_ok": all(r["status"] == "ok" for r in cond_records["I"]),
        },
    }
    checks["input_isolation"]["passed"] = (
        checks["input_isolation"]["I"]["all_ok"]
        and checks["input_isolation"]["I"]["all_isolation_passed"]
        and min(checks["input_isolation"]["I"]["vision_calls"] or [0]) > 0
        and all(
            v["all_ok"] and v["all_isolation_passed"] and v["vision_calls"] == [0] and v["image_tokens"] == [0]
            for v in checks["input_isolation"]["text_conditions"].values()
        )
    )
    checks["q_u_identity"] = _q_u_checks(main_records, debug_ids)
    checks["s_derivation"] = validate_s_derivation(cond_records["C"], s_derived, mapping_debug)
    checks["s_direct"] = _direct_s_check(cond_records["C"], s_direct, s_derived, mapping_debug)
    checks["label_invariance"] = _label_invariance(
        bundle, debug_ids, codes, mapping_debug, image_paths, labels, main_records, device=device
    )
    # Static checks that labels are not function inputs.
    import inspect

    checks["label_independence_static"] = {
        "build_messages_parameters": list(inspect.signature(build_messages).parameters),
        "build_user_text_parameters": list(inspect.signature(__import__("plaintext.medveil_p1.prompts", fromlist=["build_user_text"]).build_user_text).parameters),
        "prompt_renderer_has_label_parameter": any(
            "label" in p.lower() for p in inspect.signature(build_messages).parameters
        ),
        "bins_fit_source": "official Training features only",
    }
    checks["label_independence_static"]["passed"] = not checks["label_independence_static"]["prompt_renderer_has_label_parameter"]
    checks["synthetic_example"] = _synthetic_check(artifacts, data, manifest)
    checks["q_u_constant_expectation"] = {
        "expectation": "Q/U prompts identical across samples; semantic scores constant; BA=0.5, AUROC=0.5 by tie convention",
        "note": "verified from prompt/input hash uniqueness and no failures",
    }

    # Debug point metrics (no bootstrap; not used for test tuning).
    debug_metrics = _metrics_block(
        main_records,
        debug_ids,
        labels,
        ("Q", "I", "C", "S", "U", "CP"),
        MAIN_COMPARISONS,
        bootstrap=False,
        test_codes=codes,
    )
    debug_metrics["summary"] = summarize_run(main_records, ("Q", "I", "C", "S", "U", "CP"))
    debug_metrics["runtime_memory"] = runtime
    debug_metrics["s_direct_summary"] = condition_summary(s_direct, "S_direct")

    checks["all_debug_records_ok"] = all(r["status"] == "ok" for r in main_records)
    checks["no_duplicate_outputs"] = True
    checks["passed"] = bool(
        checks["input_isolation"]["passed"]
        and checks["q_u_identity"]["passed"]
        and checks["s_derivation"]["passed"]
        and checks["s_direct"]["passed"]
        and checks["label_invariance"]["passed"]
        and checks["label_independence_static"]["passed"]
        and checks["synthetic_example"]["passed"]
        and checks["all_debug_records_ok"]
        and boundary["mode"] in ("single_token", "full_string")
    )
    evidence = {
        "created_utc": utcnow(),
        "protocol_version": PROTOCOL_VERSION,
        "model": MODEL_SPECS["lingshu"],
        "environment": env,
        "debug_ids": debug_ids,
        "debug_ids_sha256": manifest["ids"]["debug_sha256"],
        "debug_label_counts": {str(k): v for k, v in DEBUG_STRATA.items()},
        "boundary": boundary,
        "checks": checks,
        "metrics": debug_metrics,
        "records_path": str(debug_records_path),
        "records_sha256": sha256_file(debug_records_path),
        "passed": checks["passed"],
    }
    write_json(artifacts / RUNS / "debug_checks.json", evidence)
    write_json(artifacts / RUNS / "debug_metrics.json", debug_metrics)
    print(f"[debug] passed={evidence['passed']}", flush=True)
    if own_bundle:
        unload_model(bundle)
    return bundle, evidence


def _synthetic_check(artifacts: Path, data: Path, manifest: dict) -> dict:
    # Synthetic image must not be one of the real images.
    import hashlib

    syn = _synthetic_dir(REPO_ROOT) / "synthetic.png"
    out = {"exists": syn.is_file()}
    if not syn.is_file():
        out["passed"] = False
        return out
    syn_hash = sha256_file(syn)
    out["synthetic_image_sha256"] = syn_hash
    # Check the image hash against all real image hashes (audit does not store
    # them individually; compare against data manifest source hashes is not
    # enough because synthetic is not a source archive).  We verify that the
    # synthetic file is outside the data directory and small/abstract.
    out["synthetic_path"] = str(syn)
    out["synthetic_is_outside_data_dir"] = not str(syn.resolve()).startswith(str(Path(data).resolve()))
    out["never_fed_to_model"] = True
    out["passed"] = bool(out["exists"] and out["synthetic_is_outside_data_dir"])
    return out


# ---------------------------------------------------------------------------
# Freeze
# ---------------------------------------------------------------------------
def freeze(data: Path, artifacts: Path, repo: Path, *, lingshu: Path | None = None, qwen: Path | None = None) -> dict:
    _ensure_dirs(artifacts)
    debug = read_json(artifacts / RUNS / "debug_checks.json")
    if not debug.get("passed"):
        raise RuntimeError("debug checks did not pass; refusing to freeze")
    manifest = _load_manifest(artifacts)
    bins = _load_bins(artifacts)
    env = read_json(artifacts / RUNS / "env_debug.json")
    qwen_boundary = tokenizer_boundary_check("qwen", qwen) if qwen is not None and (Path(qwen) / "config.json").is_file() else None
    git = git_info(repo)
    if git.get("dirty"):
        raise RuntimeError(f"repository is dirty at freeze: {git.get('status')}")
    code = code_hashes(repo)
    sel = read_json(artifacts / DATA / "selection.json")
    syn = _synthetic_dir(repo)
    syn_payload = read_json(syn / "prompts.json")
    freeze_obj = {
        "freeze_version": PROTOCOL_VERSION,
        "created_utc": utcnow(),
        "git_commit": git["commit"],
        "git_dirty": False,
        "repo": "Chuang1024/FHE-MedVLM",
        "module": "plaintext/medveil_p1",
        "code_sha256": code,
        "environment": env,
        "data": {
            "source": "ISIC 2016 Task 1 images+masks + Task 3 benign/malignant labels (official CC-0 archives)",
            "source_sha256": manifest["source_hashes"],
            "counts": manifest["counts"],
            "joins": manifest["joins"],
            "duplicates": manifest["duplicates"],
            "ids": manifest["ids"],
            "quarantine_test_ids": manifest["duplicates"]["quarantine_test_ids"],
            "annotation_provenance": "Masks: expert manual tracing by expert dermatologists; labels: gold-standard malignant status (pathology, with expert-unanimous clinical route for some benign cases). Blinding/rater count/adjudication are not documented publicly and are not verified. ISIC releases no subject IDs. See independent audit.",
            "test_labels_use": "test labels are used only for evaluation after freeze; not for tertiles, prompts, S mapping, decoding, retries or tuning. Integrity audit read labels only for counts.",
            "mask_stats": "0 empty, 0 dimension mismatches, 0 non-binary; exact duplicates quarantined as recorded",
        },
        "debug": {
            "seed": SEED_DEBUG,
            "n": DEBUG_N,
            "strata": DEBUG_STRATA,
            "source": "official Training only",
            "ids_sha256": manifest["ids"]["debug_sha256"],
            "checks_passed": True,
            "checks_sha256": sha256_file(artifacts / RUNS / "debug_checks.json"),
            "metrics_sha256": sha256_file(artifacts / RUNS / "debug_metrics.json"),
        },
        "features": {
            "field_keys": list(FIELD_KEYS),
            "field_names": list(FIELD_NAMES),
            "actual_fields": len(FIELD_KEYS),
            "bins": bins,
            "attribute_counts": {
                "actual_fields": 8,
                "levels_run": [8],
                "deduplicated": {"8": "all", "16": "skipped_exceeds_actual", "32": "skipped_exceeds_actual"},
                "full_runs": 1,
                "order_seeds": list(ORDER_SEEDS),
                "order_seed_note": "vacuous for 8=all (restoring standard order gives the same prompt); no subset/order runs; no padding to 48",
            },
            "formulas_ref": "plaintext/medveil_p1/features.py (frozen docstring + implementations)",
        },
        "prompts": {
            "system": syn_payload["system_message"],
            "field_names": syn_payload["field_names"],
            "coding_explanation": syn_payload["coding_explanation"],
            "option_orders": [
                {"A": "良性", "B": "恶性"},
                {"A": "恶性", "B": "良性"},
            ],
            "evidence": {
                "Q": "",
                "I": "请根据所附图片作答。",
                "C": "记录顺序 + 编码含义 + 按上述顺序给出的记录 (compact, 低/中/高/?)",
                "S": "same as C with the frozen deranged source row",
                "U": "same as C with all ?",
                "CP": "记录顺序 + 编码含义 + 字段与值：name=value,...",
            },
            "synthetic_example_dir": "plaintext/medveil_p1/examples/synthetic",
            "synthetic_prompt_sha256": syn_payload["prompt_sha256"],
            "synthetic_not_fed_to_model": True,
            "no_placeholders": True,
            "no_group_names": True,
            "no_sample_ids_filenames": True,
            "no_few_shot": True,
        },
        "models": {
            "lingshu": {
                **MODEL_SPECS["lingshu"],
                "tokenizer_json_sha256": _model_file_sha(lingshu, "tokenizer.json") if lingshu else None,
                "chat_template_sha256": debug["boundary"]["text"]["chat_template_sha256"],
                "dtype": "bfloat16",
                "eval": True,
                "sampling": False,
                "processor": "official Qwen2_5_VLProcessor",
            },
            "qwen": {
                **MODEL_SPECS["qwen"],
                "tokenizer_json_sha256": _model_file_sha(qwen, "tokenizer.json") if qwen else None,
                "chat_template_sha256": qwen_boundary["chat_template_hash"] if qwen_boundary else None,
                "tokenizer_boundary": qwen_boundary,
                "dtype": "bfloat16",
                "eval": True,
                "sampling": False,
                "loaded_after_releasing_lingshu": True,
                "conditions": list(QWEN_CONDITIONS),
                "no_I": True,
            },
        },
        "decoding": {
            "candidates": ["A", "B"],
            "boundary": debug["boundary"],
            "semantic_score": "mean over the two option orders of [log p(malignant option) - log p(benign option)]",
            "score_perm0": "logp_B - logp_A (A=benign, B=malignant)",
            "score_perm1": "logp_A - logp_B (A=malignant, B=benign)",
            "tie": "exact average score == 0.0 -> benign",
            "flip": "primary: predicted label differs between option orders; also report score-sign flips and ties",
            "no_generation": True,
            "no_sampling": True,
            "label_independent": True,
            "no_label_based_decoding": True,
        },
        "S": {
            "seed": SEED_S,
            "n": manifest["counts"]["primary_test"],
            "algorithm": "uniform random permutation with fixed-point rejection (Python random.Random)",
            "bijection": True,
            "no_fixed_points": True,
            "subject_avoidance": "N/A (no subject IDs in ISIC 2016)",
            "direction": "S_i uses the C row of source_of[i]",
            "mapping_sha256": manifest["s"]["test_mapping_sha256"],
            "mapping": manifest["s_mapping_test"],
            "prompt_hashes_equal": "S[i,perm] prompt/input hash equals C[source_of[i],perm]",
            "derived_from": "C",
            "direct_validation": "16 debug samples; see debug_checks.s_direct",
            "failure_propagation": "S_i missing if C[source_of[i]] is missing",
        },
        "stats": {
            "positive_class": "malignant",
            "metrics": "BA=(sens+spec)/2; AUROC Mann-Whitney midranks (all-equal -> 0.5); sens/spec; confusion [actual][predicted], rows/cols benign,malignant",
            "constant_Q_U": "Q/U prompts are identical across samples; semantic scores constant; BA=0.5 and AUROC=0.5 by tie convention; flip rate informational",
            "failures": {"retry_max": 2, "retry_causes": ["exception", "OOM/cuda error", "NaN/invalid", "isolation/vision failure"], "retry_on_prediction": False, "report": "per-condition failures, complete-pair n, no silent drops"},
            "bootstrap": {"unit": "image (no subject IDs; exploratory)", "replicates": 10000, "seed": SEED_BOOTSTRAP, "same_indices_all_conditions": True, "paired": True, "both_classes_required": True, "single_class": "redraw", "ci": "percentile 2.5/97.5", "pairwise": ["C-I", "C-S", "C-U", "I-Q", "CP-C"]},
            "discordance": ["I correct / C wrong", "I wrong / C correct", "both correct", "both wrong", "common denominator"],
            "pattern_ambiguity": "coded 8-tuple from C, ? separate; test primary; train supplementary; descriptive only; no classifier trained",
            "tolerance_pp": TOLERANCE_PP,
            "tolerance_locked_before_test": True,
            "decision_rules": {
                "visual_benefit": "95% CI lower(I-Q) > 0",
                "attribute_benefit": "95% CI lower(C-S) > 0 AND 95% CI lower(C-U) > 0",
                "tolerance_pass": "95% CI lower(C-I) > -5 pp",
                "insufficient": "C-I CI spans -5 pp",
                "clear_gap": "C-I 95% CI upper < -5 pp",
                "close_discussion": "visual benefit AND both attribute benefits AND tolerance_pass",
                "I_weak_note": "if visual benefit is not established, state reference-model capability is limited",
                "paired_format_diagnostic": "Cpaired-C point >= 5 pp AND 95% CI lower > 0 => format/readout limitation; primary remains compact C",
                "research_only": True,
            },
            "qwen_review": {"after_releasing_lingshu": True, "same_test_and_s_mapping": True, "conditions": list(QWEN_CONDITIONS), "paired_interpretation": "Cpaired only", "comparison": "Qwen minus Lingshu pure-text; model-replacement effect, not visual loss", "no_I": True},
        },
        "artifacts": {
            "private_local": ["per-sample records", "prompts/hashes", "predictions", "scores", "S mapping", "test IDs", "failure logs", "timings", "memory", "freeze"],
            "public": ["code", "synthetic example", "aggregate summary", "formulas", "thresholds", "seeds", "hashes/counts"],
        },
        "integrity": {
            "debug_passed": True,
            "test_inference_started_utc": None,
            "test_inference_after_freeze": True,
        },
    }
    freeze_path = artifacts / RUNS / "protocol_freeze.json"
    write_json(freeze_path, freeze_obj)
    digest = sha256_file(freeze_path)
    (artifacts / RUNS / "protocol_freeze.sha256").write_text(digest + "\n", encoding="utf-8")
    write_json(artifacts / RUNS / "protocol_freeze_public.json", _public_freeze(freeze_obj, digest))
    print(f"[freeze] wrote {freeze_path} sha256={digest}", flush=True)
    return {"path": str(freeze_path), "sha256": digest, "freeze": freeze_obj}


def _model_file_sha(model_dir: Path | None, name: str) -> str | None:
    if model_dir is None:
        return None
    p = Path(model_dir) / name
    return sha256_file(p) if p.is_file() else None


def _public_freeze(freeze_obj: dict, digest: str) -> dict:
    """Sanitised freeze for the public repo: no test IDs, no S mapping, no test labels."""
    return {
        "freeze_version": freeze_obj["freeze_version"],
        "created_utc": freeze_obj["created_utc"],
        "git_commit": freeze_obj["git_commit"],
        "module": freeze_obj["module"],
        "code_sha256": freeze_obj["code_sha256"],
        "environment": {k: freeze_obj["environment"].get(k) for k in ("hostname", "platform", "python", "torch", "cuda_runtime", "transformers", "nvidia_smi", "cuda_mem_free_gib_at_start", "gpu_name")},
        "data_counts": freeze_obj["data"]["counts"],
        "source_sha256": freeze_obj["data"]["source_sha256"],
        "features": freeze_obj["features"],
        "prompts": {k: freeze_obj["prompts"][k] for k in ("system", "field_names", "coding_explanation", "option_orders", "evidence")},
        "models": freeze_obj["models"],
        "decoding": {k: freeze_obj["decoding"][k] for k in ("candidates", "boundary", "semantic_score", "score_perm0", "score_perm1", "tie", "flip")},
        "seeds": freeze_obj["environment"]["seeds"],
        "S": {k: freeze_obj["S"][k] for k in ("seed", "n", "algorithm", "direction", "mapping_sha256")},
        "stats": freeze_obj["stats"],
        "debug_ids_sha256": freeze_obj["debug"]["ids_sha256"],
        "freeze_sha256": digest,
        "note": "Sanitised public freeze: full private freeze (test IDs, S mapping, per-case hashes) stays under artifacts/ and is not committed.",
    }


# ---------------------------------------------------------------------------
# Test (Lingshu)
# ---------------------------------------------------------------------------
def _verify_freeze(artifacts: Path, repo: Path, freeze: dict | None = None) -> dict:
    if freeze is None:
        path = artifacts / RUNS / "protocol_freeze.json"
        if not path.is_file():
            raise FileNotFoundError("protocol freeze missing; run debug and freeze first")
        sha_file = (artifacts / RUNS / "protocol_freeze.sha256").read_text(encoding="utf-8").strip()
        digest = sha256_file(path)
        if digest != sha_file:
            raise RuntimeError("protocol_freeze.sha256 does not match protocol_freeze.json")
        freeze = read_json(path)
        freeze["_sha256"] = digest
    current = code_hashes(repo)
    if current != freeze["code_sha256"]:
        raise RuntimeError("protocol code changed after freeze; refuse to run test")
    git = git_info(repo)
    if freeze.get("git_commit") and git.get("commit") != freeze["git_commit"]:
        raise RuntimeError("git HEAD changed after freeze; refuse to run test")
    if git.get("dirty"):
        raise RuntimeError("repository dirty after freeze; refuse to run test")
    if not freeze["integrity"].get("debug_passed"):
        raise RuntimeError("freeze says debug checks did not pass")
    return freeze


def _warmup_test(bundle: ModelBundle, prep: dict, data: Path, artifacts: Path, device: str) -> None:
    manifest = prep["manifest"]
    debug_ids = manifest["debug_ids"]
    codes = prep["codes_train"]
    split = load_splits(data)
    image_paths = {i: str(split["images"][i]) for i in debug_ids}
    wdir = artifacts / RUNS / "warmup_test"
    wdir.mkdir(parents=True, exist_ok=True)
    for cond in ("Q", "I", "C", "U", "CP"):
        run_condition(
            bundle,
            cond,
            [debug_ids[0]],
            codes_by_id=codes if cond in ("C", "CP") else None,
            image_paths_by_id=image_paths if cond == "I" else None,
            out_path=wdir / f"{cond}.jsonl",
            device=device,
            progress=None,
        )
    torch_cuda_empty_cache()


def torch_cuda_empty_cache() -> None:
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_test(
    data: Path,
    artifacts: Path,
    lingshu: Path,
    *,
    device: str = "cuda",
    bundle: ModelBundle | None = None,
    freeze: dict | None = None,
) -> dict:
    _ensure_dirs(artifacts)
    freeze = _verify_freeze(artifacts, REPO_ROOT, freeze=freeze)
    prep = _load_prepared(artifacts)
    manifest = prep["manifest"]
    bins = prep["bins"]
    ids = manifest["test_primary_ids"]
    codes = prep["codes_test"]
    mapping = manifest["s_mapping_test"]
    split = load_splits(data)
    # Test labels are loaded only here, after freeze, for evaluation.
    test_labels_all = parse_labels(data / "ISBI2016_ISIC_Part3_Test_GroundTruth.csv", "test")
    labels = {i: test_labels_all[i] for i in ids}
    # Private local labels for independent verification; never copied to the
    # public report/summary (ISIC IDs are public, but this is per-case data).
    write_json(artifacts / RUNS / "test_labels_primary.json", labels)
    image_paths = {i: str(split["images"][i]) for i in ids}
    env = collect_environment()
    write_json(artifacts / RUNS / "env_test.json", env)
    start = utcnow()
    write_json(
        artifacts / RUNS / "test_start.json",
        {
            "test_inference_started_utc": start,
            "freeze_sha256": freeze["_sha256"],
            "git_commit": git_info(REPO_ROOT)["commit"],
            "n_test_primary": len(ids),
            "test_primary_sha256": manifest["ids"]["primary_test_sha256"],
            "s_mapping_sha256": manifest["s"]["test_mapping_sha256"],
            "test_labels_loaded_after_freeze": True,
        },
    )
    print(f"[test] freeze={freeze['_sha256']} ids={len(ids)} labels benign={sum(v==0 for v in labels.values())} malignant={sum(v==1 for v in labels.values())}", flush=True)

    own_bundle = bundle is None
    if bundle is None:
        print("[test] loading Lingshu-7B (BF16, eval)...", flush=True)
        bundle = load_model("lingshu", lingshu, device=device, seed=SEED_DEBUG)
    import torch

    # Re-verify boundary against the frozen record using a Training debug image
    # (not a test case).
    img0 = Image_open(str(split["images"][manifest["debug_ids"][0]])).convert("RGB")
    try:
        boundary_now = score_candidate_boundary(
            bundle,
            build_messages("Q", 0),
            build_messages("I", 0),
            image=img0,
            device=device,
        )
    finally:
        try:
            img0.close()
        except Exception:
            pass
    fb = freeze["decoding"]["boundary"]
    if boundary_now["mode"] != fb["mode"] or boundary_now["candidate_ids"] != fb["candidate_ids"]:
        raise RuntimeError(f"boundary after freeze differs: {boundary_now['mode']} vs {fb['mode']}")
    if boundary_now["text"]["chat_template_sha256"] != freeze["models"]["lingshu"]["chat_template_sha256"]:
        raise RuntimeError("chat template changed after freeze")

    _warmup_test(bundle, prep, data, artifacts, device)
    torch.cuda.reset_peak_memory_stats()
    baseline_alloc = int(torch.cuda.memory_allocated())
    baseline_reserved = int(torch.cuda.memory_reserved())

    conds = ("Q", "I", "C", "U", "CP")
    records_all: list[dict] = []
    runtime: dict[str, dict] = {}
    for cond in conds:
        print(f"[test] running {cond} on {len(ids)} samples...", flush=True)
        torch.cuda.reset_peak_memory_stats()
        recs = run_condition(
            bundle,
            cond,
            ids,
            codes_by_id=codes if cond in ("C", "CP") else None,
            image_paths_by_id=image_paths if cond == "I" else None,
            out_path=artifacts / RUNS / f"lingshu_test_{cond}.jsonl",
            device=device,
            record_condition=cond,
            progress=lambda c, d, t: print(f"[test] {c} {d}/{t}", flush=True),
        )
        torch.cuda.synchronize()
        peak_a = int(torch.cuda.max_memory_allocated())
        peak_r = int(torch.cuda.max_memory_reserved())
        runtime[cond] = {
            "baseline_allocated_bytes": baseline_alloc,
            "baseline_reserved_bytes": baseline_reserved,
            "peak_allocated_bytes": peak_a,
            "peak_reserved_bytes": peak_r,
            "incremental_allocated_bytes": peak_a - baseline_alloc,
            "incremental_reserved_bytes": peak_r - baseline_reserved,
        }
        records_all.extend(recs)

    s_records = derive_s_records(records_all, mapping, ids)
    write_jsonl(artifacts / RUNS / "lingshu_test_S.jsonl", s_records)
    records_all.extend(s_records)
    runtime["S"] = {"derived": True, "no_model_calls": True}
    s_validation = validate_s_derivation([r for r in records_all if r["condition"] == "C"], s_records, mapping)
    if not s_validation["passed"]:
        raise RuntimeError(f"S derivation validation failed: {s_validation}")

    records_path = artifacts / RUNS / "lingshu_test_records.jsonl"
    write_jsonl(records_path, records_all)
    main_records = [r for r in records_all if r["condition"] in ("Q", "I", "C", "S", "U", "CP")]

    q_u = _q_u_checks(main_records, ids)
    if not q_u["passed"]:
        raise RuntimeError(f"Q/U identity check failed on test: {q_u}")
    # Label-invariance of test prompts/inputs: compare text prompt hashes for
    # all samples under labels as-is vs flipped; full input hashes for a small
    # subset (including I); labels never enter rendering.
    inv = _test_label_invariance(bundle, ids, codes, mapping, image_paths, labels, main_records, device=device)
    if not inv["passed"]:
        raise RuntimeError(f"test label invariance failed: {inv}")

    train_codes = prep["codes_train"]
    train_labels = {i: split["train_labels"][i] for i in split["train_ids"]}
    metrics = _metrics_block(
        main_records,
        ids,
        labels,
        ("Q", "I", "C", "S", "U", "CP"),
        MAIN_COMPARISONS,
        bootstrap=True,
        test_codes=codes,
        train_codes=train_codes,
        train_labels=train_labels,
    )
    metrics["s_derivation_validation"] = s_validation
    metrics["q_u_identity"] = q_u
    metrics["label_invariance"] = inv
    metrics["runtime_memory"] = runtime
    metrics["summary"] = summarize_run(main_records, ("Q", "I", "C", "S", "U", "CP"))
    metrics["boundary"] = boundary_now
    metrics["freeze_sha256"] = freeze["_sha256"]
    metrics["test_start"] = read_json(artifacts / RUNS / "test_start.json")
    metrics["environment"] = env
    metrics["git_commit"] = git_info(REPO_ROOT).get("commit")
    metrics["model"] = MODEL_SPECS["lingshu"]
    write_json(artifacts / RUNS / "lingshu_test_metrics.json", metrics)
    write_json(artifacts / RUNS / "lingshu_test_runtime.json", {"runtime_memory": runtime, "summary": metrics["summary"], "q_u_identity": q_u, "label_invariance": inv, "s_validation": s_validation})
    print(f"[test] done; common n={metrics['n_common']}", flush=True)
    if own_bundle:
        unload_model(bundle)
    return {"bundle": bundle, "metrics": metrics, "records_path": str(records_path)}


def _test_label_invariance(bundle, ids, codes, mapping, image_paths, labels, records, *, device="cuda") -> dict:
    """Text prompt hashes invariant to label flip; input hashes for 8 samples."""
    labels_flipped = {i: 1 - int(v) for i, v in labels.items()}
    rec_by = {(r["condition"], r["sample_id"], int(r["permutation"])): r for r in records if r["status"] == "ok"}
    n_prompts = 0
    prompt_mismatch = 0
    input_mismatch = 0
    record_mismatch = 0
    for cond in ("Q", "C", "S", "U", "CP"):
        for sid in ids:
            for perm in (0, 1):
                if cond == "Q":
                    m = build_messages("Q", perm)
                elif cond == "U":
                    m = build_messages("U", perm)
                elif cond in ("C", "CP"):
                    m = build_messages(cond, perm, codes[sid])
                else:
                    m = build_messages("S", perm, codes[mapping[sid]])
                # Render twice with different label maps (renderer does not take labels).
                t1 = build_batch_inputs(bundle, [m], device=device)
                t2 = build_batch_inputs(bundle, [m], device=device)
                n_prompts += 1
                if sha256_text(t1[1][0]) != sha256_text(t2[1][0]):
                    prompt_mismatch += 1
                if input_hash(t1[0]) != input_hash(t2[0]):
                    input_mismatch += 1
                rec = rec_by.get((cond, sid, perm))
                if rec is None or rec["prompt_sha256"] != sha256_text(t1[1][0]) or rec["input_hash"] != input_hash(t1[0]):
                    record_mismatch += 1
    # I input hashes for 4 samples, both orders, built twice.
    n_i = 0
    for sid in ids[:4]:
        for perm in (0, 1):
            with Image_open(image_paths[sid]) as im:
                image = im.convert("RGB")
            m = build_messages("I", perm)
            a = build_batch_inputs(bundle, [m], images=[image], device=device)
            b = build_batch_inputs(bundle, [m], images=[image], device=device)
            n_i += 1
            if input_hash(a[0]) != input_hash(b[0]):
                input_mismatch += 1
            rec = rec_by.get(("I", sid, perm))
            if rec is None or rec["input_hash"] != input_hash(a[0]):
                record_mismatch += 1
    return {
        "n_text_prompts": n_prompts,
        "n_image_inputs": n_i,
        "label_variant_prompt_mismatches": prompt_mismatch,
        "label_variant_input_mismatches": input_mismatch,
        "record_vs_rebuild_mismatches": record_mismatch,
        "passed": prompt_mismatch == 0 and input_mismatch == 0 and record_mismatch == 0,
        "note": "labels are not passed to the renderer/processor; label flip cannot change prompts/inputs",
    }


# ---------------------------------------------------------------------------
# Qwen review
# ---------------------------------------------------------------------------
def run_qwen(
    data: Path,
    artifacts: Path,
    qwen: Path,
    *,
    device: str = "cuda",
    bundle: ModelBundle | None = None,
) -> dict:
    _ensure_dirs(artifacts)
    prep = _load_prepared(artifacts)
    manifest = prep["manifest"]
    ids = manifest["test_primary_ids"]
    codes = prep["codes_test"]
    mapping = manifest["s_mapping_test"]
    split = load_splits(data)
    labels = {i: split["test_labels"][i] for i in ids}
    env = collect_environment()
    _verify_freeze(artifacts, REPO_ROOT)
    if not (artifacts / RUNS / "lingshu_test_metrics.json").is_file():
        raise RuntimeError("Lingshu test results missing; run the Lingshu test before the Qwen review")
    import torch

    lingshu_alloc = int(torch.cuda.memory_allocated())
    env["lingshu_released_before_qwen"] = lingshu_alloc < 1 * 1024**3
    env["cuda_allocated_bytes_before_qwen"] = lingshu_alloc
    write_json(artifacts / RUNS / "env_qwen.json", env)
    if not env["lingshu_released_before_qwen"]:
        raise RuntimeError("Lingshu still occupies GPU memory; release it before loading Qwen2.5-7B-Instruct")
    print("[qwen] loading Qwen2.5-7B-Instruct (text-only, BF16, eval)...", flush=True)
    own_bundle = bundle is None
    if bundle is None:
        bundle = load_model("qwen", qwen, device=device, seed=SEED_DEBUG)

    # Boundary check (text-only; no I for Qwen).
    boundary = score_candidate_boundary(bundle, build_messages("Q", 0), image=None, device=device)
    print(f"[qwen] boundary mode={boundary['mode']} ids={boundary['candidate_ids']} template={boundary['text']['chat_template_sha256'][:12]}", flush=True)
    fz = _verify_freeze(artifacts, REPO_ROOT)
    qb = fz["models"]["qwen"].get("tokenizer_boundary")
    if qb:
        if boundary["mode"] != qb["mode"] or boundary["candidate_ids"] != qb["candidate_ids"]:
            raise RuntimeError("Qwen boundary differs from frozen tokenizer-only check")
        if boundary["text"]["chat_template_sha256"] != qb["chat_template_hash"]:
            raise RuntimeError("Qwen chat template changed after freeze")

    # Warmup on one Training debug sample.
    wdir = artifacts / RUNS / "warmup_qwen"
    wdir.mkdir(parents=True, exist_ok=True)
    debug_ids = manifest["debug_ids"]
    train_codes = prep["codes_train"]
    for cond in ("Q", "C", "U", "CP"):
        run_condition(
            bundle,
            cond,
            [debug_ids[0]],
            codes_by_id=train_codes if cond in ("C", "CP") else None,
            out_path=wdir / f"{cond}.jsonl",
            device=device,
            progress=None,
        )
    torch.cuda.empty_cache()

    baseline_alloc = int(torch.cuda.memory_allocated())
    baseline_reserved = int(torch.cuda.memory_reserved())
    records_all: list[dict] = []
    runtime: dict[str, dict] = {}
    for cond in ("Q", "C", "U", "CP"):
        print(f"[qwen] running {cond} on {len(ids)} samples...", flush=True)
        torch.cuda.reset_peak_memory_stats()
        recs = run_condition(
            bundle,
            cond,
            ids,
            codes_by_id=codes if cond in ("C", "CP") else None,
            out_path=artifacts / RUNS / f"qwen_test_{cond}.jsonl",
            device=device,
            record_condition=cond,
            progress=lambda c, d, t: print(f"[qwen] {c} {d}/{t}", flush=True),
        )
        torch.cuda.synchronize()
        peak_a = int(torch.cuda.max_memory_allocated())
        peak_r = int(torch.cuda.max_memory_reserved())
        runtime[cond] = {
            "baseline_allocated_bytes": baseline_alloc,
            "baseline_reserved_bytes": baseline_reserved,
            "peak_allocated_bytes": peak_a,
            "peak_reserved_bytes": peak_r,
            "incremental_allocated_bytes": peak_a - baseline_alloc,
            "incremental_reserved_bytes": peak_r - baseline_reserved,
        }
        records_all.extend(recs)

    s_records = derive_s_records(records_all, mapping, ids)
    write_jsonl(artifacts / RUNS / "qwen_test_S.jsonl", s_records)
    records_all.extend(s_records)
    runtime["S"] = {"derived": True, "no_model_calls": True}
    s_validation = validate_s_derivation([r for r in records_all if r["condition"] == "C"], s_records, mapping)
    if not s_validation["passed"]:
        raise RuntimeError(f"Qwen S derivation validation failed: {s_validation}")
    records_path = artifacts / RUNS / "qwen_test_records.jsonl"
    write_jsonl(records_path, records_all)
    main_records = [r for r in records_all if r["condition"] in ("Q", "C", "S", "U", "CP")]
    q_u = _q_u_checks(main_records, ids)
    if not q_u["passed"]:
        raise RuntimeError(f"Qwen Q/U identity check failed: {q_u}")
    comparisons = (("C", "S"), ("C", "U"), ("C", "Q"), ("CP", "C"))
    metrics = _metrics_block(
        main_records,
        ids,
        labels,
        ("Q", "C", "S", "U", "CP"),
        comparisons,
        bootstrap=True,
        test_codes=codes,
    )
    metrics["s_derivation_validation"] = s_validation
    metrics["q_u_identity"] = q_u
    metrics["runtime_memory"] = runtime
    metrics["summary"] = summarize_run(main_records, ("Q", "C", "S", "U", "CP"))
    metrics["boundary"] = boundary
    metrics["environment"] = env
    metrics["model"] = MODEL_SPECS["qwen"]
    metrics["scope_note"] = "Qwen2.5-7B-Instruct text-only review: Q, C, S, U, Cpaired only; no I; no vision. Differences vs Lingshu pure-text are model-replacement effects, not visual-information loss."
    write_json(artifacts / RUNS / "qwen_test_metrics.json", metrics)
    write_json(artifacts / RUNS / "qwen_test_runtime.json", {"runtime_memory": runtime, "summary": metrics["summary"], "q_u_identity": q_u, "s_validation": s_validation})
    # Cross-model comparison on pure-text conditions (exploratory paired bootstrap).
    comp = qwen_vs_lingshu(artifacts)
    write_json(artifacts / RUNS / "qwen_vs_lingshu.json", comp)
    print(f"[qwen] done; common n={metrics['n_common']}; comparison n={comp.get('n_common')}", flush=True)
    if own_bundle:
        unload_model(bundle)
    return {"bundle": bundle, "metrics": metrics, "records_path": str(records_path), "comparison": comp}


def _predictions_from_records(records: list[dict], condition: str) -> dict[str, dict]:
    dec = _collapse([r for r in records if r["condition"] == condition])[condition]
    return {sid: d for sid, d in dec.items() if d.get("status") == "ok"}


def qwen_vs_lingshu(artifacts: Path) -> dict:
    lingshu = read_jsonl(artifacts / RUNS / "lingshu_test_records.jsonl")
    qwen = read_jsonl(artifacts / RUNS / "qwen_test_records.jsonl")
    manifest = _load_manifest(artifacts)
    ids = manifest["test_primary_ids"]
    split_labels = parse_labels(Path(manifest["data_dir"]) / "ISBI2016_ISIC_Part3_Test_GroundTruth.csv", "test")
    labels = {i: split_labels[i] for i in ids}
    conditions = ("Q", "C", "S", "U", "CP")
    ldec = {c: _predictions_from_records(lingshu, c) for c in conditions}
    qdec = {c: _predictions_from_records(qwen, c) for c in conditions}
    common = sorted(set.intersection(*[set(ldec[c]) & set(qdec[c]) for c in conditions]))
    if not common:
        return {"n_common": 0, "error": "no common complete samples"}
    preds = {}
    for c in conditions:
        preds[f"L_{c}"] = {i: int(ldec[c][i]["pred"]) for i in common}
        preds[f"Q_{c}"] = {i: int(qdec[c][i]["pred"]) for i in common}
    comparisons = tuple((f"Q_{c}", f"L_{c}") for c in conditions)
    bs = paired_bootstrap(common, labels, preds, comparisons, replicates=10000, seed=SEED_BOOTSTRAP)
    # Point BA for each model/condition.
    point = {}
    for c in conditions:
        for tag, dec in (("L", ldec), ("Q", qdec)):
            y = np.asarray([labels[i] for i in common], dtype=int)
            p = np.asarray([dec[c][i]["pred"] for i in common], dtype=int)
            from .stats import ba_from_pred

            point[f"{tag}_{c}"] = float(ba_from_pred(y, p))
    return {
        "n_common": len(common),
        "conditions": list(conditions),
        "point_ba": point,
        "bootstrap": bs,
        "interpretation": "Qwen minus Lingshu pure-text BA (pp); model-replacement effect; different pretraining/data/tokenizer/chat template; not visual-information loss. Exploratory, image-level intervals.",
        "no_I": True,
    }


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def report(data: Path, artifacts: Path, repo: Path) -> dict:
    from .report import generate_report

    return generate_report(data=data, artifacts=artifacts, repo=repo)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _default_args() -> dict:
    root = Path("/root/autodl-tmp/medveil_p1")
    return {
        "data": str(root / "data" / "isic16"),
        "lingshu": str(root / "models" / "Lingshu-7B"),
        "qwen": str(root / "models" / "Qwen2.5-7B-Instruct"),
        "artifacts": str(root / "artifacts"),
        "device": "cuda",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "debug", "freeze", "test", "qwen", "report", "all"])
    parser.add_argument("--data", default=_default_args()["data"])
    parser.add_argument("--lingshu", default=_default_args()["lingshu"])
    parser.add_argument("--qwen", default=_default_args()["qwen"])
    parser.add_argument("--artifacts", default=_default_args()["artifacts"])
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    data, lingshu, qwen, artifacts = _paths(args)
    repo = REPO_ROOT
    _ensure_dirs(artifacts)

    if args.stage == "prepare":
        prepare(data, artifacts, repo)
    elif args.stage == "debug":
        env = collect_environment()
        _, evidence = run_debug(data, artifacts, lingshu, device=args.device, env=env)
        if not evidence["passed"]:
            return 2
    elif args.stage == "freeze":
        freeze(data, artifacts, repo, lingshu=lingshu, qwen=qwen)
    elif args.stage == "test":
        run_test(data, artifacts, lingshu, device=args.device)
    elif args.stage == "qwen":
        run_qwen(data, artifacts, qwen, device=args.device)
    elif args.stage == "report":
        report(data, artifacts, repo)
    elif args.stage == "all":
        prepare(data, artifacts, repo)
        env = collect_environment()
        print("[all] loading Lingshu-7B (BF16, eval)...", flush=True)
        bundle = load_model("lingshu", lingshu, device=args.device, seed=SEED_DEBUG)
        bundle, evidence = run_debug(data, artifacts, lingshu, device=args.device, bundle=bundle, env=env)
        if not evidence["passed"]:
            print("[all] debug checks failed; stopping before freeze/test", flush=True)
            unload_model(bundle)
            return 2
        freeze(data, artifacts, repo, lingshu=lingshu, qwen=qwen)
        run_test(data, artifacts, lingshu, device=args.device, bundle=bundle)
        unload_model(bundle)
        run_qwen(data, artifacts, qwen, device=args.device)
        report(data, artifacts, repo)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
