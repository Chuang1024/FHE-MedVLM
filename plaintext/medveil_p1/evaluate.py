"""Condition runners for the frozen Lingshu and Qwen text-only evaluations.

All model calls are batch-size 1 (except the Q/U constant-prompt reuse, which
still runs one call per option order and broadcasts).  The task fixes the
question/options per condition, so S is obtained by reindexing C logits on the
frozen derangement; direct S is run only on the 16 debug samples to validate
that derivation.  No label is passed to any prompt or scoring call.
"""
from __future__ import annotations

import gc
import json
import math
import time
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import torch
from PIL import Image

from .config import (
    CONDITION_LABELS,
    CONDITIONS,
    FIELD_KEYS,
    QWEN_CONDITIONS,
)
from .protocol import read_jsonl, sha256_json, sha256_text, write_jsonl
from .scoring import (
    ModelBundle,
    build_batch_inputs,
    render_chat,
    score_prepared_inputs,
    semantic_scores,
)
from .prompts import build_messages

RETRIES = 2  # total attempts = 1 + RETRIES


def load_codes(path: Path) -> dict[str, tuple[str, ...]]:
    rows = read_jsonl(path)
    out = {}
    for row in rows:
        codes = tuple(row["codes"])
        if len(codes) != len(FIELD_KEYS):
            raise ValueError(f"bad code row for {row['id']}")
        out[row["id"]] = codes
    return out


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _call_once(
    bundle: ModelBundle,
    messages: list[dict],
    *,
    image_path: str | None,
    expect_image: bool,
    device: str,
) -> dict:
    """Run one independent prompt/session and return scored data + timings."""
    image = None
    image_load_s = 0.0
    if expect_image:
        t_img = time.perf_counter()
        with Image.open(image_path) as im:
            image = im.convert("RGB")
        image_load_s = time.perf_counter() - t_img
    _sync()
    t0 = time.perf_counter()
    inputs, texts = build_batch_inputs(
        bundle,
        [messages],
        images=[image] if expect_image else None,
        device=device,
    )
    _sync()
    prep_s = time.perf_counter() - t0
    _sync()
    t1 = time.perf_counter()
    scored = score_prepared_inputs(
        bundle,
        inputs,
        texts,
        expect_image=expect_image,
        images=[image] if expect_image else None,
        device=device,
    )
    _sync()
    forward_s = time.perf_counter() - t1
    if expect_image:
        if bundle.is_multimodal and scored["vision_calls"] <= 0:
            raise RuntimeError("I condition did not call the vision tower")
        if image is None:
            raise RuntimeError("I condition missing image")
    else:
        if bundle.is_multimodal and scored["vision_calls"] != 0:
            raise RuntimeError(f"text condition called vision tower {scored['vision_calls']} times")
    if not scored["isolation"]["passed"]:
        raise RuntimeError(f"input isolation failed: {scored['isolation']['problems']}")
    total_s = image_load_s + prep_s + forward_s
    return {
        "logp_A": float(scored["logp_A"][0]),
        "logp_B": float(scored["logp_B"][0]),
        "prompt_sha256": scored["prompt_hashes"][0],
        "input_hash": scored["input_hash"],
        "token_count": int(scored["token_counts"][0]),
        "image_tokens": int(scored["image_tokens"][0]),
        "vision_calls": int(scored["vision_calls"]),
        "candidate_mode": scored["candidate_mode"],
        "isolation_passed": bool(scored["isolation"]["passed"]),
        "image_load_s": float(image_load_s),
        "prep_s": float(prep_s),
        "forward_s": float(forward_s),
        "total_s": float(total_s),
        "image_path": str(image_path) if image_path else None,
        "prompt_text": texts[0],
    }


def _base_record(model_kind: str, condition: str, sample_id: str, permutation: int) -> dict:
    return {
        "model": model_kind,
        "condition": condition,
        "sample_id": sample_id,
        "permutation": int(permutation),
        "status": "failed",
        "error": None,
        "attempts": 0,
        "reused": False,
        "reuse_scope": None,
        "derived_from": None,
        "source_id": None,
        "logp_A": None,
        "logp_B": None,
        "score": None,
        "pred": None,
        "tie": None,
        "prompt_sha256": None,
        "input_hash": None,
        "token_count": None,
        "image_tokens": None,
        "vision_calls": None,
        "candidate_mode": None,
        "isolation_passed": None,
        "image_load_s": None,
        "prep_s": None,
        "forward_s": None,
        "total_s": None,
        "amortized_total_s": None,
        "image_path": None,
        "prompt_text": None,
    }


def _apply_scores(rec: dict, logp_A: float, logp_B: float, permutation: int) -> None:
    scores = semantic_scores(logp_A, logp_B, permutation)
    rec.update(
        {
            "logp_A": float(logp_A),
            "logp_B": float(logp_B),
            "score": float(scores["score"]),
            "pred": int(scores["pred"]),
            "tie": bool(scores["tie"]),
        }
    )


def _write(out_path: Path, records: Sequence[dict]) -> None:
    write_jsonl(out_path, records)


def _call_with_retries(bundle, messages, *, image_path, expect_image, device, max_attempts=RETRIES + 1):
    last = None
    for attempt in range(1, max_attempts + 1):
        try:
            data = _call_once(
                bundle,
                messages,
                image_path=image_path,
                expect_image=expect_image,
                device=device,
            )
            return data, attempt, None
        except Exception as exc:  # technical failure only
            last = f"{type(exc).__name__}: {exc}"
            torch.cuda.empty_cache()
            gc.collect()
            time.sleep(0.5 * attempt)
    return None, max_attempts, last


def run_condition(
    bundle: ModelBundle,
    condition: str,
    sample_ids: Sequence[str],
    *,
    codes_by_id: Mapping[str, Sequence[str]] | None = None,
    image_paths_by_id: Mapping[str, str] | None = None,
    out_path: Path,
    device: str = "cuda",
    record_condition: str | None = None,
    message_condition: str | None = None,
    progress_every: int = 25,
    progress=None,
) -> list[dict]:
    """Run one condition and write per-call records.

    Q and U have sample-independent prompts; their two option-order calls are
    made once and broadcast to all samples (reuse is recorded).  C, CP and I are
    run per sample and per option order.  S is not run here for the main test;
    it is derived from C in `derive_s_records`.  Direct S debug validation can
    call this function with `message_condition="S"` and `record_condition="S_direct"`.
    """
    record_condition = record_condition or condition
    message_condition = message_condition or condition
    sample_ids = sorted(sample_ids)
    if condition in ("Q", "U"):
        if codes_by_id is not None or image_paths_by_id is not None:
            raise ValueError("Q/U must not receive attributes or images")
    elif condition in ("C", "CP", "S"):
        if codes_by_id is None:
            raise ValueError(f"{condition} needs codes")
        for sid in sample_ids:
            if sid not in codes_by_id:
                raise KeyError(f"missing codes for {sid}")
        if image_paths_by_id is not None:
            raise ValueError(f"{condition} must not receive images")
    elif condition == "I":
        if image_paths_by_id is None or codes_by_id is not None:
            raise ValueError("I needs images and must not receive attributes")
        for sid in sample_ids:
            if sid not in image_paths_by_id:
                raise KeyError(f"missing image for {sid}")
    else:
        raise ValueError(f"unknown condition: {condition}")

    records: list[dict] = []
    if condition in ("Q", "U"):
        # One call per option order, then broadcast.
        for perm in (0, 1):
            messages = build_messages(message_condition, perm)
            data, attempts, err = _call_with_retries(
                bundle,
                messages,
                image_path=None,
                expect_image=False,
                device=device,
            )
            if data is None:
                for sid in sample_ids:
                    rec = _base_record(bundle.kind, record_condition, sid, perm)
                    rec.update(
                        {
                            "status": "failed",
                            "error": err,
                            "attempts": attempts,
                            "reused": True,
                            "reuse_scope": "all_samples",
                        }
                    )
                    records.append(rec)
                continue
            for sid in sample_ids:
                rec = _base_record(bundle.kind, record_condition, sid, perm)
                rec.update(
                    {
                        "status": "ok",
                        "attempts": attempts,
                        "reused": True,
                        "reuse_scope": "all_samples",
                        "prompt_sha256": data["prompt_sha256"],
                        "input_hash": data["input_hash"],
                        "token_count": data["token_count"],
                        "image_tokens": data["image_tokens"],
                        "vision_calls": data["vision_calls"],
                        "candidate_mode": data["candidate_mode"],
                        "isolation_passed": data["isolation_passed"],
                        "image_load_s": 0.0,
                        "prep_s": data["prep_s"],
                        "forward_s": data["forward_s"],
                        "total_s": data["total_s"],
                        "amortized_total_s": data["total_s"] / len(sample_ids),
                        "prompt_text": data["prompt_text"],
                    }
                )
                _apply_scores(rec, data["logp_A"], data["logp_B"], perm)
                records.append(rec)
        _write(out_path, records)
        return records

    total = len(sample_ids) * 2
    done = 0
    for sid in sample_ids:
        for perm in (0, 1):
            rec = _base_record(bundle.kind, record_condition, sid, perm)
            if condition == "I":
                messages = build_messages("I", perm)
                image_path = image_paths_by_id[sid]
            else:
                messages = build_messages(message_condition, perm, codes_by_id[sid])
                image_path = None
            data, attempts, err = _call_with_retries(
                bundle,
                messages,
                image_path=image_path,
                expect_image=(condition == "I"),
                device=device,
            )
            rec["attempts"] = attempts
            if data is None:
                rec.update({"status": "failed", "error": err, "image_path": image_path})
            else:
                rec.update(
                    {
                        "status": "ok",
                        "prompt_sha256": data["prompt_sha256"],
                        "input_hash": data["input_hash"],
                        "token_count": data["token_count"],
                        "image_tokens": data["image_tokens"],
                        "vision_calls": data["vision_calls"],
                        "candidate_mode": data["candidate_mode"],
                        "isolation_passed": data["isolation_passed"],
                        "image_load_s": data["image_load_s"],
                        "prep_s": data["prep_s"],
                        "forward_s": data["forward_s"],
                        "total_s": data["total_s"],
                        "amortized_total_s": data["total_s"],
                        "image_path": data["image_path"],
                        "prompt_text": data["prompt_text"],
                    }
                )
                _apply_scores(rec, data["logp_A"], data["logp_B"], perm)
            records.append(rec)
            done += 1
            if progress is not None and (done % progress_every == 0 or done == total):
                progress(record_condition, done, total)
            if done % 20 == 0:
                _write(out_path, records)
    _write(out_path, records)
    return records


def derive_s_records(
    c_records: Sequence[dict],
    mapping: Mapping[str, str],
    sample_ids: Sequence[str],
    *,
    condition: str = "S",
) -> list[dict]:
    """Derive S logits by reindexing C on the frozen derangement.

    Direction: S_i uses C[source_of[i]] (mapping[i] = source id).  This is a
    bijection with no fixed points; prompts are identical because the question
    and option order are fixed and the C prompt contains only the attribute row.
    Missing/failed C sources propagate to S.
    """
    c_by_key = {(r["sample_id"], int(r["permutation"])): r for r in c_records if r["condition"] == "C"}
    out: list[dict] = []
    for sid in sorted(sample_ids):
        if sid not in mapping:
            raise KeyError(f"S mapping missing {sid}")
        src = mapping[sid]
        if src == sid:
            raise ValueError(f"S fixed point for {sid}")
        for perm in (0, 1):
            rec = _base_record(c_records[0]["model"], condition, sid, perm)
            src_rec = c_by_key.get((src, perm))
            rec.update(
                {
                    "reused": True,
                    "reuse_scope": "source_C_sample",
                    "derived_from": "C",
                    "source_id": src,
                    "image_path": None,
                }
            )
            if src_rec is None:
                rec["error"] = f"C source {src} perm {perm} missing"
                out.append(rec)
                continue
            rec["attempts"] = 0
            if src_rec["status"] != "ok":
                rec.update({"status": "failed", "error": f"C source {src} failed: {src_rec.get('error')}"})
                out.append(rec)
                continue
            rec.update(
                {
                    "status": "ok",
                    "prompt_sha256": src_rec["prompt_sha256"],
                    "input_hash": src_rec["input_hash"],
                    "token_count": src_rec["token_count"],
                    "image_tokens": src_rec["image_tokens"],
                    "vision_calls": src_rec["vision_calls"],
                    "candidate_mode": src_rec["candidate_mode"],
                    "isolation_passed": src_rec["isolation_passed"],
                    "logp_A": src_rec["logp_A"],
                    "logp_B": src_rec["logp_B"],
                    "score": src_rec["score"],
                    "pred": src_rec["pred"],
                    "tie": src_rec["tie"],
                    "prompt_text": src_rec.get("prompt_text"),
                }
            )
            out.append(rec)
    return out


def validate_s_derivation(
    c_records: Sequence[dict],
    s_records: Sequence[dict],
    mapping: Mapping[str, str],
) -> dict:
    """Check prompt/input hash equality and S_i == C_source for both orders."""
    c_by_key = {(r["sample_id"], int(r["permutation"])): r for r in c_records if r["condition"] == "C"}
    s_by_key = {(r["sample_id"], int(r["permutation"])): r for r in s_records if r["condition"] == "S"}
    checked = 0
    hash_mismatch = []
    score_mismatch = []
    status_mismatch = []
    for sid, src in mapping.items():
        for perm in (0, 1):
            cr = c_by_key.get((src, perm))
            sr = s_by_key.get((sid, perm))
            if sr is None:
                status_mismatch.append(f"{sid}:{perm}:missing S")
                continue
            checked += 1
            if cr is None:
                status_mismatch.append(f"{sid}:{perm}:missing C source {src}")
                continue
            if cr["status"] != sr["status"]:
                status_mismatch.append(f"{sid}:{perm}:status {sr['status']} != {cr['status']}")
            if cr["status"] == "ok":
                if cr["prompt_sha256"] != sr["prompt_sha256"]:
                    hash_mismatch.append(f"{sid}:{perm}:prompt")
                if cr["input_hash"] != sr["input_hash"]:
                    hash_mismatch.append(f"{sid}:{perm}:input")
                if abs(float(cr["score"]) - float(sr["score"])) > 0:
                    score_mismatch.append(f"{sid}:{perm}")
    return {
        "checked_pairs": checked,
        "expected_pairs": 2 * len(mapping),
        "prompt_and_input_hash_mismatches": len(hash_mismatch),
        "score_mismatches": len(score_mismatch),
        "status_mismatches": len(status_mismatch),
        "passed": not hash_mismatch and not score_mismatch and not status_mismatch and checked == 2 * len(mapping),
        "direction": "S_i uses C[source_of[i]]",
    }


def condition_summary(records: Sequence[dict], condition: str) -> dict:
    """Descriptive timing/token/failure summary for one condition."""
    rows = [r for r in records if r["condition"] == condition]
    ok = [r for r in rows if r["status"] == "ok"]
    failed = [r for r in rows if r["status"] != "ok"]

    def stats(key: str, subset=ok):
        vals = [float(r[key]) for r in subset if r.get(key) is not None]
        if not vals:
            return None
        return {
            "mean": float(sum(vals) / len(vals)),
            "min": float(min(vals)),
            "median": float(sorted(vals)[len(vals) // 2]),
            "max": float(max(vals)),
            "n": len(vals),
        }

    tokens = stats("token_count")
    image_tokens = stats("image_tokens")
    # Q/U records are repeated per sample; latency stats use unique calls.
    # S is derived from C and has no model call of its own.
    derived = any(r.get("derived_from") == "C" for r in ok)
    unique_calls = {}
    if not derived:
        for r in ok:
            if r.get("reused") and r.get("reuse_scope") == "all_samples":
                unique_calls[(r["permutation"], r.get("prompt_sha256"))] = r
            else:
                unique_calls[(r["sample_id"], r["permutation"])] = r
    call_rows = list(unique_calls.values())
    out = {
        "condition": condition,
        "records": len(rows),
        "ok_records": len(ok),
        "failed_records": len(failed),
        "n_samples": len({r["sample_id"] for r in rows}),
        "unique_model_calls": len(call_rows),
        "reused_constant_prompt": any(r.get("reuse_scope") == "all_samples" for r in ok),
        "derived_from_C": any(r.get("derived_from") == "C" for r in ok),
        "failure_examples": [{"sample_id": r["sample_id"], "permutation": r["permutation"], "error": r.get("error")} for r in failed[:5]],
        "token_count": tokens,
        "image_tokens": image_tokens,
        "text_tokens": None,
        "latency": {
            "image_load_s": stats("image_load_s", call_rows),
            "prep_s": stats("prep_s", call_rows),
            "forward_s": stats("forward_s", call_rows),
            "total_s": stats("total_s", call_rows),
            "amortized_total_s": stats("amortized_total_s", call_rows),
            "n_calls": len(call_rows),
        },
        "vision_calls": sorted({int(r["vision_calls"]) for r in ok if r.get("vision_calls") is not None}),
        "candidate_modes": sorted({str(r.get("candidate_mode")) for r in ok}),
    }
    if tokens and image_tokens:
        out["text_tokens"] = {
            "mean": float(tokens["mean"] - image_tokens["mean"]),
            "note": "token_count includes image tokens for I",
        }
    return out


def summarize_run(records: Sequence[dict], conditions: Sequence[str]) -> dict:
    return {c: condition_summary(records, c) for c in conditions}


def load_test_images(paths: Mapping[str, str], ids: Sequence[str]) -> dict:
    return {i: str(paths[i]) for i in ids}
