"""Metrics, paired image-level bootstrap, ambiguity and decision rules.

ISIC 2016 releases no subject/patient identifiers.  Every bootstrap interval is
therefore an *exploratory image-level* interval and must not be described as
subject-grouped or patient-independent.  The same bootstrap indices are used
for every condition and every paired comparison.
"""
from __future__ import annotations

import math
from typing import Iterable, Mapping, Sequence

import numpy as np

from .config import (
    BOOTSTRAP_REPLICATES,
    FIELD_KEYS,
    MAIN_COMPARISONS,
    SEED_BOOTSTRAP,
    TOLERANCE_PP,
)


# ---------------------------------------------------------------------------
# Basic metrics
# ---------------------------------------------------------------------------
def confusion(y_true: Sequence[int], y_pred: Sequence[int]) -> dict:
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(y_pred, dtype=int)
    if y.shape != p.shape:
        raise ValueError("y_true/y_pred shape mismatch")
    tn = int(((y == 0) & (p == 0)).sum())
    fp = int(((y == 0) & (p == 1)).sum())
    fn = int(((y == 1) & (p == 0)).sum())
    tp = int(((y == 1) & (p == 1)).sum())
    return {
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "matrix_actual_by_predicted": [[tn, fp], [fn, tp]],
        "row_order": ["benign", "malignant"],
        "col_order": ["benign", "malignant"],
    }


def auroc(y_true: Sequence[int], scores: Sequence[float]) -> float | None:
    """Rank-based AUROC with midranks; all-equal scores -> 0.5.

    Higher score = more evidence for malignant (positive class).  Returns None
    if either class is absent.
    """
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=np.float64)
    n1 = int((y == 1).sum())
    n0 = int((y == 0).sum())
    if n1 == 0 or n0 == 0:
        return None
    order = np.argsort(s, kind="mergesort")
    sorted_s = s[order]
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        avg_rank = (i + 1 + j + 1) / 2.0  # 1-based average rank
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    sum_pos = float(ranks[y == 1].sum())
    auc = (sum_pos - n1 * (n1 + 1) / 2.0) / (n1 * n0)
    return float(auc)


def binary_metrics(y_true: Sequence[int], y_pred: Sequence[int], scores: Sequence[float] | None = None) -> dict:
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(y_pred, dtype=int)
    cm = confusion(y, p)
    tp, tn, fp, fn = cm["tp"], cm["tn"], cm["fp"], cm["fn"]
    sens = None if (tp + fn) == 0 else tp / float(tp + fn)
    spec = None if (tn + fp) == 0 else tn / float(tn + fp)
    ba = None if sens is None or spec is None else (sens + spec) / 2.0
    return {
        "n": int(len(y)),
        "n_benign": int((y == 0).sum()),
        "n_malignant": int((y == 1).sum()),
        "ba": ba,
        "auroc": auroc(y, scores) if scores is not None else None,
        "sensitivity": sens,
        "specificity": spec,
        "confusion": cm,
        "accuracy": float((y == p).mean()) if len(y) else None,
    }


def ba_from_pred(y: np.ndarray, pred: np.ndarray) -> float:
    y = np.asarray(y, dtype=int)
    p = np.asarray(pred, dtype=int)
    pos = y == 1
    neg = y == 0
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    sens = float(p[pos].mean())
    spec = float((1 - p[neg]).mean())
    return (sens + spec) / 2.0


# ---------------------------------------------------------------------------
# Paired image-level bootstrap
# ---------------------------------------------------------------------------
def paired_bootstrap(
    ids: Sequence[str],
    labels: Mapping[str, int],
    predictions: Mapping[str, Mapping[str, int]],
    comparisons: Sequence[tuple[str, str]] = MAIN_COMPARISONS,
    *,
    replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = SEED_BOOTSTRAP,
) -> dict:
    """Percentile paired bootstrap with the same indices for every condition.

    `labels[id]` is 0 benign / 1 malignant; `predictions[condition][id]` is the
    semantic prediction (0/1) on the common complete set.  A replicate containing
    only one class is redrawn; the redraw count is recorded.  BA differences are
    computed within each replicate, in percentage points.
    """
    ids = sorted(ids)
    y = np.asarray([int(labels[i]) for i in ids], dtype=int)
    preds = {c: np.asarray([int(predictions[c][i]) for i in ids], dtype=int) for c in predictions}
    n = len(ids)
    if n == 0:
        raise ValueError("empty bootstrap sample")
    if not (y == 1).any() or not (y == 0).any():
        raise ValueError("common complete-case set needs both classes")
    rng = np.random.default_rng(seed)
    accepted: list[np.ndarray] = []
    redraws = 0
    attempts = 0
    while len(accepted) < replicates:
        attempts += 1
        if attempts > replicates * 1000 + 10000:
            raise RuntimeError("too many single-class bootstrap resamples; check class balance")
        idx = rng.integers(0, n, size=n)
        yy = y[idx]
        if not (yy == 1).any() or not (yy == 0).any():
            redraws += 1
            continue
        accepted.append(idx)
    # Evaluate all conditions on each accepted replicate; all conditions share idx.
    ba_samples: dict[str, np.ndarray] = {c: np.empty(replicates, dtype=np.float64) for c in preds}
    for r, idx in enumerate(accepted):
        yy = y[idx]
        for c, p in preds.items():
            ba_samples[c][r] = ba_from_pred(yy, p[idx])
    out = {
        "unit": "image (no subject IDs; exploratory)",
        "replicates": replicates,
        "seed": seed,
        "n": n,
        "n_benign": int((y == 0).sum()),
        "n_malignant": int((y == 1).sum()),
        "single_class_redraws": int(redraws),
        "draws_total": int(attempts),
        "ci_percentiles": [2.5, 97.5],
        "ba": {},
        "differences_pp": {},
    }
    for c, arr in ba_samples.items():
        point = ba_from_pred(y, preds[c])
        lo, hi = np.percentile(arr * 100.0, [2.5, 97.5])
        out["ba"][c] = {
            "point": float(point),
            "ci95": [float(lo / 100.0), float(hi / 100.0)],
            "bootstrap_mean": float(arr.mean()),
        }
    for a, b in comparisons:
        if a not in ba_samples or b not in ba_samples:
            raise KeyError(f"comparison refers to missing condition: {a}-{b}")
        diff = (ba_samples[a] - ba_samples[b]) * 100.0
        point = (ba_from_pred(y, preds[a]) - ba_from_pred(y, preds[b])) * 100.0
        lo, hi = np.percentile(diff, [2.5, 97.5])
        out["differences_pp"][f"{a}-{b}"] = {
            "point": float(point),
            "ci95": [float(lo), float(hi)],
            "bootstrap_mean": float(diff.mean()),
        }
    return out


# ---------------------------------------------------------------------------
# Error analyses
# ---------------------------------------------------------------------------
def discordance(
    ids: Sequence[str],
    labels: Mapping[str, int],
    pred_a: Mapping[str, int],
    pred_b: Mapping[str, int],
    a_id: str = "I",
    b_id: str = "C",
) -> dict:
    """Count correctness discordance for two conditions on the common set."""
    ids = sorted(ids)
    counts = {
        f"{a_id}_correct_{b_id}_wrong": 0,
        f"{a_id}_wrong_{b_id}_correct": 0,
        "both_correct": 0,
        "both_wrong": 0,
    }
    for i in ids:
        ya = pred_a[i] == labels[i]
        yb = pred_b[i] == labels[i]
        if ya and not yb:
            counts[f"{a_id}_correct_{b_id}_wrong"] += 1
        elif yb and not ya:
            counts[f"{a_id}_wrong_{b_id}_correct"] += 1
        elif ya and yb:
            counts["both_correct"] += 1
        else:
            counts["both_wrong"] += 1
    counts["n"] = len(ids)
    counts["a"] = a_id
    counts["b"] = b_id
    return counts


def pattern_ambiguity(codes: Mapping[str, Sequence[str]], labels: Mapping[str, int], ids: Sequence[str]) -> dict:
    """Summarise identical coded attribute patterns that contain both classes.

    Descriptive only; no classifier is fitted and no labels are used for
    selection or tuning.  `?` is a separate level.
    """
    ids = sorted(ids)
    groups: dict[tuple[str, ...], list[int]] = {}
    for i in ids:
        key = tuple(codes[i])
        groups.setdefault(key, []).append(int(labels[i]))
    patterns = []
    ambiguous = []
    samples_in_ambiguous = 0
    ambiguous_benign = 0
    ambiguous_malignant = 0
    for key, ys in groups.items():
        n = len(ys)
        b = sum(v == 0 for v in ys)
        m = sum(v == 1 for v in ys)
        row = {"pattern": list(key), "n": n, "benign": b, "malignant": m, "ambiguous": bool(b > 0 and m > 0)}
        patterns.append(row)
        if b > 0 and m > 0:
            ambiguous.append(row)
            samples_in_ambiguous += n
            ambiguous_benign += b
            ambiguous_malignant += m
    ambiguous.sort(key=lambda r: (-r["n"], r["pattern"]))
    patterns.sort(key=lambda r: (-r["n"], r["pattern"]))
    return {
        "n_samples": len(ids),
        "unique_patterns": len(groups),
        "patterns_both_classes": len(ambiguous),
        "samples_in_ambiguous_patterns": samples_in_ambiguous,
        "ambiguous_class_split": {"benign": ambiguous_benign, "malignant": ambiguous_malignant},
        "ambiguous_fraction_of_samples": samples_in_ambiguous / len(ids) if ids else None,
        "top_ambiguous_patterns": ambiguous[:20],
        "top_patterns": patterns[:20],
        "?": "? is treated as a separate level",
        "note": "descriptive; no classifier trained; test-primary split",
    }


# ---------------------------------------------------------------------------
# Decision rule (pre-locked 5 pp tolerance and section-6 predicates)
# ---------------------------------------------------------------------------
def apply_decision(diff_ci: Mapping[str, Mapping], ba: Mapping[str, float] | None = None, *, tolerance_pp: float = TOLERANCE_PP) -> dict:
    """Apply the pre-specified research predicates, not clinical criteria."""
    def lo(key):
        return float(diff_ci[key]["ci95"][0])

    def hi(key):
        return float(diff_ci[key]["ci95"][1])

    def point(key):
        return float(diff_ci[key]["point"])

    visual_benefit = lo("I-Q") > 0
    attr_vs_mismatch = lo("C-S") > 0
    attr_vs_unknown = lo("C-U") > 0
    tolerance_lo = lo("C-I")
    tolerance_hi = hi("C-I")
    tolerance_pass = tolerance_lo > -tolerance_pp
    tolerance_insufficient = tolerance_lo <= -tolerance_pp <= tolerance_hi
    clear_gap = tolerance_hi < -tolerance_pp
    all_closeness_prereqs = visual_benefit and attr_vs_mismatch and attr_vs_unknown
    close_discussion = all_closeness_prereqs and tolerance_pass
    paired_better = (point("CP-C") >= tolerance_pp) and (lo("CP-C") > 0)
    if not all_closeness_prereqs:
        verdict = "prerequisites_not_met"
    elif clear_gap:
        verdict = "clear_gap_below_tolerance"
    elif close_discussion:
        verdict = "tolerance_zone_with_prerequisites_met"
    elif tolerance_insufficient:
        verdict = "evidence_insufficient_ci_spans_minus5pp"
    else:
        verdict = "tolerance_not_met_lower_bound"
    return {
        "tolerance_pp": tolerance_pp,
        "positive_class": "malignant",
        "predicates": {
            "visual_benefit_I-Q_lower_gt_0": visual_benefit,
            "attribute_benefit_C-S_lower_gt_0": attr_vs_mismatch,
            "attribute_benefit_C-U_lower_gt_0": attr_vs_unknown,
            "C-I_lower_gt_-5pp": tolerance_pass,
            "C-I_CI_spans_-5pp": tolerance_insufficient,
            "C-I_upper_lt_-5pp": clear_gap,
            "all_closeness_prerequisites": all_closeness_prereqs,
            "discuss_closeness": close_discussion,
            "I_visual_benefit_not_established": not visual_benefit,
            "Cpaired_clearly_better_than_C": paired_better,
        },
        "values": {
            "I-Q": diff_ci["I-Q"],
            "C-S": diff_ci["C-S"],
            "C-U": diff_ci["C-U"],
            "C-I": diff_ci["C-I"],
            "CP-C": diff_ci["CP-C"],
        },
        "verdict": verdict,
        "note": "Research criteria only. For the ISIC proxy pretrial this is not the DDI main result and not a clinical criterion.",
    }


def ci_contains_zero(ci) -> bool:
    return ci[0] <= 0.0 <= ci[1]


def format_pp(value: float | None, digits: int = 1) -> str:
    if value is None:
        return "NA"
    return f"{value:+.{digits}f}" if value != 0 else f"{0:.{digits}f}"
