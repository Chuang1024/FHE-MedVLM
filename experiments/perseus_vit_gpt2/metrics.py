"""Comparison metrics shared by the MedVeil-I2T reference, fake and encrypted paths.

All functions accept numpy arrays, torch tensors or nested lists; torch tensors are detached
and moved to CPU.  Differences are computed in float64 (exact for float32 inputs), so the
metrics are not distorted by cancellation in the comparison itself.

Conventions (also documented in results/):
  * ``max_abs``  = max |a - b|
  * ``rmse``     = sqrt(mean((a - b)^2))
  * ``rel_l2``   = ||a - b||_2 / ||b||_2   (flattened vector L2; b is the reference)
  * ``rel_linf`` = max|a - b| / max|b|
  * ``cosine``   = <a, b> / (||a||_2 ||b||_2); 1.0 for two zero vectors
  * ``non_finite_count`` = number of NaN/Inf entries (reference or candidate)
  * top1/top5    = argmax and top-5 indices of a logit vector / last axis of a logit matrix
  * argmax_margin = top1 logit minus top2 logit (>= 0)
  * first_divergence = first index where two token sequences differ (None if identical)
"""
from __future__ import annotations

import math
from typing import Any, Iterable, Sequence

import numpy as np

_EPS = 1e-300


def to_numpy(x: Any) -> np.ndarray:
    """numpy array (float64 for floating inputs, exact integers for integer inputs)."""
    if hasattr(x, "detach"):  # torch.Tensor
        x = x.detach().cpu().numpy()
    a = np.asarray(x)
    if a.dtype.kind == "f":
        return a.astype(np.float64)
    if a.dtype.kind in "iu":
        return a.astype(np.int64)
    return a.astype(np.float64)


def _flat(x: Any) -> np.ndarray:
    return to_numpy(x).reshape(-1)


def non_finite_count(x: Any) -> int:
    """Number of NaN / +-Inf entries."""
    a = to_numpy(x)
    if a.size == 0:
        return 0
    return int((~np.isfinite(a)).sum())


def _require_same_shape(a: np.ndarray, b: np.ndarray) -> None:
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: candidate {a.shape} vs reference {b.shape}")


def max_abs(candidate: Any, reference: Any) -> float:
    a, b = to_numpy(candidate), to_numpy(reference)
    _require_same_shape(a, b)
    if a.size == 0:
        return 0.0
    return float(np.max(np.abs(a - b)))


def rmse(candidate: Any, reference: Any) -> float:
    a, b = to_numpy(candidate), to_numpy(reference)
    _require_same_shape(a, b)
    if a.size == 0:
        return 0.0
    d = a - b
    return float(np.sqrt(np.mean(d * d)))


def rel_l2(candidate: Any, reference: Any) -> float:
    """||candidate - reference||_2 / ||reference||_2 over the flattened tensor.

    Returns 0.0 when both are zero and inf when the reference is zero but the difference is not.
    """
    a, b = _flat(candidate), _flat(reference)
    if a.shape != b.shape:
        raise ValueError(f"size mismatch: candidate {a.shape} vs reference {b.shape}")
    d = a - b
    dn = float(np.linalg.norm(d))
    bn = float(np.linalg.norm(b))
    if bn == 0.0:
        return 0.0 if dn == 0.0 else math.inf
    return dn / bn


def rel_linf(candidate: Any, reference: Any) -> float:
    """max|candidate - reference| / max|reference|."""
    a, b = to_numpy(candidate), to_numpy(reference)
    _require_same_shape(a, b)
    if a.size == 0:
        return 0.0
    dn = float(np.max(np.abs(a - b)))
    bn = float(np.max(np.abs(b)))
    if bn == 0.0:
        return 0.0 if dn == 0.0 else math.inf
    return dn / bn


def cosine(candidate: Any, reference: Any) -> float:
    a, b = _flat(candidate), _flat(reference)
    if a.shape != b.shape:
        raise ValueError(f"size mismatch: candidate {a.shape} vs reference {b.shape}")
    an, bn = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if an == 0.0 and bn == 0.0:
        return 1.0
    if an == 0.0 or bn == 0.0:
        return 0.0
    return float(np.dot(a, b) / (an * bn))


def compare(candidate: Any, reference: Any, *, name: str | None = None) -> dict:
    """All tensor metrics in one dict (plus shape and non-finite counts)."""
    a, b = to_numpy(candidate), to_numpy(reference)
    _require_same_shape(a, b)
    out = {
        "max_abs": max_abs(a, b),
        "rmse": rmse(a, b),
        "rel_l2": rel_l2(a, b),
        "rel_linf": rel_linf(a, b),
        "cosine": cosine(a, b),
        "non_finite_candidate": non_finite_count(a),
        "non_finite_reference": non_finite_count(b),
        "numel": int(a.size),
        "shape": list(a.shape),
    }
    if name is not None:
        out = {"name": name, **out}
    return out


# ── logits ──────────────────────────────────────────────────────────────────────────────────────────────────────────

def top1(logits: Any) -> np.ndarray:
    """Argmax over the last axis; shape = logits.shape[:-1]."""
    return np.argmax(to_numpy(logits), axis=-1)


def top5(logits: Any) -> np.ndarray:
    """Top-5 indices (descending logit) over the last axis; shape = logits.shape[:-1] + (5,)."""
    a = to_numpy(logits)
    k = min(5, a.shape[-1])
    idx = np.argsort(-a, axis=-1, kind="stable")[..., :k]
    return idx


def top5_overlap(candidate: Any, reference: Any) -> float:
    """Mean fraction of the reference top-5 that also appears in the candidate top-5 (logit vectors or rows)."""
    a, b = to_numpy(candidate), to_numpy(reference)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: candidate {a.shape} vs reference {b.shape}")
    if a.ndim == 1:
        a, b = a[None, :], b[None, :]
    ta, tb = top5(a), top5(b)
    ov = []
    for xa, xb in zip(ta, tb):
        ov.append(len(set(int(v) for v in xa) & set(int(v) for v in xb)) / float(len(xb)))
    return float(np.mean(ov)) if ov else 1.0


def argmax_margin(logits: Any) -> np.ndarray:
    """top1 logit minus top2 logit over the last axis; shape = logits.shape[:-1]."""
    a = to_numpy(logits)
    if a.shape[-1] < 2:
        raise ValueError("argmax_margin needs at least 2 logits")
    part = np.partition(a, -2, axis=-1)[..., -2:]
    hi = np.max(part, axis=-1)
    lo = np.min(part, axis=-1)
    return hi - lo


def first_divergence(reference_ids: Sequence[int] | Any, candidate_ids: Sequence[int] | Any) -> int | None:
    """First index where two token sequences differ; None when the common prefix matches."""
    a = [int(v) for v in np.asarray(reference_ids).reshape(-1)]
    b = [int(v) for v in np.asarray(candidate_ids).reshape(-1)]
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    if len(a) != len(b):
        return min(len(a), len(b))
    return None


def token_report(reference_ids: Sequence[int] | Any, candidate_ids: Sequence[int] | Any) -> dict:
    """Sequence agreement summary for greedy token lists."""
    a = [int(v) for v in np.asarray(reference_ids).reshape(-1)]
    b = [int(v) for v in np.asarray(candidate_ids).reshape(-1)]
    div = first_divergence(a, b)
    common = min(len(a), len(b)) if div is None else div
    return {
        "reference_ids": a,
        "candidate_ids": b,
        "reference_len": len(a),
        "candidate_len": len(b),
        "first_divergence": div,
        "common_prefix_len": common,
        "equal": div is None,
    }


def logits_report(reference_logits: Any, candidate_logits: Any, *,
                  reference_ids: Sequence[int] | None = None,
                  candidate_ids: Sequence[int] | None = None) -> dict:
    """Per-step and aggregate metrics for (steps, vocab) logits.

    Returns {"per_step": [...], "aggregate": {...}}.  ``aggregate`` averages the per-step
    rel_l2 / max_abs / margins and pools all elements for cosine and rel_linf.  When token
    lists are supplied, top1 agreement / first divergence are added.
    """
    r = to_numpy(reference_logits)
    c = to_numpy(candidate_logits)
    if r.ndim != 2 or c.ndim != 2:
        raise ValueError(f"logits must be 2-D (steps, vocab); got {r.shape} and {c.shape}")
    if r.shape != c.shape:
        raise ValueError(f"logits shape mismatch: {r.shape} vs {c.shape}")
    steps = r.shape[0]
    per_step = []
    for s in range(steps):
        t1r, t1c = top1(r[s]), top1(c[s])
        m = compare(c[s], r[s], name=f"step_{s:02d}")
        m.update({
            "top1_reference": int(t1r),
            "top1_candidate": int(t1c),
            "top1_agree": bool(t1r == t1c),
            "top5_overlap": top5_overlap(c[s], r[s]),
            "margin_reference": float(argmax_margin(r[s])),
            "margin_candidate": float(argmax_margin(c[s])),
        })
        per_step.append(m)
    pooled = compare(c, r, name="all_steps")
    agg = {
        "steps": steps,
        "vocab": int(r.shape[1]),
        "mean_rel_l2": float(np.mean([m["rel_l2"] for m in per_step])),
        "max_rel_l2": float(np.max([m["rel_l2"] for m in per_step])),
        "mean_max_abs": float(np.mean([m["max_abs"] for m in per_step])),
        "max_max_abs": float(np.max([m["max_abs"] for m in per_step])),
        "pooled_rel_l2": pooled["rel_l2"],
        "pooled_rel_linf": pooled["rel_linf"],
        "pooled_cosine": pooled["cosine"],
        "top1_agreement": float(np.mean([m["top1_agree"] for m in per_step])),
        "mean_top5_overlap": float(np.mean([m["top5_overlap"] for m in per_step])),
        "mean_margin_reference": float(np.mean([m["margin_reference"] for m in per_step])),
        "mean_margin_candidate": float(np.mean([m["margin_candidate"] for m in per_step])),
        "non_finite_candidate": int(pooled["non_finite_candidate"]),
        "non_finite_reference": int(pooled["non_finite_reference"]),
    }
    if reference_ids is not None and candidate_ids is not None:
        tr = token_report(reference_ids, candidate_ids)
        agg.update({
            "first_divergence": tr["first_divergence"],
            "common_prefix_len": tr["common_prefix_len"],
            "tokens_equal": tr["equal"],
        })
    return {"per_step": per_step, "aggregate": agg}
