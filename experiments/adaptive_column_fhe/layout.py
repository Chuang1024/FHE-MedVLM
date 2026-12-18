"""Column-packed layouts, BSGS diagonal linear algebra and exact FFN reference.

The layout is the one described in the task book:
  * M = 256 tokens (visual patches), S = 32768 real slots, P = S / M = 128
    columns per ciphertext;
  * pack i holds features i*P .. i*P+P-1; feature l of token t sits in slot
    l*M + t;
  * R_k rotates left by k*M slots (Perseus ``rotate(x, k*M)`` = ``np.roll(x,
    -k*M)``), so ``R_r(X_i)[l*M+t] = X[t, i*P + (l+r) mod P]``;
  * with D[o,i,r,l] = W[o*P+l, i*P + (l+r) mod P] repeated over the M rows,
    ``Y_o = sum_{i,r} D[o,i,r] * R_r(X_i)``.

BSGS with baby count b | P writes r = g*b + j, caches R_j(X_i) for j < b and
uses one rotation by g*b*M per giant step; only rotations of the ciphertext
are counted (the plaintext diagonals can be pre-permuted on the host).

Everything here is NumPy simulation of the CKKS circuit; the actual Perseus
evaluation lives in ``ffn_ckks.py``.
"""
from __future__ import annotations

import math

import numpy as np

from . import spec


# ---------------------------------------------------------------------------
# packing
# ---------------------------------------------------------------------------
def pack_columns(x, m: int = spec.M, p: int = spec.P):
    """(T=M, C) matrix -> list of I ciphertext slot vectors.

    Slot ``l*M + t`` holds ``x[t, i*P + l]``.  Columns past C are zero padded;
    the returned metadata records the padding and the valid-column mask.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] != m:
        raise ValueError(f"pack_columns expects ({m}, C), got {x.shape}")
    t, c = x.shape
    packs = -(-c // p)
    cpad = packs * p
    xp = np.zeros((t, cpad), dtype=np.float64)
    xp[:, :c] = x
    grid = xp.reshape(t, packs, p).transpose(1, 2, 0)  # (I, P, M)
    vectors = np.ascontiguousarray(grid.reshape(packs, p * m))
    return vectors, {"m": m, "p": p, "c": c, "packs": packs,
                     "padding_columns": cpad - c, "packed_columns": cpad}


def unpack_columns(vectors, m: int = spec.M, p: int = spec.P, c: int | None = None):
    """Inverse of ``pack_columns``; trailing padding columns are dropped."""
    v = np.asarray(vectors, dtype=np.float64)
    if v.ndim != 2 or v.shape[1] != m * p:
        raise ValueError(f"unpack_columns expects (I, {m * p}), got {v.shape}")
    packs = v.shape[0]
    out = v.reshape(packs, p, m).transpose(2, 0, 1).reshape(m, packs * p)
    return out[:, :c] if c is not None else out


def pack_mask(c: int, m: int = spec.M, p: int = spec.P):
    """Boolean slot mask of valid (non-padding) columns; used by diagnostics."""
    _, meta = pack_columns(np.zeros((m, c)), m, p)
    mask = np.zeros(meta["packs"] * p, dtype=bool)
    mask[:c] = True
    return np.repeat(mask.reshape(meta["packs"], p), m, axis=1).reshape(-1)


def pack_weight(w, p: int = spec.P):
    """Pad a (C_out, C_in) weight matrix and bias to whole output/input packs."""
    w = np.asarray(w, dtype=np.float64)
    if w.ndim != 2:
        raise ValueError("weight must be 2-D")
    co, ci = w.shape
    co_p, ci_p = -(-co // p) * p, -(-ci // p) * p
    wp = np.zeros((co_p, ci_p), dtype=np.float64)
    wp[:co, :ci] = w
    return wp, {"c_out": co, "c_in": ci, "out_packs": co_p // p,
                "in_packs": ci_p // p, "out_padding": co_p - co,
                "in_padding": ci_p - ci}


# ---------------------------------------------------------------------------
# diagonals and rotation helpers
# ---------------------------------------------------------------------------
def rotate_left(x, k: int):
    """Perseus ``rotate(x, k)``: slot s gets old slot (s+k) mod S."""
    return np.roll(np.asarray(x), -int(k))


def diagonal_vector(wp, o: int, i: int, r: int, m: int = spec.M,
                    p: int = spec.P) -> np.ndarray:
    """D[o,i,r] for a weight padded to whole packs.

    ``D[l*M + t] = wp[o*P + l, i*P + (l+r) mod P]`` for every t in 0..M-1.
    This is the diagonal of the (o,i) block that pairs column l with input
    column (l+r) mod P; no padding column contributes because the packed input
    has zeros there.
    """
    wp = np.asarray(wp, dtype=np.float64)
    l = np.arange(p)
    cols = (l + int(r)) % p
    vals = wp[o * p + l, i * p + cols]
    return np.repeat(vals, m)


def diagonal_block(wp, o: int, i: int, r: int, m: int = spec.M, p: int = spec.P):
    """All P diagonals for an (o,i) block: shape (P, S).  Use only in tests."""
    return np.stack([diagonal_vector(wp, o, i, r, m, p) for r in range(p)])


def bias_vector(b, o: int, m: int = spec.M, p: int = spec.P, out_channels=None):
    """Bias pack: ``b[o*P+l]`` repeated over the M token rows."""
    b = np.asarray(b, dtype=np.float64)
    vals = b[o * p:(o + 1) * p]
    if vals.size < p:
        vals = np.concatenate([vals, np.zeros(p - vals.size)])
    return np.repeat(vals, m)


def bsgs_schedule(p: int = spec.P, b: int = spec.B_DEFAULT, m: int = spec.M):
    """Baby/giant offsets and the required positive rotation steps (in slots)."""
    b = int(b)
    if b < 1 or p % b:
        raise ValueError(f"baby count b={b} must divide P={p}")
    baby = list(range(b))
    giant = list(range(p // b))
    steps = sorted({j * m for j in baby if j} | {g * b * m for g in giant if g})
    return {"p": p, "b": b, "m": m, "baby": baby, "giant": giant,
            "baby_slots": [j * m for j in baby],
            "giant_slots": [g * b * m for g in giant],
            "rotation_steps": steps,
            "rotations": (b - 1) + (p // b - 1)}


# ---------------------------------------------------------------------------
# linear kernels
# ---------------------------------------------------------------------------
def simulate_direct(inputs, w, bias, m: int = spec.M, p: int = spec.P):
    """Reference diagonal linear: sum_{i,r} D[o,i,r] * R_r(X_i)."""
    wp, meta = pack_weight(w, p)
    out_packs = meta["out_packs"]
    cts = [np.asarray(v, dtype=np.float64) for v in inputs]
    if len(cts) != meta["in_packs"]:
        raise ValueError(f"expected {meta['in_packs']} input packs, got {len(cts)}")
    outs = []
    for o in range(out_packs):
        y = np.zeros(m * p, dtype=np.float64)
        for i in range(meta["in_packs"]):
            for r in range(p):
                y += diagonal_vector(wp, o, i, r, m, p) * rotate_left(cts[i], r * m)
        if bias is not None and o * p < len(bias):
            y += bias_vector(bias, o, m, p)
        outs.append(y)
    return outs, {"mults": out_packs * meta["in_packs"] * p, "rotations": 0,
                  "diagonals": out_packs * meta["in_packs"] * p}


def simulate_bsgs(inputs, w, bias, m: int = spec.M, p: int = spec.P,
                  b: int = spec.B_DEFAULT, out_packs: int | None = None,
                  in_packs: int | None = None, progress=None):
    """NumPy mirror of the CKKS BSGS circuit, with honest operation counts.

    Returns (outputs, counters).  ``out_packs``/``in_packs`` restrict the
    computation (for partial diagnostics) but count only the executed part.
    """
    wp, meta = pack_weight(w, p)
    total_out = meta["out_packs"]
    total_in = meta["in_packs"]
    o_count = total_out if out_packs is None else int(out_packs)
    i_count = total_in if in_packs is None else int(in_packs)
    cts = [np.asarray(v, dtype=np.float64) for v in inputs]
    if len(cts) != total_in:
        raise ValueError(f"expected {total_in} input packs, got {len(cts)}")
    sched = bsgs_schedule(p, b, m)
    # baby rotations, cached once per input pack
    baby = [[rotate_left(cts[i], j * m) for j in sched["baby"]] for i in range(i_count)]
    rotations = i_count * (b - 1)
    mults = 0
    outs = []
    for o in range(o_count):
        acc = None
        for g in sched["giant"]:
            inner = None
            for i in range(i_count):
                for j in sched["baby"]:
                    r = g * b + j
                    # R_{-g*b}(D) on the plaintext (host permutation, free);
                    # rotating the product afterwards then gives D * R_r(X).
                    d = rotate_left(diagonal_vector(wp, o, i, r, m, p), -g * b * m)
                    term = d * baby[i][j]
                    inner = term if inner is None else inner + term
                    mults += 1
            if g:
                inner = rotate_left(inner, g * b * m)
                rotations += 1
            acc = inner if acc is None else acc + inner
        if bias is not None and o * p < len(bias):
            acc = acc + bias_vector(bias, o, m, p)
        outs.append(acc)
        if progress:
            progress(o + 1, o_count)
    return outs, {"mults": mults, "rotations": rotations,
                  "diagonals": mults, "baby_rotations": i_count * (b - 1),
                  "giant_rotations": o_count * (p // b - 1),
                  "baby_cache_vectors": i_count * b,
                  "output_packs": o_count, "input_packs": i_count}


def simulate_pure_column(x, w, bias, m: int = spec.M):
    """Zero-rotation column kernel: each feature i is encrypted alone.

    ``C_i`` holds ``X[:, i]`` in slots 0..M-1.  Output column j is
    ``sum_i W[j, i] C_i + b_j``; one plaintext product per (i, j), no rotation.
    """
    x = np.asarray(x, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    if x.shape[0] != m:
        raise ValueError(f"pure column expects {m} rows, got {x.shape}")
    cols = [x[:, i] for i in range(x.shape[1])]
    outs = []
    for j in range(w.shape[0]):
        y = np.zeros(m, dtype=np.float64)
        for i, c in enumerate(cols):
            y += w[j, i] * c
        if bias is not None:
            y += bias[j]
        outs.append(y)
    return np.stack(outs, axis=1), {"mults": w.shape[0] * w.shape[1],
                                    "rotations": 0,
                                    "ciphertexts_in": x.shape[1],
                                    "ciphertexts_out": w.shape[0]}


# ---------------------------------------------------------------------------
# exact function and permutation
# ---------------------------------------------------------------------------
def rmsnorm(x, gamma, eps: float = spec.EPS):
    x = np.asarray(x, dtype=np.float64)
    gamma = np.asarray(gamma, dtype=np.float64)
    var = np.mean(x * x, axis=-1, keepdims=True)
    return x / np.sqrt(var + eps) * gamma


def silu(x):
    x = np.asarray(x, dtype=np.float64)
    return x / (1.0 + np.exp(-np.clip(x, -80.0, 80.0)))


def ffn_weights(weights, hidden_order=None):
    """Return float64 FFN matrices, optionally under a hidden permutation.

    ``hidden_order`` is an index array: the reordered hidden channel k is the
    original channel ``hidden_order[k]``.  Gate/Up rows are permuted and Down
    columns are permuted, so the exact function is unchanged; down bias stays.
    """
    g = {k: np.asarray(weights[k], dtype=np.float64) for k in
         ("norm2", "gate_w", "gate_b", "up_w", "up_b", "down_w", "down_b")}
    if hidden_order is not None:
        order = np.asarray(hidden_order, dtype=np.int64)
        g["gate_w"] = g["gate_w"][order]
        g["gate_b"] = g["gate_b"][order]
        g["up_w"] = g["up_w"][order]
        g["up_b"] = g["up_b"][order]
        g["down_w"] = g["down_w"][:, order]
    return g


def ffn_exact(x, weights, order=None, eps: float = spec.EPS, act=None):
    """Exact FFN ``Y = X + ((SiLU(G) * U) @ Wd^T + bd)`` in float64.

    ``act`` may replace SiLU with a callable on the (possibly permuted) Gate
    activations; the default is exact SiLU.  Returns a dict with Z, G, U, F, Y.
    """
    x = np.asarray(x, dtype=np.float64)
    g = ffn_weights(weights, order)
    z = rmsnorm(x, g["norm2"], eps)
    gate = z @ g["gate_w"].T + g["gate_b"]
    up = z @ g["up_w"].T + g["up_b"]
    s = silu(gate) if act is None else np.asarray(act(gate), dtype=np.float64)
    f = (s * up) @ g["down_w"].T + g["down_b"]
    return {"Z": z, "G": gate, "U": up, "S": s, "F": f, "Y": x + f,
            "weights": g}


def error_metrics(actual, target):
    """Relative L2, max absolute, RMSE, non-finite and out-of-range counts."""
    a = np.asarray(actual, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    if a.shape != t.shape:
        raise ValueError(f"shape mismatch {a.shape} vs {t.shape}")
    diff = a - t
    finite = np.isfinite(a).all()
    rng = float(np.max(np.abs(t))) if t.size else 0.0
    return {
        "rel_l2": float(np.linalg.norm(diff) / max(np.linalg.norm(t), 1e-30)),
        "max_abs": float(np.max(np.abs(diff))) if diff.size else 0.0,
        "rmse": float(np.sqrt(np.mean(diff * diff))) if diff.size else 0.0,
        "max_abs_target": rng,
        "nonfinite": int((~np.isfinite(a)).sum()),
        "out_of_range": int((np.abs(a) > max(1.0, 2.0 * rng)).sum()),
        "all_finite": bool(finite),
    }
