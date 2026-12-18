"""The vision-block-0 FFN as an ops-protocol circuit (GPU CKKS and NumPy mirror).

The same functions run on Perseus' eager FHE surface (``FheOps.from_session``)
and on ``NumpyOps`` (plaintext arrays with the same rotation semantics), which
is how the exact same operator schedule is unit-tested on CPU before any
ciphertext run.

Circuit summary (M=256 tokens, P=128 columns/package, b BSGS baby steps):
  1. RMSNorm: square each pack, reduce columns with ``rotate_and_sum`` strides
     M..P*M/2, sum input packs, evaluate the fitted Chebyshev rsqrt on the
     variance sum (scaled interval absorbs 1/1280 and eps), optional Newton,
     then multiply each X pack by r.
  2. Gate/Up: BSGS diagonal linear with shared baby rotations of the 10 Z
     packs.  Diagonal plaintexts are pre-rotated by -g*b*M on the host (free)
     so that rotating the accumulated products by +g*b*M gives D * R_r(X).
  3. SiLU * Up per hidden package: SiLU(x) = x*(1/2 + (x/R)*P((x/R)^2)) with a
     package-specific fitted Chebyshev P, followed by a ciphertext product.
  4. Down: hidden packages are processed in chunks of T; a chunk's Gate/Up/
     SiLU*Up are computed and immediately accumulated into all 10 Down output
     packs, so only T hidden packs and their baby rotations are resident.
  5. Bias bd and residual X are added once at the end.
"""
from __future__ import annotations

import math
import time
from collections import Counter

import numpy as np

from . import layout, spec

try:  # available in the Perseus checkout; only needed by the GPU path
    from perseus.impl.poly import eval_chebyshev
except Exception:  # pragma: no cover - local CPU-only imports still work
    eval_chebyshev = None


class CountingOps:
    """Thin counting wrapper over an ops protocol object (NumpyOps/FheOps)."""

    def __init__(self, base):
        self.base = base
        self.counts = Counter()

    def __getattr__(self, name):
        return getattr(self.base, name)

    @staticmethod
    def _scalar(v):
        return isinstance(v, (int, float, np.floating, np.integer))

    def add(self, a, b):
        self.counts["add"] += 1
        return self.base.add(a, b)

    def sub(self, a, b):
        self.counts["sub"] += 1
        return self.base.sub(a, b)

    def inplace_add(self, a, b):
        self.counts["add"] += 1
        return self.base.inplace_add(a, b)

    def copy(self, a):
        return self.base.copy(a)

    def negate(self, a):
        self.counts["ct_x_const"] += 1
        return self.base.negate(a)

    def mult(self, a, b):
        if self._scalar(b):
            self.counts["ct_x_scalar"] += 1
        else:
            self.counts["ct_x_ct"] += 1
        return self.base.mult(a, b)

    def square(self, a):
        self.counts["ct_x_ct"] += 1
        return self.base.square(a)

    def mult_pt(self, a, v, *args, **kwargs):
        self.counts["ct_x_pt"] += 1
        return self.base.mult_pt(a, v, *args, **kwargs)

    def add_pt(self, a, v, *args, **kwargs):
        self.counts["add_pt"] += 1
        return self.base.add_pt(a, v, *args, **kwargs)

    def mult_pt_sum(self, cts, vecs):
        self.counts["ct_x_pt"] += len(cts)
        return self.base.mult_pt_sum(cts, vecs)

    def mult_coeff_sum(self, cts, rows, *args, **kwargs):
        self.counts["ct_x_pt"] += len(cts)
        return self.base.mult_coeff_sum(cts, rows, *args, **kwargs)

    def rotate(self, a, k):
        if int(k) != 0:
            self.counts["rotations"] += 1
        return self.base.rotate(a, k)

    def rotate_and_sum(self, a, start, stop):
        start, stop = abs(int(start)), int(stop)
        if start < stop:
            self.counts["rotations"] += int(math.ceil(math.log2(stop / start)))
        return self.base.rotate_and_sum(a, start, stop)

    def mult_const(self, a, re, im):
        self.counts["ct_x_scalar"] += 1
        return self.base.mult_const(a, re, im)

    def realize(self, a):
        return self.base.realize(a)

    def decrypt_slots(self, a):
        return self.base.decrypt_slots(a)


# ---------------------------------------------------------------------------
# RMSNorm
# ---------------------------------------------------------------------------
def rmsnorm_packs(ops, x_packs, rms_plan, m: int = spec.M, p: int = spec.P,
                  collect=None):
    """RMSNorm with gamma NOT applied (folded into the Gate/Up weights).

    Returns (Z packs, r ciphertext).  The fitted rsqrt is evaluated on the sum
    of squares S = sum_{i,l,t} X^2; the interval [a,b] for z=S/1280+eps is
    mapped to [1280*(a-eps), 1280*(b-eps)], so the 1/1280 and +eps are absorbed
    into the Chebyshev affine map.
    """
    if eval_chebyshev is None:
        raise RuntimeError("perseus.impl.poly is required for the Chebyshev evaluation")
    eps = float(rms_plan["eps"])
    mean_features = int(rms_plan["mean_features"])
    a = (float(rms_plan["zmin"]) - eps) * mean_features
    b = (float(rms_plan["zmax"]) - eps) * mean_features
    squares = [ops.square(x) for x in x_packs]
    sums = [ops.rotate_and_sum(sq, m, p * m) for sq in squares]
    total = sums[0]
    for s in sums[1:]:
        total = ops.add(total, s)
    r = eval_chebyshev(ops, total, rms_plan["coeffs"], a, b)
    newton = int(rms_plan.get("newton", 0))
    if newton:
        # z_half = z/2 = S/(2*mean_features) + eps/2; then
        # r <- r*(1.5 - z_half*r^2) is the Newton step r(3 - z r^2)/2.
        z_half = ops.add(ops.mult(total, 1.0 / (2.0 * mean_features)), 0.5 * eps)
        for _ in range(newton):
            r2 = ops.square(r)
            u = ops.mult(z_half, r2)
            t = ops.add(ops.mult(u, -1.0), 1.5)
            r = ops.mult(r, t)
    z = [ops.mult(x, r) for x in x_packs]
    if collect is not None:
        collect["S"] = total
        collect["r"] = r
    return z, r


# ---------------------------------------------------------------------------
# BSGS diagonal linear
# ---------------------------------------------------------------------------
def diagonal_batch(w, o: int, input_indices, g: int, b: int, m: int = spec.M,
                   p: int = spec.P):
    """Pre-rotated diagonals for output pack o, giant g, all baby j and inputs.

    Returns shape (len(input_indices), b, m*p): entry [ii, j, l*m+t] equals
    R_{-g*b}(D[o, i, g*b+j])[l*m+t].  The pre-rotation is a plaintext
    permutation, so it costs nothing on the ciphertext side.
    """
    w = np.asarray(w, dtype=np.float64)
    idx = np.asarray(input_indices, dtype=np.int64)
    l = np.arange(p)
    rows = o * p + l                                  # (p,)
    r = g * b + np.arange(b)                          # (b,)
    cols = (l[None, :] + r[:, None]) % p              # (b, p)
    # w rows: (p,), w cols: (I, b, p)
    vals = w[rows[None, None, :], idx[:, None, None] * p + cols[None, :, :]]
    vals = np.repeat(vals, m, axis=-1)                # (I, b, S)
    shift = (g * b * m) % (m * p)
    if shift:
        vals = np.roll(vals, shift, axis=-1)          # R_{-g*b}
    return np.ascontiguousarray(vals)


def baby_rotations(ops, inputs, b: int = spec.B_DEFAULT, m: int = spec.M):
    """Cache R_j(X_i) for j=0..b-1; j=0 is the input itself."""
    out = []
    for x in inputs:
        row = [x]
        for j in range(1, b):
            row.append(ops.rotate(x, j * m))
        out.append(row)
    return out


def linear_output(ops, baby, w, bias, o: int, input_indices, b: int = spec.B_DEFAULT,
                  m: int = spec.M, p: int = spec.P):
    """One output pack of the BSGS diagonal linear (with optional bias)."""
    input_indices = list(input_indices)
    g_count = p // b
    acc = None
    for g in range(g_count):
        diag = diagonal_batch(w, o, input_indices, g, b, m, p)
        cts = []
        for ii in range(len(input_indices)):
            for j in range(b):
                cts.append(baby[ii][j])
        vecs = diag.reshape(len(cts), m * p)
        inner = ops.mult_pt_sum(cts, vecs)
        if g:
            inner = ops.rotate(inner, g * b * m)
        acc = inner if acc is None else ops.add(acc, inner)
    if bias is not None:
        acc = ops.add_pt(acc, layout.bias_vector(bias, o, m, p))
    return acc


# ---------------------------------------------------------------------------
# SiLU
# ---------------------------------------------------------------------------
def silu_pack(ops, ys, pack):
    """Scaled SiLU: input ``ys = x/R``; returns ``SiLU(x)/R``.

    SiLU(x)/R = ys*(1/2 + ys*P(ys^2)).  The 1/R is folded into the Gate/Up
    weights and the R^2 into the Down weights (see ``effective_weights``), so
    the circuit never multiplies by 1/R on ciphertext.
    """
    if len(pack["P"]) == 1:
        t = ops.mult(ys, float(pack["P"][0]))
    else:
        v = ops.square(ys)
        p = eval_chebyshev(ops, v, pack["P_cheb"], 0.0, 1.0)
        t = ops.mult(ys, p)
    s = ops.add(t, 0.5)
    return ops.mult(ys, s)


# ---------------------------------------------------------------------------
# Full FFN
# ---------------------------------------------------------------------------
def effective_weights(weights, order, radii):
    """Fold gamma and the per-package SiLU scale into the public weights.

    Gate/Up rows for hidden package k (radius R_k) are divided by R_k (rows
    and bias); Down columns for the package are multiplied by R_k^2.  With
    H_k = (SiLU(G_k)/R_k) * (U_k/R_k), the Down sum then reconstructs exactly
    the unscaled F; the SiLU polynomial never needs a ciphertext 1/R product.
    """
    order = np.asarray(order, dtype=np.int64)
    r = np.asarray(radii, dtype=np.float64)
    p = spec.P
    if r.ndim != 1 or np.asarray(weights["gate_w"]).shape[0] != r.size * p:
        raise ValueError(f"radii must have one entry per {p}-channel package, got {r.shape}")
    r_rows = np.repeat(r, p)[:, None]
    r_cols = np.repeat(r * r, p)[None, :]
    gamma = np.asarray(weights["norm2"], dtype=np.float64)
    wg = np.asarray(weights["gate_w"], dtype=np.float64)[order] * gamma[None, :] / r_rows
    wu = np.asarray(weights["up_w"], dtype=np.float64)[order] * gamma[None, :] / r_rows
    return {
        "gate_w": wg,
        "gate_b": np.asarray(weights["gate_b"], dtype=np.float64)[order] / r_rows[:, 0],
        "up_w": wu,
        "up_b": np.asarray(weights["up_b"], dtype=np.float64)[order] / r_rows[:, 0],
        "down_w": np.asarray(weights["down_w"], dtype=np.float64)[:, order] * r_cols,
        "down_b": np.asarray(weights["down_b"], dtype=np.float64),
    }


def ffn_circuit(ops, x_packs, weights, plan, b: int = spec.B_DEFAULT,
                m: int = spec.M, p: int = spec.P, T: int = spec.H_PACKS,
                collect: bool = False, timers: dict | None = None):
    """Run the complete block-0 FFN on encrypted packs.

    x_packs: list of I cts/arrays, slot l*M+t = X[t, i*P+l].
    Returns (Y packs, diagnostics dict).  T is the hidden-package chunk size
    for Down accumulation (T=27 caches all hidden packs; T=1 is the low-memory
    schedule).  ``timers`` accumulates wall time per stage when provided.
    """
    order = np.asarray(plan["order"], dtype=np.int64)
    radii = [float(p["R"]) for p in plan["packages"]]
    w = effective_weights(weights, order, radii)
    i_packs = spec.I_PACKS
    if len(x_packs) != i_packs:
        raise ValueError(f"expected {i_packs} input packs, got {len(x_packs)}")
    if T < 1 or T > spec.H_PACKS:
        raise ValueError("T must be in 1..27")
    tm = timers if timers is not None else {}
    for key in ("rmsnorm", "gate_up", "silu", "down", "finalize", "total"):
        tm.setdefault(key, 0.0)
    t_all = time.perf_counter()
    diag = {}
    if collect:
        diag.update({"Z": None, "G": [None] * spec.H_PACKS, "U": [None] * spec.H_PACKS,
                     "SiLU": [None] * spec.H_PACKS, "H": [None] * spec.H_PACKS})
    t0 = time.perf_counter()
    z, r = rmsnorm_packs(ops, x_packs, plan["rms"], m, p)
    a_z = baby_rotations(ops, z, b, m)
    tm["rmsnorm"] += time.perf_counter() - t0
    all_inputs = list(range(i_packs))
    acc_down = [None] * spec.O_PACKS
    for start in range(0, spec.H_PACKS, T):
        end = min(start + T, spec.H_PACKS)
        h_chunk = []
        t0 = time.perf_counter()
        gs, us = [], []
        for o in range(start, end):
            g = linear_output(ops, a_z, w["gate_w"], w["gate_b"], o, all_inputs, b, m, p)
            u = linear_output(ops, a_z, w["up_w"], w["up_b"], o, all_inputs, b, m, p)
            gs.append(g)
            us.append(u)
        tm["gate_up"] += time.perf_counter() - t0
        t0 = time.perf_counter()
        for idx, o in enumerate(range(start, end)):
            g, u = gs[idx], us[idx]
            s = silu_pack(ops, g, plan["packages"][o])
            h = ops.mult(s, u)
            h_chunk.append(h)
            if collect:
                diag["G"][o] = g
                diag["U"][o] = u
                diag["SiLU"][o] = s
                diag["H"][o] = h
        del gs, us
        tm["silu"] += time.perf_counter() - t0
        t0 = time.perf_counter()
        a_h = baby_rotations(ops, h_chunk, b, m)
        chunk_indices = list(range(start, end))
        for o2 in range(spec.O_PACKS):
            contrib = linear_output(ops, a_h, w["down_w"], None, o2, chunk_indices, b, m, p)
            acc_down[o2] = contrib if acc_down[o2] is None else ops.add(acc_down[o2], contrib)
        del a_h, h_chunk
        tm["down"] += time.perf_counter() - t0
    t0 = time.perf_counter()
    y_packs = []
    for o2 in range(spec.O_PACKS):
        y = ops.add_pt(acc_down[o2], layout.bias_vector(w["down_b"], o2, m, p))
        y = ops.add(y, x_packs[o2])
        y_packs.append(y)
    tm["finalize"] += time.perf_counter() - t0
    if collect:
        diag["Z"] = z
        diag["r"] = r
        diag["Y"] = y_packs
    tm["total"] += time.perf_counter() - t_all
    return y_packs, diag


# ---------------------------------------------------------------------------
# operation accounting (for the report; independent of wall-clock)
# ---------------------------------------------------------------------------
def operation_counts(plan, b: int = spec.B_DEFAULT, T: int = spec.H_PACKS,
                     m: int = spec.M, p: int = spec.P):
    """Deterministic op counts for the circuit (excluding Chebyshev internals
    which are counted from the executed wrapper when available)."""
    i_packs, h_packs, o_packs = spec.I_PACKS, spec.H_PACKS, spec.O_PACKS
    chunks = -(-h_packs // T)
    gate_up_mults = 2 * h_packs * i_packs * p
    down_mults = o_packs * h_packs * p
    baby_rot = i_packs * (b - 1) + h_packs * (b - 1)
    giant_rot = 2 * h_packs * (p // b - 1) + chunks * o_packs * (p // b - 1)
    rms_rot = i_packs * int(math.log2(p))
    # SiLU per package: 1 scalar mult (ys), 1 square (v), cheb P, 1 ct*ct, 1 ct*ct;
    # Chebyshev T-tree products are counted in the executed wrapper, not here.
    return {
        "linear_ct_x_pt": gate_up_mults + down_mults,
        "linear_mults": gate_up_mults + down_mults,
        "linear_rotations": baby_rot + giant_rot,
        "rmsnorm_rotations": rms_rot,
        "down_chunks": chunks,
        "packages": h_packs,
        "silu_packages": h_packs,
        "degrees": [int(d) for d in plan["degree"]],
    }
