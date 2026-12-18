"""Fit RMSNorm/SiLU approximation plans on public calibration activations.

This module is pure NumPy and is used both offline (planning) and by the
plaintext mirror of the CKKS circuit.  A plan is fully public and fixed before
the encrypted test run:

  * RMSNorm: Chebyshev polynomial for z^-1/2 on the calibration variance
    interval, optionally followed by fixed Newton rounds;
  * SiLU: per-hidden-package polynomials on the calibration Gate range, after
    an optional hidden-channel permutation that groups similar channel ranges;
    degree selection uses only the validation split and reports F and Y errors.

The approximation form is the one in the task book::

    SiLU(x) ~= x/2 + Q(x^2),   Q(u) = u * R(u)

For numerical conditioning inside CKKS we scale x by R (the package's interval
radius) and fit ``P(v)`` on ``v = (x/R)^2 in [0, 1]``::

    SiLU(x) ~= x * (1/2 + (x/R) * P((x/R)^2))

so all Horner coefficients are O(1).  Total polynomial degree is 2k when P has
degree k-1.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass

import numpy as np


# ---------------------------------------------------------------------------
# RMSNorm rsqrt on a positive interval
# ---------------------------------------------------------------------------
def cheb_fit_rsqrt(zmin: float, zmax: float, degree: int):
    """Chebyshev coefficients (c0 unhalved) for z^-1/2 on [zmin, zmax]."""
    from numpy.polynomial import chebyshev as cheb
    mid, half = 0.5 * (zmin + zmax), 0.5 * (zmax - zmin)
    c = cheb.chebinterpolate(lambda y: 1.0 / np.sqrt(mid + half * y), int(degree))
    return [float(v) for v in c]


def cheb_eval(coeffs, z, zmin: float, zmax: float):
    from numpy.polynomial import chebyshev as cheb
    z = np.asarray(z, dtype=np.float64)
    y = (2.0 * z - (zmin + zmax)) / (zmax - zmin)
    return cheb.chebval(y, coeffs)


def rsqrt_relative_error(z, coeffs, zmin, zmax):
    z = np.asarray(z, dtype=np.float64)
    got = cheb_eval(coeffs, z, zmin, zmax)
    want = 1.0 / np.sqrt(z)
    return float(np.max(np.abs(got - want) / want))


# ---------------------------------------------------------------------------
# SiLU even polynomial on a package
# ---------------------------------------------------------------------------
def _silu_exact(x):
    x = np.asarray(x, dtype=np.float64)
    return x / (1.0 + np.exp(-np.clip(x, -80.0, 80.0)))


def silu_target_p(v, r: float):
    """P(v) in SiLU(x) ~= x*(1/2 + (x/R)*P((x/R)^2)), v=(x/R)^2."""
    v = np.asarray(v, dtype=np.float64)
    y = np.sqrt(v)                      # x/R >= 0
    x = r * y
    out = np.empty_like(v)
    small = v < 1e-8
    y_s = y[small]
    # (SiLU(R y)/(R y) - 1/2)/y = R/4 - R^3 y^2/48 + ... with y^2 = v
    out[small] = r / 4.0 - (r ** 3) * v[small] / 48.0 + (r ** 5) * v[small] ** 2 / 480.0
    yb = y[~small]
    xb = x[~small]
    out[~small] = (_silu_exact(xb) / (r * yb) - 0.5) / yb
    return out


def fit_silu_package(gate_values, degree: int, margin: float = 1.0, r: float | None = None):
    """Fit P(v) for total SiLU degree ``degree`` (even, 2,4,6,8,...).

    ``gate_values``: calibration Gate activations of this package (any shape).
    Returns dict with R, degree, v coefficients in power basis (ascending v).
    """
    if degree < 2 or degree % 2:
        raise ValueError("SiLU total degree must be an even integer >= 2")
    vals = np.abs(np.asarray(gate_values, dtype=np.float64).ravel())
    if r is None:
        r = float(vals.max()) * float(margin)
    r = max(float(r), 1e-6)
    m = degree // 2 - 1                 # P degree in v
    # Chebyshev nodes on [0, 1] (first kind), least-squares on a dense grid is
    # more stable for this smooth target.
    from numpy.polynomial import chebyshev as cheb
    grid = 0.5 * (1.0 + np.cos(np.pi * (np.arange(400) + 0.5) / 400))  # (0,1)
    target = silu_target_p(grid, r)
    # Chebyshev fit on v mapped to [-1,1]; convert to power basis in v.
    t = 2.0 * grid - 1.0
    c = cheb.chebfit(t, target, m)
    power_t = cheb.cheb2poly(c)          # polynomial in t
    # substitute t = 2v - 1 -> power in v
    poly = np.polynomial.polynomial.Polynomial(power_t)(np.polynomial.polynomial.Polynomial([-1.0, 2.0]))
    coeffs = [float(x) for x in poly.coef]
    # Chebyshev coefficients on t = 2v - 1; eval_chebyshev(P, v, P_cheb, 0, 1)
    # evaluates exactly this series (c0 unhalved).
    cheb_coeffs = [float(x) for x in c]
    return {"R": r, "degree": int(degree), "P": coeffs,
            "P_cheb": cheb_coeffs, "P_cheb_interval": [0.0, 1.0],
            "gate_absmax_cal": float(vals.max())}


def eval_silu_package(x, pack):
    """Evaluate x*(1/2 + (x/R)*P((x/R)^2)) elementwise."""
    r = float(pack["R"])
    y = np.asarray(x, dtype=np.float64) / r
    v = y * y
    if "P_cheb" in pack:
        from numpy.polynomial import chebyshev as cheb
        p = cheb.chebval(2.0 * v - 1.0, pack["P_cheb"])
    else:
        p = 0.0
        for c in reversed(pack["P"]):
            p = p * v + c
    return np.asarray(x, dtype=np.float64) * (0.5 + y * p)


def eval_silu_packages(x, packs, p_width: int):
    x = np.asarray(x, dtype=np.float64)
    if x.shape[-1] != len(packs) * p_width:
        raise ValueError(f"last axis {x.shape[-1]} != {len(packs)} * {p_width}")
    out = np.empty_like(x)
    for k, pack in enumerate(packs):
        out[..., k * p_width:(k + 1) * p_width] = eval_silu_package(
            x[..., k * p_width:(k + 1) * p_width], pack)
    return out


def eval_ffn_with_packages(x, weights, order, packs, p_width: int,
                           eps: float = 1e-6, rms_plan=None):
    """Exact mirror of the encrypted FFN with fitted approximations."""
    from . import layout
    g = layout.ffn_weights(weights, order)
    x = np.asarray(x, dtype=np.float64)
    var = np.mean(x * x, axis=-1, keepdims=True)
    if rms_plan is None:
        r = 1.0 / np.sqrt(var + eps)
    else:
        z = var + eps
        r = cheb_eval(rms_plan["coeffs"], z, rms_plan["zmin"], rms_plan["zmax"])
        for _ in range(int(rms_plan.get("newton", 0))):
            r = r * (3.0 - z * r * r) / 2.0
    z = x * r * g["norm2"]
    gate = z @ g["gate_w"].T + g["gate_b"]
    up = z @ g["up_w"].T + g["up_b"]
    s = eval_silu_packages(gate, packs, p_width)
    f = (s * up) @ g["down_w"].T + g["down_b"]
    return {"Z": z, "G": gate, "U": up, "S": s, "F": f, "Y": x + f}
