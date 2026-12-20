#!/usr/bin/env python3
"""Validate the rational Remez branch in blocked RMSNorm on Perseus' numpy fake."""
import sys, math
from types import SimpleNamespace
from pathlib import Path
import numpy as np, torch
PKG = Path("/root/autodl-tmp/medveil-vitgpt2/perseus")
sys.path.insert(0, str(PKG / "python"))
from perseus.impl import blocked, config, fake, layout, prefill
from perseus.impl.ops import FheOps
from perseus.impl.rt import Rt
from perseus.calibrate.approximations.norm import fit_norm

DIMS = dict(N=4096, hid=256, dim=192, H=4, H_real=3, E=512, E_real=384)
D = layout.Dims.from_inf(fake.make_fake(complex_payload=True, **DIMS)[1])
# rt
fhe, inf = fake.make_fake(complex_payload=True, **DIMS)
fhe.slots = None
rt = Rt(FheOps(inf, fake.core, fhe.unit), D)
B = blocked.Blocks(rt.dims, nch=64)
T = 64
rng = np.random.default_rng(123)
rows = rng.standard_normal((T, D.dim)).astype(np.float64) * 2.0 + 0.3
ms = (rows * rows).mean(-1)
am = np.abs(rows).max(-1)
base = dict(center_target=12.0, inv_y_max=3.0, range_q_lo=0.0, range_q_hi=1.0,
            range_margin=0.15, z_max_safety=2.0, z_min_safety=1.0, remez_d_num=3, remez_d_den=1,
            gs_init_method="linear", gs_target_err=1e-3, chain_noise=0.0,
            gs_max_iters=18, gs_iters=18, gs_drift_margin=1.0, nr_iters=8,
            nr_max_iters=8, denom_floor_frac=1e-3, rescale_target_df=0.35,
            rescale_basin_safety=0.85, rescale_max_var_scaled=1e9,
            rescale_min_var_scaled=0.0, rescale_min_var_scaled_nl=0.0, pos_q_lo=0.0, pos_q_hi=1.0)
r = fit_norm(torch.from_numpy(ms).float(), "rmsnorm", 1e-6, float(am.max()), None,
             SimpleNamespace(**base), 0.0, 0.0)
cfg = config.NormCfg(method=r["method"], epsilon=1e-6, center_scale=r["center_scale"],
                     taylor_z0=0.0, nr_iters=r["nr_iters"], inv_out_scale=r["inv_out_scale"],
                     Ncoeffs=tuple(r["Ncoeffs"]), Dcoeffs=tuple(r["Dcoeffs"]),
                     lin_alpha=r["lin_alpha"], lin_beta=r["lin_beta"],
                     gs_lo=r["gs_lo"], gs_hi=r["gs_hi"], gs_iters=r["gs_iters"],
                     center_scale_sq=tuple(r.get("center_scale_sq") or ()),
                     precise_var_bts=bool(r.get("precise_var_bts", False)))
print("fit", {k: r[k] for k in ("method","center_scale","inv_out_scale","gs_iters","nr_iters")}, flush=True)
ch = prefill.Chunks(T, B.t)
X = blocked.encode_blocked(rt, rows, ch, B)
out = blocked.decrypt_blocked(rt, blocked.norm_blocked(rt, X, cfg, ch, B, rms=True), ch, B, D.dim)
exact = 2.0 * r["inv_out_scale"] * rows / np.sqrt(ms[:, None] + 1e-6)
d = out - exact
rel = np.linalg.norm(d) / np.linalg.norm(exact)
print("blocked rational RMSNorm vs exact: max_abs", float(np.abs(d).max()), "rel_l2", float(rel), flush=True)
print("OUT0", out[0, :5], "EXACT0", exact[0, :5], "ROWS0", rows[0, :5], flush=True)
print("OUT absmax", float(np.abs(out).max()), "EXACT absmax", float(np.abs(exact).max()), flush=True)
# also compare with c*x*inv formula using exact inv
c = r["center_scale"]; z = c*c*(ms+1e-6)
print("exact2", (c*rows[0,:5])*(r["inv_out_scale"]/np.sqrt(z[0])), flush=True)
# Chebyshev path on the same data for scaling comparison
from perseus.examples.llama.calibrate import fit_norm as fit_cheb
a = SimpleNamespace(center_target=12.0, norm_absmax_margin=1.25, inv_y_max=3.0,
                    norm_safety=2.0, norm_err=1e-5)
rc = fit_cheb(ms, am, 1e-6, a)
cfgc = config.NormCfg(method="remez", epsilon=1e-6, center_scale=rc["center_scale"],
                      taylor_z0=0.0, nr_iters=0, inv_out_scale=rc["inv_out_scale"],
                      Ncoeffs=(), Dcoeffs=(), lin_alpha=0.0, lin_beta=0.0, gs_lo=0.0, gs_hi=0.0, gs_iters=0,
                      cheb_coeffs=tuple(rc["cheb_coeffs"]), cheb_lo=rc["cheb_lo"], cheb_hi=rc["cheb_hi"],
                      cheb_nr_iters=rc["cheb_nr_iters"])
outc = blocked.decrypt_blocked(rt, blocked.norm_blocked(rt, X, cfgc, ch, B, rms=True), ch, B, D.dim)
exactc = rc["inv_out_scale"] * rows / np.sqrt(ms[:, None] + 1e-6)
print("CHEB out absmax", float(np.abs(outc).max()), "exact absmax", float(np.abs(exactc).max()),
      "ratio", float(np.abs(outc).max()/np.abs(exactc).max()), flush=True)
print("CHEB rel", float(np.linalg.norm(outc-exactc)/np.linalg.norm(exactc)), flush=True)
