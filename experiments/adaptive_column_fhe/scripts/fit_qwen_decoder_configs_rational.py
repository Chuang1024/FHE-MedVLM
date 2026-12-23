#!/usr/bin/env python3
"""Build Qwen decoder LlamaConfigs with rational RMSNorm fits (gs18/nr8) from captured HF stats."""
import pickle, sys, time
from types import SimpleNamespace
import numpy as np, torch
ROOT = "/root/medveil-a32"
sys.path.insert(0, ROOT + "/repo/FHE-MedVLM"); sys.path.insert(0, ROOT + "/perseus/python")
from perseus.calibrate.approximations.norm import fit_norm as fit_norm_rational
from perseus.examples.llama.config import load_configs, LlamaConfigs
from perseus.examples.llama.calibrate import fit_silu
from perseus.calibrate.thor_to_cheb import convert_site
from perseus.impl.config import NormCfg, parse_gelu
st = np.load("/root/autodl-tmp/medveil-a32/decoder_stats.npz")
base = load_configs(ROOT + "/perseus/python/perseus/configs/model/approximation/llama31_8b_n32_cheb1e-5_kc256s/configs.json")
d = dict(center_target=12.0, inv_y_max=3.0, range_q_lo=0.0, range_q_hi=1.0,
         pos_q_lo=0.0, pos_q_hi=1.0, pos_floor_band=False, range_margin=0.15,
         z_max_safety=2.0, z_min_safety=1.0, remez_d_num=3, remez_d_den=1,
         gs_init_method="linear", gs_target_err=1.0e-3, chain_noise=0.0,
         gs_max_iters=18, gs_iters=18, gs_drift_margin=1.0, nr_iters=8,
         nr_max_iters=8, denom_floor_frac=1.0e-3, rescale_target_df=0.35,
         rescale_basin_safety=0.85, rescale_max_var_scaled=1.0e9,
         rescale_min_var_scaled=0.0, rescale_min_var_scaled_nl=0.0)
a = SimpleNamespace(**d)
def fit(ms, am):
    ms = np.maximum(ms.astype(np.float64), 0.1)
    r = fit_norm_rational(torch.from_numpy(ms).float(), "rmsnorm", 1e-6, float(am.max()), None, a, 0.0, 0.0)
    return NormCfg(method="remez", epsilon=1e-6, center_scale=float(r["center_scale"]), taylor_z0=0.0,
                   nr_iters=int(r["nr_iters"]), inv_out_scale=float(r["inv_out_scale"]),
                   Ncoeffs=tuple(float(x) for x in r["Ncoeffs"]), Dcoeffs=tuple(float(x) for x in r["Dcoeffs"]),
                   lin_alpha=float(r["lin_alpha"]), lin_beta=float(r["lin_beta"]),
                   gs_lo=float(r["gs_lo"]), gs_hi=float(r["gs_hi"]), gs_iters=int(r["gs_iters"]))
norm = {k: v for k, v in base.norm.items() if k == "lnf"}
acts = []
t0 = time.time()
for b in range(64):
    norm[f"layers.{b}.ln1"] = fit(st["ln1_ms"][b], st["ln1_absmax"][b])
    norm[f"layers.{b}.ln2"] = fit(st["ln2_ms"][b], st["ln2_absmax"][b])
    s = fit_silu(float(st["gate_absmax"][b]), 1.5, 31, 27)
    convert_site(s, f"layers.{b}.mlp.act")
    acts.append(parse_gelu(s))
    if b % 8 == 0: print("norm+act", b, round(time.time()-t0, 1), "gmax", float(st["gate_absmax"][b]), "xmax", s["xmax"], flush=True)
norm["lnf"] = fit(st["lnf_ms"], st["lnf_absmax"])
cfgs = LlamaConfigs(model=dict(base.model, n_layers=64), norm=norm,
                    act=acts,
                    softmax=[base.softmax[b % 32] for b in range(64)],
                    cutmax=base.cutmax, softcaps=[])
p = "/root/autodl-tmp/medveil-a32/decoder_configs_qwen.pkl"
pickle.dump(cfgs, open(p, "wb"))
print("wrote", p, "in", round(time.time()-t0, 1), "s; rational norm entries", len(norm), flush=True)
print("b0 ln1", cfgs.block(0)[0], flush=True)
