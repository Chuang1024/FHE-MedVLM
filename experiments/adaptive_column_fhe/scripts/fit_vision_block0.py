#!/usr/bin/env python3
"""Fit Qwen vision block-0 approximation configs (RMSNorm, SiLU, window softmax).

Calibration data: a capture directory from `vision_capture.py` (raw HF window-order
taps, roles calibration/validation/test).  Only the calibration split is used.
The output is a GPT-2-keyed configs.json accepted by `run_vision.py --configs`.

Example:
  python experiments/adaptive_column_fhe/scripts/fit_vision_block0.py \
      --capture runs/capture_block0_v1 --weights weights \
      --out plans/vision_block0_configs.json
"""
import argparse, json, sys, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.adaptive_column_fhe.vision_capture import LocalVisionWeights
from route_a.qwen25vl.positions import window_plan, vision_rope_angles
from route_a.qwen25vl.vision import placeholder_configs
from perseus.examples.llama.calibrate import fit_norm, fit_silu, fit_softmax_llama, softmax_knobs
from perseus.impl.config import load_configs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--capture", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--role", default="calibration")
    ap.add_argument("--rows", type=int, default=16384, help="score rows sampled for the softmax fit")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    d = np.load(Path(a.capture) / "block0.npz")
    roles = np.array([str(r) for r in d["image_roles"]])
    cal = roles == a.role
    x1 = d["norm1_in"][cal].astype(np.float64)
    x2 = d["norm2_in"][cal].astype(np.float64)
    n2o = d["norm2_out"][cal].astype(np.float64)
    qkv = d["qkv_out"][cal].astype(np.float64)
    print("cal images", int(cal.sum()), "shapes", x1.shape, x2.shape, qkv.shape, flush=True)

    t0 = time.time()
    args = SimpleNamespace(center_target=12.0, norm_absmax_margin=1.25, inv_y_max=3.0,
                           norm_safety=2.0, norm_err=1e-5)
    def fit_rms(x):
        return fit_norm((x * x).mean(-1).reshape(-1), np.abs(x).max(-1).reshape(-1), 1e-6, args)
    n1, n2 = fit_rms(x1), fit_rms(x2)
    print("norm fits", round(time.time() - t0, 1), "s", n1["fit_err"], n2["fit_err"], flush=True)

    t0 = time.time()
    wts = LocalVisionWeights(Path(a.weights))
    gate_pre = n2o.reshape(-1, n2o.shape[-1]) @ wts.get("visual.blocks.0.mlp.gate_proj.weight").T + \
               wts.get("visual.blocks.0.mlp.gate_proj.bias")
    silu = fit_silu(float(np.abs(gate_pre).max()), 1.5, 31, 27)
    print("silu fit", round(time.time() - t0, 1), "s err", silu["fit_err_max"], flush=True)

    t0 = time.time()
    plan = window_plan((1, 16, 16), 2, 14, 112)
    cos, sin = vision_rope_angles(plan.coords, head_dim=80, theta=10000.0)
    q = qkv[..., :1280].reshape(-1, 256, 16, 80)
    k = qkv[..., 1280:2560].reshape(-1, 256, 16, 80)
    def rope(x):
        rot = np.concatenate([-x[..., 40:], x[..., :40]], axis=-1)
        return x * cos[:, None, :] + rot * sin[:, None, :]
    q, k = rope(q), rope(k)
    rows = []
    for w in range(4):
        sl = slice(w * 64, (w + 1) * 64)
        qs = q[:, sl].transpose(0, 2, 1, 3)
        ks = k[:, sl].transpose(0, 2, 1, 3)
        rows.append((qs @ ks.transpose(0, 1, 3, 2) / np.sqrt(80.0)).reshape(-1, 64))
    rows = np.concatenate(rows, axis=0)
    rng = np.random.default_rng(a.seed)
    rows_fit = rows[rng.choice(len(rows), a.rows, replace=False)] if len(rows) > a.rows else rows
    knobs = softmax_knobs()
    knobs.range_margin = 0.3
    knobs.decode_window = None
    sm = fit_softmax_llama(rows_fit, np.full(len(rows_fit), 63, dtype=np.int64), 64, knobs,
                           safety=2.0, target=1e-5, kc_max=64)
    print("softmax fit", round(time.time() - t0, 1), "s clip", sm.get("clip_lo"), sm.get("clip_hi"),
          "d1/d2", sm.get("delta1"), sm.get("delta2"), flush=True)

    cfg = placeholder_configs(n_layers=1)
    cfg["norm"]["transformer.h.0.ln_1"] = n1
    cfg["norm"]["transformer.h.0.ln_2"] = n2
    cfg["softgelu"]["transformer.h.0.mlp.act"] = silu
    cfg["softmax"]["transformer.h.0.attn"] = sm
    cfg["meta"] = {"placeholder": False,
                   "source": f"fitted on {a.capture} role={a.role} ({int(cal.sum())} images)",
                   "note": "vision block0 configs only; merger ln_f/gelu remain placeholders"}
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(cfg, indent=1))
    loaded = load_configs(out)
    loaded.block(0)
    print("wrote", out, "parse ok", flush=True)


if __name__ == "__main__":
    main()
