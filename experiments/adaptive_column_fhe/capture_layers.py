"""Capture per-layer calibration statistics for the official Qwen vision tower.

Unlike `vision_capture.py` (block 0 taps), this collects only what the config
fitter needs for blocks 0..L-1:
- RMSNorm inputs (norm1_in, norm2_in);
- gate_proj outputs (for the SiLU xmax);
- sampled attention score rows (window T=64 or full-attention T=256).

Run in the Transformers 4.51.3 reference environment, e.g.:
  "$REF_PY" -m experiments.adaptive_column_fhe.capture_layers \
      --weights weights --out runs/capture_layers_v1 --layers 8
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from .vision_capture import LocalVisionWeights, SIDE, build_prompt, load_vision_tower, make_images

FULLATT = {7, 15, 23, 31}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--set", default="main", choices=["main", "holdout2"])
    ap.add_argument("--rows-per-image", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=20261218)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    import torch
    from PIL import Image
    from transformers import AutoProcessor
    from route_a.qwen25vl.positions import vision_rope_angles, window_plan

    out = Path(a.out)
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    weights_dir = Path(a.weights)
    meta_dir = weights_dir / "meta"
    manifest = json.loads((weights_dir / "manifest.json").read_text())
    os.environ.setdefault("LINGSHU_CONFIG", str(meta_dir / "config.json"))
    processor = AutoProcessor.from_pretrained(
        str(meta_dir), local_files_only=True, use_fast=False,
        min_pixels=SIDE * SIDE, max_pixels=SIDE * SIDE)
    prompt = build_prompt(processor)
    vision, cfg, used_names = load_vision_tower(weights_dir, a.layers)
    images = make_images(a.set)
    names = list(images)
    roles = [images[n][0] for n in names]

    plan = window_plan((1, 16, 16), 2, 14, 112)
    cos, sin = vision_rope_angles(plan.coords, head_dim=80, theta=10000.0)

    n1, n2, scores, gmax = {}, {}, {}, {}
    handles = []
    current = {"i": 0}

    def make_hooks(b):
        full = b in FULLATT
        T = 256 if full else 64
        rng = np.random.default_rng(a.seed + b)
        idxs = [rng.choice(4096, a.rows_per_image, replace=False) for _ in names]

        def hook_n1(mod, inp, out, b=b):
            n1.setdefault(b, {})[current["i"]] = inp[0].detach().float().cpu().numpy()
        def hook_n2(mod, inp, out, b=b):
            n2.setdefault(b, {})[current["i"]] = inp[0].detach().float().cpu().numpy()
        def hook_gate(mod, inp, out, b=b):
            gmax.setdefault(b, {})[current["i"]] = float(out.detach().float().abs().max().cpu())
        def hook_qkv(mod, inp, out, b=b, full=full, T=T):
            qkv = out.detach().float().cpu().numpy()  # (256,3840)
            q = qkv[:, :1280].reshape(256, 16, 80)
            k = qkv[:, 1280:2560].reshape(256, 16, 80)
            def rope(x):
                rot = np.concatenate([-x[..., 40:], x[..., :40]], axis=-1)
                return x * cos[:, None, :] + rot * sin[:, None, :]
            q, k = rope(q), rope(k)
            if full:
                sc = (q.transpose(1, 0, 2) @ k.transpose(1, 2, 0)) / np.sqrt(80.0)  # (16,256,256)
                rows = sc.reshape(-1, 256)
            else:
                parts = []
                for w in range(4):
                    qs = q[w * 64:(w + 1) * 64].transpose(1, 0, 2)
                    ks = k[w * 64:(w + 1) * 64].transpose(1, 0, 2)
                    parts.append((qs @ ks.transpose(0, 2, 1)) / np.sqrt(80.0))
                rows = np.stack(parts).reshape(-1, 64)
            scores.setdefault(b, {})[current["i"]] = rows[idxs[current["i"]]].astype(np.float32)
        return hook_n1, hook_n2, hook_gate, hook_qkv

    for b in range(a.layers):
        blk = vision.blocks[b]
        h1, h2, hg, hq = make_hooks(b)
        handles.append(blk.norm1.register_forward_hook(h1))
        handles.append(blk.norm2.register_forward_hook(h2))
        handles.append(blk.mlp.gate_proj.register_forward_hook(hg))
        handles.append(blk.attn.qkv.register_forward_hook(hq))

    t0 = time.time()
    for i, name in enumerate(names):
        current["i"] = i
        rgb = images[name][3]
        batch = processor(text=[prompt], images=[Image.fromarray(rgb)], return_tensors="pt")
        pv = batch["pixel_values"].to(device=a.device, dtype=torch.bfloat16)
        grid = batch["image_grid_thw"].to(device=a.device)
        with torch.no_grad():
            vision(pv, grid_thw=grid)
        if a.device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()
        print(f"[capture-layers] {i+1}/{len(names)} {name} {roles[i]}", flush=True)
    for h in handles:
        h.remove()

    arrays = {"image_names": np.array(names), "image_roles": np.array(roles)}
    for b in range(a.layers):
        arrays[f"norm1_in_{b}"] = np.stack([n1[b][i] for i in range(len(names))]).astype(np.float32)
        arrays[f"norm2_in_{b}"] = np.stack([n2[b][i] for i in range(len(names))]).astype(np.float32)
        arrays[f"gate_absmax_{b}"] = np.array([gmax[b][i] for i in range(len(names))], dtype=np.float32)
        arrays[f"scores_{b}"] = np.stack([scores[b][i] for i in range(len(names))]).astype(np.float32)
    np.savez_compressed(out / "layers.npz", **arrays)
    manifest_out = {
        "schema": "adaptive_column_fhe.vision_layers_capture.v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "revision": manifest.get("revision"), "image_set": a.set,
        "layers": a.layers, "rows_per_image": a.rows_per_image,
        "roles": {r: [n for n, x in zip(names, roles) if x == r] for r in ("calibration", "validation", "test")},
        "full_attention_blocks": sorted(FULLATT & set(range(a.layers))),
        "weights_sha256": {n: manifest["tensors"][n]["sha256"] for n in used_names},
        "arrays": {k: list(v.shape) for k, v in arrays.items()},
        "elapsed_s": time.time() - t0,
    }
    (out / "manifest.json").write_text(json.dumps(manifest_out, indent=1))
    print("[capture-layers] wrote", out, "elapsed", round(time.time() - t0, 1), "s", flush=True)


if __name__ == "__main__":
    main()
