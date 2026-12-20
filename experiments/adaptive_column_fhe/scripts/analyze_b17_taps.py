#!/usr/bin/env python3
"""Compare fake block16/17 hidden against reference, and reference block17 on fake16."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/root/autodl-tmp/medveil-vitgpt2/FHE-MedVLM")
sys.path.insert(0, "/root/autodl-tmp/medveil-vitgpt2/perseus/python")
from experiments.adaptive_column_fhe.vision_capture import LocalVisionWeights
from route_a.qwen25vl import vision_ref, positions, spec

RUN = Path("/root/autodl-tmp/medveil-qwen/runs/l18_taps")
G = RUN / "graphs" / "qwen_vis_l18_taps"
w = LocalVisionWeights(Path("/root/autodl-tmp/medveil-qwen/weights/visual_gpu"))
f16 = np.load(G / "hidden_b16.npy").astype(np.float64)
f17 = np.load(G / "hidden_b17.npy").astype(np.float64)
rows = vision_ref.synthetic_patch_rows(seed=0)
taps = {}
ref = vision_ref.vision_forward(rows, w, layers=18, merger=False, taps=taps)
r16 = taps["b16.out"]; r17 = taps["b17.out"]

def report(name, a, b):
    d = a - b
    print(f"{name}: max_abs={np.abs(d).max():.4g} rel_l2={np.linalg.norm(d)/np.linalg.norm(b):.4g} "
          f"|a|max={np.abs(a).max():.4g} |b|max={np.abs(b).max():.4g}", flush=True)

report("fake16 vs ref16", f16, r16)
report("fake17 vs ref17", f17, r17)
report("fake17 vs ref17(fake16)", f17, None) if False else None
v = spec.load_spec().vision
plan = positions.window_plan((1, v.scan[0], v.scan[1]), v.merge, v.patch, v.window)
cos, sin = vision_ref.vision_rope_angles(plan.coords, head_dim=v.head_dim, theta=v.rope_theta)
x = f16
n1 = vision_ref.rms_norm(x, w["visual.blocks.17.norm1.weight"])
a = vision_ref._attn(n1, w, 17, cos, sin, full=False, window=plan.patches_per_window)
x = x + a
n2 = vision_ref.rms_norm(x, w["visual.blocks.17.norm2.weight"])
x = x + vision_ref._mlp(n2, w, 17)
r17_on_fake16 = x
report("fake17 vs ref17(fake16)", f17, r17_on_fake16)
report("ref17(fake16) vs ref17(real16)", r17_on_fake16, r17)
report("fake16 vs ref16 (again)", f16, r16)
