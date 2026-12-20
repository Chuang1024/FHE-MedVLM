#!/usr/bin/env python3
"""Correct error metrics: log 'rel' = max_abs/ref_max; compute actual L2 for 16-block real CKKS."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/root/autodl-tmp/medveil-vitgpt2/FHE-MedVLM")
sys.path.insert(0, "/root/autodl-tmp/medveil-vitgpt2/perseus/python")
from experiments.adaptive_column_fhe.vision_capture import LocalVisionWeights
from route_a.qwen25vl import vision_ref
w = LocalVisionWeights(Path("/root/autodl-tmp/medveil-qwen/weights/visual_gpu"))
rows = vision_ref.synthetic_patch_rows(seed=0)
ref = vision_ref.vision_forward(rows, w, layers=16, merger=False)["window_order"]
h = np.load("/root/autodl-tmp/medveil-qwen/runs/l16/l16_planned_hidden.npy").astype(np.float64)
d = h - ref
print("16-block real CKKS: max_abs", float(np.abs(d).max()), "max/refmax", float(np.abs(d).max()/np.abs(ref).max()),
      "rel_l2", float(np.linalg.norm(d)/np.linalg.norm(ref)), "ref_max", float(np.abs(ref).max()), flush=True)
for name, refh in (("fake16", None),):
    pass
# fake16 from taps vs ref16
G = Path("/root/autodl-tmp/medveil-qwen/runs/l18_taps/graphs/qwen_vis_l18_taps")
f16 = np.load(G / "hidden_b16.npy").astype(np.float64)
# ref16 from taps
taps = {}
vision_ref.vision_forward(rows, w, layers=18, merger=False, taps=taps)
r16 = taps["b16.out"]
d = f16 - r16
print("fake16 vs ref16: max_abs", float(np.abs(d).max()), "max/refmax", float(np.abs(d).max()/np.abs(r16).max()),
      "rel_l2", float(np.linalg.norm(d)/np.linalg.norm(r16)), flush=True)
