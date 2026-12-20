#!/usr/bin/env python3
"""CPU-only reference for 32-block Lingshu vision + merger (prepares 32-block validation while GPU is down)."""
import sys, json, time, hashlib
from pathlib import Path
import numpy as np
ROOT = Path("/home/user/medveil_fhe/repo/FHE-MedVLM")
sys.path.insert(0, str(ROOT))
from experiments.adaptive_column_fhe.vision_capture import LocalVisionWeights
from route_a.qwen25vl import vision_ref

OUT = Path("/home/user/medveil_fhe/runs/ref32")
OUT.mkdir(parents=True, exist_ok=True)
w = LocalVisionWeights(Path("/home/user/medveil_fhe/weights/visual"))
rows = vision_ref.synthetic_patch_rows(seed=0)
taps = {}
t0 = time.time()
res = vision_ref.vision_forward(rows, w, layers=32, merger=True, taps=taps)
dt = time.time() - t0
np.save(OUT / "ref32_window.npy", res["window_order"])
np.save(OUT / "ref32_tokens_window.npy", res["tokens_window"])
np.save(OUT / "ref32_tokens_raster.npy", res["tokens_raster"])
for k in ("b16.out", "b17.out", "b23.out", "b24.out", "b31.out", "merger.out"):
    if k in taps:
        np.save(OUT / (k.replace(".", "_") + ".npy"), taps[k])
info = {"layers": 32, "wall_s": dt, "window_shape": list(res["window_order"].shape),
        "tokens_raster_shape": list(res["tokens_raster"].shape),
        "tokens_raster_sha256": hashlib.sha256(res["tokens_raster"].tobytes()).hexdigest(),
        "window_sha256": hashlib.sha256(res["window_order"].tobytes()).hexdigest(),
        "taps": sorted(taps)}
(OUT / "manifest.json").write_text(json.dumps(info, indent=1))
print(json.dumps(info, indent=1), flush=True)
