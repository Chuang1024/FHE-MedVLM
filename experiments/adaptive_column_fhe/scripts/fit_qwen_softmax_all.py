#!/usr/bin/env python3
"""Fit Qwen decoder softmax configs for all 64 layers from captured pre-softmax score rows."""
import pickle, sys, time
import numpy as np
ROOT = "/root/medveil-a32"
sys.path.insert(0, ROOT + "/repo/FHE-MedVLM"); sys.path.insert(0, ROOT + "/perseus/python")
from perseus.examples.llama.calibrate import fit_softmax_llama, softmax_knobs
from perseus.impl.config import parse_softmax
rows = np.load("/root/autodl-tmp/medveil-a32/decoder_scores_rows.npy")
row_q = np.load("/root/autodl-tmp/medveil-a32/decoder_score_row_q.npy")
cfgs = pickle.load(open("/root/autodl-tmp/medveil-a32/decoder_configs_qwen.pkl", "rb"))
T = rows.shape[-1]
knobs = softmax_knobs(); knobs.range_margin = 0.3; knobs.decode_window = None
t0 = time.time()
for b in range(64):
    try:
        sm = fit_softmax_llama(rows[b], row_q, T, knobs, safety=2.0, target=1e-5, kc_max=T)
        cfgs.softmax[b] = parse_softmax(sm)
        print(f"[softmax] b{b:2d} clip [{sm['clip_lo']:.2f},{sm['clip_hi']:.2f}] d1={sm['delta1']} d2={sm['delta2']} ({time.time()-t0:.1f}s)", flush=True)
    except Exception as e:
        print(f"[softmax] b{b:2d} FAIL {type(e).__name__}: {str(e)[:120]} (keep placeholder)", flush=True)
pickle.dump(cfgs, open("/root/autodl-tmp/medveil-a32/decoder_configs_qwen_softmax_all.pkl", "wb"))
print("wrote decoder_configs_qwen_softmax_all.pkl in", round(time.time()-t0, 1), "s", flush=True)
