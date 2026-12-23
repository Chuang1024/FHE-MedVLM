#!/usr/bin/env python3
"""Fit Qwen decoder layer-0 softmax config from captured attention probabilities."""
import pickle, sys
import numpy as np
ROOT = "/root/medveil-a32"
sys.path.insert(0, ROOT + "/repo/FHE-MedVLM"); sys.path.insert(0, ROOT + "/perseus/python")
from perseus.examples.llama.calibrate import fit_softmax_llama, softmax_knobs
from perseus.impl.config import parse_softmax
a = np.load("/root/autodl-tmp/medveil-a32/decoder_scores_layer0.npy")[0]  # (40, 91, 91) pre-softmax scores
T = a.shape[-1]
rows, row_q = [], []
for h in range(a.shape[0]):
    for q in range(T):
        row = np.asarray(a[h, q], dtype=np.float64).copy()
        row[q + 1:] = 0.0
        rows.append(row); row_q.append(q)
rows = np.asarray(rows, dtype=np.float64); row_q = np.asarray(row_q, dtype=np.int64)
print("rows", rows.shape, "T", T, flush=True)
knobs = softmax_knobs(); knobs.range_margin = 0.3; knobs.decode_window = None
sm = fit_softmax_llama(rows, row_q, T, knobs, safety=2.0, target=1e-5, kc_max=T)
print("softmax fitted: clip", sm["clip_lo"], sm["clip_hi"], "d1", sm["delta1"], "d2", sm["delta2"], flush=True)
cfg = parse_softmax(sm)
cfgs = pickle.load(open("/root/autodl-tmp/medveil-a32/decoder_configs_qwen.pkl", "rb"))
cfgs.softmax[0] = cfg
pickle.dump(cfgs, open("/root/autodl-tmp/medveil-a32/decoder_configs_qwen_softmax.pkl", "wb"))
print("wrote decoder_configs_qwen_softmax.pkl", flush=True)
