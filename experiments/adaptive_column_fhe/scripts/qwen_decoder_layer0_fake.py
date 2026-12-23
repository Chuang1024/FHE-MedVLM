#!/usr/bin/env python3
"""Prototype: one Qwen decoder layer through Perseus fake runtime (real weights, biases, GQA, mRoPE)."""
import os, time, sys
ROOT = "/root/medveil-a32"
os.environ.update(
    PF_LAYOUT="blocked", PF_GQA="1", PF_NCH="512", GELU_FOLD="1", PF_PAGED="0",
    LLAMA_GQA="0", LINGSHU_CONFIG="/root/autodl-tmp/medveil-a32/models/Lingshu-32B/config.json",
    PF_PCMM_CALIB_IN="/root/autodl-tmp/medveil-a32/decoder_shifts.json", PF_PCMM_MARGIN="2.0",
)
sys.path.insert(0, ROOT + "/repo/FHE-MedVLM")
sys.path.insert(0, ROOT + "/perseus/python")
import numpy as np
from perseus.impl import fake, blocked as BL
from perseus.impl.layout import Dims
from perseus.impl.prefill import Chunks, evict_block_masks
from perseus.impl.pcmm import run as pcmm_run
from perseus.examples.llama.prefill import LlamaPrefill
from perseus.examples.llama.arch import Arch
from perseus.examples.llama.config import load_configs, LlamaConfigs
from perseus.examples.llama.weights import SafetensorsStore
from perseus.examples.gpt2.prefill import _bias_blocks
from perseus.examples.llama.prefill import glu_pair
from route_a.qwen25vl import decoder_onfly, spec, rope as qrope

M = "/root/autodl-tmp/medveil-a32/models/Lingshu-32B"
REF = "/root/autodl-tmp/medveil-a32/decoder_ref"
store = SafetensorsStore(M)
base = load_configs(ROOT + "/perseus/python/perseus/configs/model/approximation/llama31_8b_n32_cheb1e-5_kc256s/configs.json")
import pickle
_cfgp = "/root/autodl-tmp/medveil-a32/decoder_configs_qwen_softmax.pkl"
if not os.path.exists(_cfgp):
    _cfgp = "/root/autodl-tmp/medveil-a32/decoder_configs_qwen.pkl"
if os.path.exists(_cfgp):
    cfgs = pickle.load(open(_cfgp, "rb"))
    print("loaded Qwen decoder configs", _cfgp, flush=True)
else:
    norm = {k: v for k, v in base.norm.items() if k == "lnf"}
    for b in range(64):
        for site in ("ln1", "ln2"):
            norm[f"layers.{b}.{site}"] = base.norm[f"layers.{b % 32}.{site}"]
    cfgs = LlamaConfigs(model=dict(base.model, n_layers=64), norm=norm,
                        act=[base.act[b % 32] for b in range(64)],
                        softmax=[base.softmax[b % 32] for b in range(64)],
                        cutmax=base.cutmax, softcaps=[])

rows = np.load(REF + "/decoder_rows.npy").astype(np.float64)
pos = np.load(REF + "/decoder_position_ids.npy").astype(np.int64)
ref = np.load(REF + "/decoder_layer0_ref.npy").astype(np.float64)
print("rows", rows.shape, "pos", pos.shape, "ref", ref.shape, flush=True)

class W:
    def __init__(self):
        self.store = store
        self.dims = Dims(*spec.DECODER.dims_tuple)
        self.arch = Arch("qwen2_5_vl", head_dim=128, tied=False)

def qwen_block(rt, Xs, P, cfgs, ch, rope, B, layer=0):
    ops, K = rt.ops, B.Kkv
    ln1, ln2, sm, act = cfgs
    skip = Xs
    Y = BL.norm_blocked(rt, Xs, ln1, ch, B, rms=True, max_period=512)
    print("DBG norm1", float(np.abs(Y[0][0].vec).max()), flush=True)
    Q, Kc, V = [], [], []
    for g, y in enumerate(Y):
        o = pcmm_run(rt, y, P["qkv"])
        print("DBG qkv", g, float(np.abs(o[0].vec).max()), flush=True)
        o = _bias_blocks(rt, o, P["qkv"], ch, g, B)
        print("DBG qkv_bias", g, float(np.abs(o[0].vec).max()), flush=True)
        Kc.append(o[:K]); V.append(o[K:2 * K]); Q.append(o[2 * K:])
    O = BL.attention_blocked(rt, Q, Kc, V, sm, ch, B, rope=rope, prefixes=None, kv=None, layer=layer)
    print("DBG attn", float(np.abs(O[0][0].vec).max()), flush=True)
    A = [pcmm_run(rt, o, P["out"]) for o in O]
    print("DBG out", float(np.abs(A[0][0].vec).max()), flush=True)
    Xs = [[ops.add(a, s) for a, s in zip(ra, rs)] for ra, rs in zip(A, skip)]
    skip = Xs
    Y = BL.norm_blocked(rt, Xs, ln2, ch, B, rms=True, max_period=512)
    print("DBG norm2", float(np.abs(Y[0][0].vec).max()), flush=True)
    out = []
    for y in Y:
        GU = pcmm_run(rt, y, P["gate_up"])
        nb = len(GU) // 2
        H = [glu_pair(rt, g, u, act, dense=True, act="silu") for g, u in zip(GU[:nb], GU[nb:])]
        out.append(pcmm_run(rt, H, P["down"]))
    print("DBG down", float(np.abs(out[0][0].vec).max()), flush=True)
    return [[ops.add(a, s) for a, s in zip(ra, rs)] for ra, rs in zip(out, skip)]

class QP(LlamaPrefill):
    def __init__(self, inf, weights, cfgs, **kw):
        super().__init__(inf, weights, cfgs, **kw)
        self.rope = qrope.MropeRope.from_prompt(pos, n_new=128)
    def pcmm_weights(self, b):
        return decoder_onfly.build_decoder_block(self.w.store, self.cfgs, b)
    def prefix_kv(self, b):
        return None
    def prefill_rows(self, rows):
        B = self.blocks
        ch = Chunks(len(rows), B.t, base=1)
        Xs = BL.encode_blocked(self.rt, rows, ch, B)
        for b in range(self.n_layers):
            cap = self.enter_stage(b, 1)
            with self.rt.step(f"blk{b}"):
                Xs = qwen_block(self.rt, Xs, self.pcmm_weights(b), self.cfgs.block(b), ch, self.rope, B, layer=b)
            self.exit_stage(b, cap)
            evict_block_masks(self.rt)
        return self.hidden_rows(Xs, ch)

fhe, inf = fake.make_fake(N=spec.DECODER.N, hid=spec.DECODER.hid, dim=spec.DECODER.dim,
                          H=spec.DECODER.H, H_real=spec.DECODER.H_real, E=spec.DECODER.E,
                          E_real=spec.DECODER.E_real, complex_payload=True,
                          head_real=spec.DECODER.head_real,
                          rot_steps=list(range(-spec.DECODER.N + 1, spec.DECODER.N)))
model = QP(inf, W(), cfgs, core=fake.core, n_layers=1)
t0 = time.time()
h = model.prefill_rows(rows)
print("Perseus 1-layer fake done", round(time.time()-t0, 1), "s shape", h.shape, flush=True)
d = h - ref
print("layer0 fake: max_abs", float(np.abs(d).max()), "rel_l2", float(np.linalg.norm(d)/np.linalg.norm(ref)),
      "ref_max", float(np.abs(ref).max()), "perseus_max", float(np.abs(h).max()), flush=True)
