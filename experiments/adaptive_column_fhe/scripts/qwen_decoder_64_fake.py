#!/usr/bin/env python3
"""64-layer Qwen decoder fake alignment using rational norm + all-layer Qwen softmax configs."""
import os, time, sys
ROOT = "/root/medveil-a32"
os.environ.update(
    PF_LAYOUT="blocked", PF_GQA="1", PF_NCH="512", GELU_FOLD="1", PF_PAGED="0",
    LLAMA_GQA="0", LINGSHU_CONFIG="/root/autodl-tmp/medveil-a32/models/Lingshu-32B/config.json",
    PF_PCMM_CALIB_IN="/root/autodl-tmp/medveil-a32/decoder_shifts.json", PF_PCMM_MARGIN="2.0",
)
sys.path.insert(0, ROOT + "/repo/FHE-MedVLM"); sys.path.insert(0, ROOT + "/perseus/python")
import pickle
import numpy as np
from perseus.impl import fake, blocked as BL
from perseus.impl.layout import Dims
from perseus.impl.prefill import Chunks, evict_block_masks
from perseus.impl.pcmm import run as pcmm_run
from perseus.examples.llama.prefill import LlamaPrefill, glu_pair
from perseus.examples.llama.arch import Arch
from perseus.examples.llama.weights import SafetensorsStore
from perseus.examples.gpt2.prefill import _bias_blocks
from route_a.qwen25vl import decoder_onfly, spec, rope as qrope

M = "/root/autodl-tmp/medveil-a32/models/Lingshu-32B"
REF = "/root/autodl-tmp/medveil-a32/decoder_ref"
store = SafetensorsStore(M)
cfgs = pickle.load(open("/root/autodl-tmp/medveil-a32/decoder_configs_qwen_softmax_all.pkl", "rb"))
rows = np.load(REF + "/decoder_rows.npy").astype(np.float64)
pos = np.load(REF + "/decoder_position_ids.npy").astype(np.int64)
ref_pre = np.load("/root/autodl-tmp/medveil-a32/decoder_final_pre_norm_ref.npy").astype(np.float64)
ref_logits = np.load("/root/autodl-tmp/medveil-a32/decoder_final_ref.npy").astype(np.float64)

class W:
    def __init__(self):
        self.store = store; self.dims = Dims(*spec.DECODER.dims_tuple); self.arch = Arch("qwen2_5_vl", head_dim=128, tied=False)

def qwen_block(rt, Xs, P, cfgs, ch, rope, B, layer=0):
    ops, K = rt.ops, B.Kkv
    ln1, ln2, sm, act = cfgs
    skip = Xs
    Y = BL.norm_blocked(rt, Xs, ln1, ch, B, rms=True, max_period=512)
    Q, Kc, V = [], [], []
    for g, y in enumerate(Y):
        o = pcmm_run(rt, y, P["qkv"])
        o = _bias_blocks(rt, o, P["qkv"], ch, g, B)
        Kc.append(o[:K]); V.append(o[K:2 * K]); Q.append(o[2 * K:])
    O = BL.attention_blocked(rt, Q, Kc, V, sm, ch, B, rope=rope, prefixes=None, kv=None, layer=layer)
    A = [pcmm_run(rt, o, P["out"]) for o in O]
    Xs = [[ops.add(a, s) for a, s in zip(ra, rs)] for ra, rs in zip(A, skip)]
    skip = Xs
    Y = BL.norm_blocked(rt, Xs, ln2, ch, B, rms=True, max_period=512)
    out = []
    for y in Y:
        GU = pcmm_run(rt, y, P["gate_up"]); nb = len(GU) // 2
        H = [glu_pair(rt, g, u, act, dense=True, act="silu") for g, u in zip(GU[:nb], GU[nb:])]
        out.append(pcmm_run(rt, H, P["down"]))
    return [[ops.add(a, s) for a, s in zip(ra, rs)] for ra, rs in zip(out, skip)]

class QP(LlamaPrefill):
    def __init__(self, inf, weights, cfgs, **kw):
        super().__init__(inf, weights, cfgs, **kw)
        self.rope = qrope.MropeRope.from_prompt(pos, n_new=128)
    def pcmm_weights(self, b):
        return decoder_onfly.build_decoder_block(self.w.store, self.cfgs, b)
    def prefix_kv(self, b): return None
    def prefill_rows(self, rows):
        B = self.blocks
        ch = Chunks(len(rows), B.t, base=1)
        Xs = BL.encode_blocked(self.rt, rows, ch, B)
        for b in range(self.n_layers):
            t0 = time.time()
            cap = self.enter_stage(b, 1)
            with self.rt.step(f"blk{b}"):
                Xs = qwen_block(self.rt, Xs, self.pcmm_weights(b), self.cfgs.block(b), ch, self.rope, B, layer=b)
            self.exit_stage(b, cap); evict_block_masks(self.rt)
            hm = max(float(np.abs(ct.vec).max()) for grp in Xs for ct in grp)
            print(f"BLOCK {b} done {time.time()-t0:.1f}s hid_max {hm:.3g}", flush=True)
            if not np.isfinite(hm):
                print(f"STOP first nonfinite at block {b}", flush=True)
                break
        return self.hidden_rows(Xs, ch)

fhe, inf = fake.make_fake(N=spec.DECODER.N, hid=spec.DECODER.hid, dim=spec.DECODER.dim,
                          H=spec.DECODER.H, H_real=spec.DECODER.H_real, E=spec.DECODER.E,
                          E_real=spec.DECODER.E_real, complex_payload=True,
                          head_real=spec.DECODER.head_real,
                          rot_steps=list(range(-spec.DECODER.N + 1, spec.DECODER.N)))
model = QP(inf, W(), cfgs, core=fake.core, n_layers=int(os.environ.get("QWEN_NLAYERS", "64")))
t0 = time.time(); h = model.prefill_rows(rows)
print("64-layer fake done", round(time.time()-t0, 1), "s shape", h.shape, flush=True)
d = h - ref_pre
print("FINAL pre-norm: max_abs", float(np.abs(d).max()), "rel_l2", float(np.linalg.norm(d)/np.linalg.norm(ref_pre)),
      "ref_max", float(np.abs(ref_pre).max()), "perseus_max", float(np.abs(h).max()), flush=True)
# plaintext final norm + LM head (validation only; not FHE)
gamma = store.tensor("model.norm.weight").astype(np.float64)
lm = store.tensor("lm_head.weight").astype(np.float64)
hn = h / np.sqrt((h * h).mean(-1, keepdims=True) + 1e-6) * gamma
logits = hn @ lm.T
np.save("/root/autodl-tmp/medveil-a32/decoder_64_fake_hidden.npy", h)
np.save("/root/autodl-tmp/medveil-a32/decoder_64_fake_logits.npy", logits)
arg = int(np.argmax(logits[-1])); argref = int(np.argmax(ref_logits))
print("FINAL first token", arg, "ref", argref, "top5", np.argsort(logits[-1])[-5:][::-1].tolist(),
      "logit_l2_rel", float(np.linalg.norm(logits[-1]-ref_logits)/np.linalg.norm(ref_logits)), flush=True)
