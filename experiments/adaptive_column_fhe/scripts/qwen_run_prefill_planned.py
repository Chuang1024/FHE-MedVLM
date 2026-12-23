#!/usr/bin/env python3
"""Run the 1-layer Qwen decoder prefill under the Perseus planned runner."""
import os, sys, types, pickle, time
ROOT = "/root/medveil-a32"
os.environ.update(PF_LAYOUT="blocked", PF_GQA="1", PF_NCH="512", GELU_FOLD="1", PF_PAGED="0",
                  LLAMA_GQA="0", LINGSHU_CONFIG="/root/autodl-tmp/medveil-a32/models/Lingshu-32B/config.json",
                  PF_PCMM_CALIB_IN="/root/autodl-tmp/medveil-a32/decoder_shifts.json", PF_PCMM_MARGIN="2.0")
sys.path.insert(0, ROOT + "/repo/FHE-MedVLM"); sys.path.insert(0, ROOT + "/perseus/python")
import numpy as np
from perseus.impl import blocked as BL
from perseus.impl.layout import Dims
from perseus.impl.prefill import Chunks, evict_block_masks
from perseus.impl.pcmm import run as pcmm_run
from perseus.examples.llama.prefill import LlamaPrefill, glu_pair
from perseus.examples.llama.arch import Arch
from perseus.examples.llama.weights import SafetensorsStore
from perseus.examples.gpt2.prefill import _bias_blocks
from route_a.qwen25vl import decoder_onfly, spec, rope as qrope
import perseus.examples.llama.prefill as LP
import perseus.examples.llama.weights as LW
import perseus.examples.llama.config as LC
import perseus.examples.llama.hf as LH
import perseus.examples.llama.run_prefill as RP
import perseus.examples.llama.planned as PL

M = "/root/autodl-tmp/medveil-a32/models/Lingshu-32B"
REF = "/root/autodl-tmp/medveil-a32/decoder_ref"
store = SafetensorsStore(M)
cfgs = pickle.load(open(os.environ.get("QWEN_CFG", "/root/autodl-tmp/medveil-a32/decoder_configs_qwen_softmax_all.pkl"), "rb"))
rows = np.load(REF + "/decoder_rows.npy").astype(np.float64)
pos = np.load(REF + "/decoder_position_ids.npy").astype(np.int64)
class W:
    def __init__(self, *a, **k):
        self.store = store; self.dims = Dims(*spec.DECODER.dims_tuple); self.arch = Arch("qwen2_5_vl", head_dim=128, tied=False)
    def embedding(self, t): return rows[int(t)]
    def bos_kv(self, n): return None
    def dir(self): return None
def qwen_block(rt, Xs, P, cfgs, ch, rope, prefixes, B, kv=None, layer=0, paged=None, last=None, post=None, softcap=None, act_fn="silu"):
    ops, K = rt.ops, B.Kkv
    ln1, ln2, sm, act = cfgs
    skip = Xs
    Y = BL.norm_blocked(rt, Xs, ln1, ch, B, rms=True, max_period=512)
    Q, Kc, V = [], [], []
    for g, y in enumerate(Y):
        o = pcmm_run(rt, y, P["qkv"]); o = _bias_blocks(rt, o, P["qkv"], ch, g, B)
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
        os.environ["PF_PAGED"] = "0"
        super().__init__(inf, weights, cfgs, **kw); self.rope = qrope.MropeRope.from_prompt(pos, n_new=128)
    def pcmm_weights(self, b): return decoder_onfly.build_decoder_block(self.w.store, self.cfgs, b)
    def prefix_kv(self, b): return None
    def prefill(self, toks, on_block=None, on_kv=None):
        B = self.blocks; rows_ = np.stack([self.w.embedding(t) for t in toks]); ch = Chunks(len(rows_), B.t, base=1)
        Xs = BL.encode_blocked(self.rt, rows_, ch, B)
        for b in range(self.n_layers):
            t0 = time.time(); cap = self.enter_stage(b, 1)
            with self.rt.step(f"blk{b}"):
                Xs = LP.llama_prefill_block_blocked(self.rt, Xs, self.pcmm_weights(b), self.cfgs.block(b), ch, self.rope, None, B, layer=b)
            self.exit_stage(b, cap); evict_block_masks(self.rt)
            if on_block is not None: on_block(b, Xs, time.time() - t0)
        return Xs, ch, {}
LP.llama_prefill_block_blocked = qwen_block
LP.LlamaPrefill = QP
LW.SafetensorsStore = lambda name: store
LW.llama_dims = lambda cfg: Dims(*spec.DECODER.dims_tuple)
LW.LlamaWeights = W
LC.load_configs = lambda path: cfgs
LH.text_windows = lambda window, seq: [list(range(91))]
LH.NAME = "llama31_8b"
LH.oracle_logits = lambda *a, **k: None
RP.LlamaPlannedPrefill = PL.LlamaPlannedPrefill
if os.environ.get("QWEN_KEEP_GOING"):
    from perseus import _pc
    _orig_compile = _pc.Program.compile
    def _compile_keep(*a, **kw):
        kw["keep_going"] = True
        res = _orig_compile(*a, **kw)
        for lab, p in res.items():
            rep = getattr(p, "check", None)
            errs = getattr(rep, "errors", None) if rep is not None else None
            print(f"CHECK {lab} errors={len(errs) if errs is not None else '?'}", flush=True)
            if errs:
                open("/tmp/qwen_compile_errors.txt", "a").write(lab + "\n" + "\n".join(errs) + "\n")
                print("CHECK first", errs[:5], flush=True)
        return res
    _pc.Program.compile = _compile_keep

if __name__ == "__main__":
    plan = sys.argv[1]
    layers = sys.argv[2] if len(sys.argv) > 2 else "1"
    args = ["--plan", plan, "--tokens", "90", "--layers", layers,
            "--configs", ROOT + "/perseus/python/perseus/configs/model/approximation/llama31_8b_n32_cheb1e-5_kc256s/configs.json"]
    if os.environ.get("QWEN_COMPILE_ONLY", "") in ("1", "true"):
        args.append("--compile-only")
    RP.main(args + sys.argv[3:])

