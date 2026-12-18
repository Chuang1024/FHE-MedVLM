"""Perseus adapter for the Qwen2.5-VL vision tower (server-side; imports Perseus).

Minimal, CPU-fake-first scaffold:

* stem (folded Conv3d -> PCMM) + vision blocks on the blocked prefill layout;
* **window blocks** run as four T=64 bidirectional `prefill_attention` calls and
  are re-joined into the 4-chunk layout (no Perseus patch needed; the production
  `Chunks.window` patch is described in the design doc and can replace
  `_window_attention` later);
* **fullatt blocks** (7/15/23/31) call `blocked.attention_blocked` on the
  T=256 bidirectional `Chunks`;
* RMSNorm via `blocked.norm_blocked(rms=True)` (gamma folded into the linears);
* SwiGLU via `PcmmLinear` gate_up + `llama/prefill.glu_pair` + `gelu` (GELU_FOLD:
  the gate projection carries 1/xmax);
* biases via `gpt2/prefill._bias_blocks` (ViT convention: qkv/up/down x2, out x1
  in the PCMM path);
* optional pooled PCMM staging in `QwenVisionPlannedPrefill` (`vision_planned.py`;
  same mechanism as `sana/planned.py:472-492`: `PC_PCMM_WEIGHTS_PER_PROGRAM=1` ->
  upload each stage's linears before it runs, evict the rest).

Not implemented yet (see design 搂5): the Perseus merger stage and the image-row
handoff to the decoder.  `vision_ref.py` has the exact merger/raster reference
and `mapping.vision_merger_matrices` + `handoff.image_scatter_plan` give the
mapping/plan; wiring them into this model is the next step once blocks match.

Status: written against the audited Perseus APIs; **only syntax-checked locally**
(no compiled `perseus._pc` on the Windows workstation).  The CPU-fake recording
is the first thing to run on the server; expect a small iteration on rotation
keys / mask shapes.
"""
from __future__ import annotations

import copy
import json
import os
import time

import numpy as np

from perseus.impl.driver import ImplModel

from . import mapping, positions, vision_ref
from .mapping import VISION_BIAS_FACTORS, VISION_SCALES
from .rope import TableRope, vision_table_from_plan
from .spec import VISION, load_spec

NCH = 512
NORM_PERIOD = 256
# runtime switches for the first structural capture: no CCMM, no attention packing
# (the window fallback's T=64 single-chunk calls are not what ViT's packed switches
# were tuned for), GELU_FOLD matches `vision_block_matrices`' 1/xmax gate fold.
VISION_RUNTIME = {
    "PF_LAYOUT": "blocked", "PF_LINEAR": "pcmm", "PF_NCH": str(NCH),
    "GELU_FOLD": "1", "LN_CHEB": "1",
    "SM_DEN_RECIP": "1", "SM_GS_FIRST": "1", "SM_FOLD": "1", "SM_PERIODIC": "0",
    "SM_CHEB_GS": "0", "CHEB_BSGS": "0", "LADDER_RADIX_BITS": "3",
    "IMPL_DEAD_OPS": "0", "IMPL_SCOPED_NAMES": "0",
    "FIDESLIB_BTS_SHIFT": "1", "FIDESLIB_BTS_REAL": "1", "FIDESLIB_BTS_SPARSE_B": "1",
    "FIDESLIB_ROT_KEY_BAND": "32", "SPARSE_BTS_SLOTS": "256,1", "SPARSE_LEVEL_BUDGET": "3,3",
}


def vision_dims():
    """Perseus Dims for the padded vision tower: N=32768, hid=2048, dim=1280,
    H=16, H_real=16, E=4096, E_real=3456, head_real=80."""
    from perseus.impl.layout import Dims
    g = VISION
    return Dims(g.N, g.hid, g.dim, g.H, g.H_real, g.E, g.E_real, head_real=g.head_real)


def vision_blocks():
    from perseus.impl.blocked import Blocks
    return Blocks(vision_dims(), NCH, 1)


def vision_rot_steps(dims=None):
    """Rotation keys the fake/capture needs: prefill + PCMM + blocked + 2D RoPE N/2."""
    from perseus.impl import fakecap
    from perseus.impl.blocked import Blocks, blocked_rot_steps
    from perseus.impl.layout import ladder_radix_bits, ladder_radix_steps
    from perseus.impl.pcmm import rot_steps as pcmm_rot_steps
    from perseus.impl.prefill import diag_rot_steps, prefill_rot_steps
    d = dims or vision_dims()
    bits = ladder_radix_bits()
    rot = set(prefill_rot_steps(d)) | set(diag_rot_steps(d)) | set(pcmm_rot_steps())
    rot |= set(blocked_rot_steps(Blocks(d, NCH, 1), bits))
    rot |= {int(d.N // 2)}                       # 2D RoPE's rotate(x, N/2)
    rot |= set(fakecap.GPT2_BAND)                # sparse-route band (harmless superset)
    if bits >= 2:
        rot |= set(ladder_radix_steps(d, bits))
    return sorted(int(s) % d.N for s in rot if int(s) % d.N)


# 鈹€鈹€ configs: fitted (real) or cloned placeholders 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€

def load_vision_configs(path=None):
    """GPT-2-keyed vision configs (`impl.config.load_configs`)."""
    from perseus.impl.config import load_configs
    if path is None:
        raise ValueError("vision configs path required")
    return load_configs(path)


def placeholder_configs(n_layers: int = 32) -> dict:
    """PLACEHOLDER configs for structural capture: coefficients/ranges cloned from
    the shipped Llama-3.1-8B prefill config (RMSNorm + silu) and ViT's exact-erf
    GELU (merger).  They are NOT fitted on Qwen vision activations: values and
    accuracy are meaningless; only the op stream/levels are useful."""
    from perseus._paths import resolve
    lj = json.loads(open(resolve("configs/model/approximation/llama31_8b_n32_cheb1e-5_kc256s/configs.json")).read())
    vj = json.loads(open(resolve("configs/model/approximation/vit_base_224/configs.json")).read())
    norm_t = copy.deepcopy(lj["norm"]["layers.0.ln1"])
    norm_t["kind"] = "rmsnorm"
    lnf_t = copy.deepcopy(lj["norm"]["lnf"])
    silu_t = copy.deepcopy(lj["silu"]["layers.0.mlp.act"])
    sm_t = copy.deepcopy(lj["softmax"]["layers.0.attn"])
    for k in ("ref_keys", "ref_window", "key_lanes", "pair_heads", "exp_mask_fold", "gs_num", "gs_num_refresh",
              "gs_num_first", "cap_fold", "kc_max", "den_bands", "calib_T", "decode_window", "bidirectional"):
        sm_t.pop(k, None)
    gelu_t = copy.deepcopy(vj["softgelu"]["transformer.h.0.mlp.act"])
    cfg = {
        "model": {"n_layers": int(n_layers), "n_embd": 1280, "n_head": 16, "n_inner": 3456},
        "norm": {}, "softmax": {}, "softgelu": {},
        "meta": {"placeholder": True, "source": "llama31_8b_n32_cheb1e-5_kc256s norm/silu/softmax + "
                                                  "vit_base_224 gelu",
                 "note": "PLACEHOLDER: cloned from Llama/ViT, NOT calibrated on Qwen vision activations; "
                         "structural capture only; no accuracy claim"},
    }
    for b in range(n_layers):
        cfg["norm"][f"transformer.h.{b}.ln_1"] = copy.deepcopy(norm_t)
        cfg["norm"][f"transformer.h.{b}.ln_2"] = copy.deepcopy(norm_t)
        cfg["softmax"][f"transformer.h.{b}.attn"] = copy.deepcopy(sm_t)
        cfg["softgelu"][f"transformer.h.{b}.mlp.act"] = copy.deepcopy(silu_t)
    cfg["norm"]["transformer.ln_f"] = lnf_t                       # merger ln_q (unused until merger stage)
    cfg["softgelu"]["transformer.merger.act"] = gelu_t            # merger exact-erf GELU
    return cfg


def write_placeholder_configs(path, n_layers: int = 32) -> str:
    cfg = placeholder_configs(n_layers)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(cfg, f)
    return path


# 鈹€鈹€ PCMM weights 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€

def _store_get(store, name):
    if hasattr(store, "get"):
        return store.get(name)
    return store.tensor(name)


def build_stem(store):
    """Folded Conv3d patch embed as a PCMM linear: rows = patch dims (588 real of
    1536, blocked layout), cols = hidden (1280 real of 1536)."""
    from perseus.impl.pcmm import PcmmLinear, band_shift
    W = vision_ref.vision_patch_matrix(_store_get(store, "visual.patch_embed.proj.weight")).T   # (588,1280)
    Wp = np.zeros((1536, 1536))
    Wp[: W.shape[0], : W.shape[1]] = W
    return PcmmLinear.encode(Wp, VISION.t, 1.0, None, shift=band_shift("emb"), name="emb")


def build_block_weights(store, cfgs, b, *, scales=None, bias_factors=None):
    from perseus.impl.pcmm import PcmmLinear, band_shift
    ln1, ln2, _sm, act = cfgs.block(b)
    p = f"visual.blocks.{b}."
    t = lambda n: _store_get(store, p + n)
    res = mapping.vision_block_matrices(
        t("attn.qkv.weight"), t("attn.qkv.bias"),
        t("attn.proj.weight"), t("attn.proj.bias"),
        t("mlp.gate_proj.weight"), t("mlp.gate_proj.bias"),
        t("mlp.up_proj.weight"), t("mlp.up_proj.bias"),
        t("mlp.down_proj.weight"), t("mlp.down_proj.bias"),
        t("norm1.weight"), t("norm2.weight"),
        descale1=ln1.descale, descale2=ln2.descale, act_xmax=act.xmax,
        scales=scales or VISION_SCALES, bias_factors=bias_factors or VISION_BIAS_FACTORS)
    enc = lambda name, W, sc, bias: PcmmLinear.encode(
        W, VISION.t, sc, bias, shift=band_shift(f"b{b}.{name}"), name=f"b{b}.{name}")
    return {
        "qkv": enc("qkv", res["qkv_w"], res["scales"]["qkv"], res["qkv_b"]),
        "out": enc("out", res["out_w"], res["scales"]["out"], res["out_b"]),
        "gate_up": enc("gate_up", res["gate_up_w"], res["scales"]["gate_up"], res["gate_up_b"]),
        "down": enc("down", res["down_w"], res["scales"]["down"], res["down_b"]),
    }


# 鈹€鈹€ the model 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€

class QwenVisionPrefill(ImplModel):
    """Vision tower on `perseus.impl.driver.ImplModel` (stem + blocks; window fallback).

    No GPT-2/Llama store assumptions: the weight store is any object with
    `.get(name)` (SyntheticVisionWeights / SafetensorsVisionWeights / a wrapper
    around Perseus's SafetensorsStore).  A real ImplModel subclass so the
    recorder's `model.core = Core()` hook (driver.Recorder:474) captures our
    stages.
    """

    def __init__(self, inf, store, cfgs, *, core=None, n_layers=None, profile=False, window_mode="fallback",
                 blocks_obj=None, rope=None):
        super().__init__(inf, core=core, profile=profile, dims=vision_dims())
        self.store, self.cfgs = store, cfgs
        self.n_layers = int(n_layers if n_layers is not None else cfgs.model.n_layers)
        self.window_mode = window_mode
        if window_mode == "patch":
            raise NotImplementedError("window_mode='patch' needs the Chunks.window patch; use 'fallback'")
        self.plan = positions.window_plan((1, 16, 16))
        self.rope = rope or TableRope.vision(self.plan)
        self.blocks_obj = blocks_obj or vision_blocks()
        self._bw, self._stem = {}, None

    # ImplModel API the model needs
    @property
    def blocks(self):
        return self.blocks_obj

    def start(self):
        pass

    def pcmm_weights(self, b):
        if b not in self._bw:
            self._bw[b] = build_block_weights(self.store, self.cfgs, b)
        return self._bw[b]

    def embed_weights(self):
        if self._stem is None:
            self._stem = build_stem(self.store)
        return self._stem

    def extra_linears(self):
        return [self.embed_weights()]

    # 鈹€鈹€ stem / attention / block 鈹€鈹€
    @staticmethod
    def _lane_rotate_blocked(rt, x, e, nch=NCH, t=VISION.t):
        """Lane i <- lane (i-e) mod t in every channel row of the blocked layout
        (prefill.lane_rotate with the blocked t=64 instead of Dims.t)."""
        from perseus.impl.layout import lanes_mask
        e = int(e) % t
        if e == 0:
            return x
        ops = rt.ops
        N = VISION.N
        hi = rt.mult_mask(ops.rotate(x, -e), ("blk.lane.hi", e),
                          lambda: lanes_mask(N, nch, t, [1.0 if i >= e else 0.0 for i in range(t)]))
        lo = rt.mult_mask(ops.rotate(x, t - e), ("blk.lane.lo", e),
                          lambda: lanes_mask(N, nch, t, [1.0 if i < e else 0.0 for i in range(t)]))
        return ops.add(hi, lo)

    def _axis(self, X, half):
        """One chunk of a blocked pair ciphertext: half 0 = Re (value 1x), half 1 = Im."""
        ops = self.rt.ops
        if half == 0:
            return ops.mult(ops.add(X, ops.conjugate(X)), 0.5)
        return ops.mult(ops.mult_i(ops.sub(ops.conjugate(X), X)), 0.5)

    def _window_attention(self, Q, K, V, sm, ch):
        """Window attention = four independent T=64 bidirectional calls (one per chunk).

        Q/K/V: [pair][head-block] (2 pairs x 4 blocks).  Each chunk c is a 64-token
        sequence (Chunks(64,64,bidir=True,keys=64,base=64c)) so the 2D RoPE table is
        indexed by its 256-row window-order positions.  Outputs join back to the pairs.
        """
        from perseus.impl.blocked import sub_rt
        from perseus.impl.prefill import Chunks, join, prefill_attention
        ops, B = self.rt.ops, self.blocks_obj
        n_pairs, n_hb = len(Q), len(Q[0])
        assert (n_pairs, n_hb) == (2, 4), (n_pairs, n_hb)
        # split each pair into its two chunk axes: chunk 2g from Re, 2g+1 from Im
        Qc, Kc, Vc = [[] for _ in range(4)], [[] for _ in range(4)], [[] for _ in range(4)]
        for g in range(n_pairs):
            for h in (0, 1):
                c = 2 * g + h
                Qc[c] = [self._axis(x, h) for x in Q[g]]
                Kc[c] = [self._axis(x, h) for x in K[g]]
                Vc[c] = [self._axis(x, h) for x in V[g]]
        O = [[None] * n_hb for _ in range(n_pairs)]
        for c in range(4):
            ch_c = Chunks(64, 64, bidir=True, keys=64, base=64 * c)
            for k in range(n_hb):
                o = prefill_attention(sub_rt(self.rt, B, k), [Qc[c][k]], [Kc[c][k]], [Vc[c][k]], sm, ch_c,
                                      rope=self.rope)
                if c % 2 == 0:
                    O[c // 2][k] = o[0]
                else:
                    O[c // 2][k] = join(ops, O[c // 2][k], o[0])
        return O

    def _add_bias(self, ys, lin, ch, g):
        from perseus.examples.gpt2.prefill import _bias_blocks
        return _bias_blocks(self.rt, ys, lin, ch, g, self.blocks_obj)

    def vision_block(self, Xg, w, cfgs, ch, layer=0, window=False):
        from perseus.examples.llama.prefill import glu_pair
        from perseus.impl import blocked as BL
        from perseus.impl.pcmm import run as pcmm_run
        ops, B = self.rt.ops, self.blocks_obj
        ln1, ln2, sm, act = cfgs
        skip = Xg
        with self.rt.step("ln_1"):
            Y = BL.norm_blocked(self.rt, Xg, ln1, ch, B, rms=True, max_period=NORM_PERIOD)
        with self.rt.step("qkv"):
            qkv = [self._add_bias(pcmm_run(self.rt, y, w["qkv"]), w["qkv"], ch, g) for g, y in enumerate(Y)]
            K = [q[:4] for q in qkv]
            V = [q[4:8] for q in qkv]
            Q = [q[8:12] for q in qkv]
        with self.rt.step("attn"):
            if window:
                O = self._window_attention(Q, K, V, sm, ch)
            else:
                O = BL.attention_blocked(self.rt, Q, K, V, sm, ch, B, rope=self.rope)
        with self.rt.step("out_proj"):
            A = [self._add_bias(pcmm_run(self.rt, o, w["out"]), w["out"], ch, g) for g, o in enumerate(O)]
        Xg = [[ops.add(a, s) for a, s in zip(ra, rs)] for ra, rs in zip(A, skip)]
        skip = Xg
        with self.rt.step("ln_2"):
            Y = BL.norm_blocked(self.rt, Xg, ln2, ch, B, rms=True, max_period=NORM_PERIOD)
        out = []
        for g, y in enumerate(Y):
            with self.rt.step("gate_up"):
                GU = self._add_bias(pcmm_run(self.rt, y, w["gate_up"]), w["gate_up"], ch, g)
                nb = len(GU) // 2
            with self.rt.step("glu"):
                H = [glu_pair(self.rt, gg, uu, act, dense=True, act="silu") for gg, uu in zip(GU[:nb], GU[nb:])]
            with self.rt.step("down"):
                out.append(self._add_bias(pcmm_run(self.rt, H, w["down"]), w["down"], ch, g))
        return [[ops.add(a, s) for a, s in zip(ra, rs)] for ra, rs in zip(out, skip)]

    # 鈹€鈹€ stages / forward 鈹€鈹€
    def prefill_stages(self, ch):
        B = self.blocks_obj
        fullatt = set(load_spec().vision.fullatt)   # (7,15,23,31); VISION is the Perseus geometry

        def block_fn(b):
            def compute(Xs):
                Xg = [Xs[g * B.Kh:(g + 1) * B.Kh] for g in range(len(Xs) // B.Kh)]
                if b == 0:
                    with self.rt.step("embed"):
                        from perseus.impl.pcmm import run as pcmm_run
                        Xg = [pcmm_run(self.rt, x, self.embed_weights()) for x in Xg]
                window = (b not in fullatt) and self.window_mode == "fallback"
                Xg = self.vision_block(Xg, self.pcmm_weights(b), self.cfgs.block(b), ch, layer=b, window=window)
                return [x for row in Xg for x in row]
            return compute

        return [(f"blk{b}", f"b{b}.", block_fn(b)) for b in range(self.n_layers)]

    def prefill(self, rows, on_block=None):
        from perseus.impl import blocked as BL
        from perseus.impl.prefill import Chunks
        from perseus.examples.gpt2.prefill import _tapped
        from perseus.impl.prefill import evict_block_masks
        B = self.blocks_obj
        rows = np.asarray(rows, dtype=np.float64)
        if rows.shape[0] != 256:
            raise ValueError(f"vision prefill expects 256 patch rows, got {rows.shape}")
        ch = Chunks(len(rows), B.t, bidir=True, keys=len(rows))
        self.start()
        self.token_begin(0)
        Xs = [x for row in BL.encode_blocked(self.rt, rows, ch, B) for x in row]
        stages = self.prefill_stages(ch)
        if on_block is not None:
            stages = [(lab, pre, _tapped(fn, b, on_block)) for b, (lab, pre, fn) in enumerate(stages)]
        # each stage enters/exits the graph capture like VitPrefill's prefill_stages
        wrapped = []
        for b, (lab, pre, fn) in enumerate(stages):
            def run_stage(x, b=b, fn=fn):
                cap = self.enter_stage(b, 0)
                with self.rt.step(f"blk{b}"):
                    y = fn(x)
                self.exit_stage(b, cap)
                evict_block_masks(self.rt)
                return y
            wrapped.append((lab, pre, run_stage))
        Xs = self.run_stages(Xs, 0, wrapped)
        rec = self.token_end(0)
        return Xs, ch, rec

    def hidden(self, Xs, ch):
        from perseus.impl import blocked as BL
        B = self.blocks_obj
        return BL.decrypt_blocked(self.rt, [Xs[g * B.Kh:(g + 1) * B.Kh] for g in range(len(Xs) // B.Kh)], ch, B,
                                  VISION.dim)


# 鈹€鈹€ planned (compiled) runner: PCMM per-stage staging like sana/planned.py 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€

