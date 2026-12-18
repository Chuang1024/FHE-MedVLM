"""Per-block decoder PCMM build / metadata for a 120 GiB host (design §8.3.1).

Why: the SANA-style driver (`pcmm_pool.py`, `vision_planned.py`) materialises every
linear's `Wd` (58.1 GiB for 64 Qwen decoder blocks), caches its bytes again
(+58.1 GiB) and can pin it (+58.1 GiB) - ~174 GiB, over the container's 120 GiB
hard limit.  SANA and `LlamaPlannedPrefill.linears()` both build ALL blocks up
front; the only per-block builder in Perseus is `LlamaPrefill.pcmm_weights(b)`
(`examples/llama/prefill.py:401-470`), which additionally writes a 62.4 GB npz
cache and pins the planes.

What this module adds (all optional helpers; no Perseus core change):

* pure-NumPy `decoder_linear_maxabs` / `w_scale_for`: the exact `w_scale` that
  `PcmmLinear.encode` computes for each of a block's four linears, without
  building the (up to ~9 GB) padded matrices.  Needed because `session_specs`
  (`impl/pcmm.py:493-505`) must receive the same `(name, t, n_in, n_out, nW,
  w_scale, shift)` the uploads will carry;
* `trim_block_matrices`: the prefill layout that `llama/prefill.pcmm_weights`
  uses (`qkv (Kh*nch, ...)`, `out (Ka*nch, Kh*nch)`, `gate_up (Kh*nch, 2*Ep)`,
  `down (Ep, Kh*nch)`):
    - Qwen: qkv (5120, 7168), out (5120, 5120), gate_up (5120, 55296),
      down (27648, 5120) -> 487.6M padded params = 0.975 GB/block at 16-bit;
* `build_decoder_block(store, cfgs, b)`: lazy per-tensor read through
  `SafetensorsStore.tensor` (examples/llama/weights.py:47-90), map, encode the
  four `PcmmLinear`s for ONE block, **no npz write**;
* `meta_linears(...)`: metadata-only `PcmmLinear` stubs (dummy `Wd` of shape
  `(nW, 0, 0)`, so `session_specs` reads `.shape[0]`); the real `Wd` is built
  and uploaded per stage by the driver;
* `upload_block_onfly(sess, store, cfgs, b)`: build+upload one block and return
  the names; the caller evicts the previous stage's names and drops the linears.

Intended driver change (`pcmm_pool.py` / Qwen decoder planned runner): replace
`linears()` (all blocks) with `meta_linears`, and in `stage_weights(b)` call
`upload_block_onfly` instead of `planes(nm)`; do NOT set `POOL_PCMM_PINNED`.
Peak host: session X + one block's mapping/encoding transient (~10-25 GB with
the current `decoder_block_matrices`; ~5-10 GB if a prefill-only mapper is
added) + one upload's bytes (~1 GB).  Not executed locally (needs Perseus
safetensors/PcmmLinear; the pure maxabs/w_scale helpers are unit-tested against
`PcmmLinear.encode` on the mini geometry).
"""
from __future__ import annotations

import math
import os

import numpy as np

from .mapping import DECODER_BIAS_FACTORS, DECODER_SCALES
from .spec import DECODER, DecoderGeometry

# 16-bit digit planes = two int8 planes; keep in sync with impl/pcmm.weight_bits()
DEFAULT_WBITS = 16


def w_nplanes(wbits: int | None = None) -> int:
    w = int(wbits or os.environ.get("PF_PCMM_WBITS", DEFAULT_WBITS))
    return (w + 7) // 8


def _top(wbits: int | None = None) -> int:
    """The balanced-digit reach of `PcmmLinear.encode` (impl/pcmm.py:309-311)."""
    w = int(wbits or os.environ.get("PF_PCMM_WBITS", DEFAULT_WBITS))
    nb = (w + 7) // 8
    return min(2 ** (w - 1) - 1, 127 * (256 ** nb - 1) // 255)


def w_scale_for(max_abs: float, scale: float = 1.0, wbits: int | None = None) -> float:
    """`PcmmLinear.encode`'s weight scale: 2^floor(log2(top / max|W * scale|))."""
    m = float(max_abs) * float(scale)
    if not m > 0:
        raise ValueError("w_scale_for: all-zero weights")
    return float(2.0 ** math.floor(math.log2(_top(wbits) / m)))


def decoder_linear_maxabs(q_w, k_w, v_w, o_w, gate_w, up_w, down_w, gamma1, gamma2,
                          descale1: float = 1.0, descale2: float = 1.0, act_xmax: float = 1.0,
                          q_fold: float = 1.0) -> dict:
    """Exact max|W| of the four mapped prefill linears, from the raw HF tensors.

    Mirrors ``mapping.decoder_block_matrices``: rows are the hidden dimension
    (scaled by gamma1*descale1; Q additionally by q_fold), MLP rows by
    gamma2*descale2 and gate by 1/act_xmax; GQA expands K/V by repeating heads
    (max unchanged); the prefill trim keeps every real entry, so the maximum is
    over the scaled real entries (a permutation/repetition does not change it).
    """
    g1 = np.asarray(gamma1, dtype=np.float64) * float(descale1)
    g2 = np.asarray(gamma2, dtype=np.float64) * float(descale2)
    qmax = float(np.max(np.abs(np.asarray(q_w, dtype=np.float64)).max(axis=0) * g1)) * float(q_fold)
    kmax = float(np.max(np.abs(np.asarray(k_w, dtype=np.float64)).max(axis=0) * g1))
    vmax = float(np.max(np.abs(np.asarray(v_w, dtype=np.float64)).max(axis=0) * g1))
    omax = float(np.abs(np.asarray(o_w, dtype=np.float64)).max())
    gate_max = float(np.max(np.abs(np.asarray(gate_w, dtype=np.float64)).max(axis=0) * (g2 / float(act_xmax))))
    up_max = float(np.max(np.abs(np.asarray(up_w, dtype=np.float64)).max(axis=0) * g2))
    dmax = float(np.abs(np.asarray(down_w, dtype=np.float64)).max())
    return {"qkv": max(qmax, kmax, vmax), "out": omax, "gate_up": max(gate_max, up_max), "down": dmax}


def decoder_linear_meta(q_w, k_w, v_w, o_w, gate_w, up_w, down_w, gamma1, gamma2,
                        descale1: float = 1.0, descale2: float = 1.0, act_xmax: float = 1.0,
                        q_fold: float = 1.0, scales: dict | None = None, geom: DecoderGeometry = DECODER,
                        wbits: int | None = None) -> dict:
    """(n_in, n_out, nW, w_scale) per prefill linear of one block."""
    sc = {**DECODER_SCALES, **(scales or {})}
    m = decoder_linear_maxabs(q_w, k_w, v_w, o_w, gate_w, up_w, down_w, gamma1, gamma2,
                              descale1, descale2, act_xmax, q_fold)
    nch = geom.nch
    nw = w_nplanes(wbits)
    h, a, Ep = geom.Kh * nch, geom.Ka * nch, geom.Ep
    shapes = {"qkv": (h, 2 * geom.Kkv * nch + a), "out": (a, h), "gate_up": (h, 2 * Ep), "down": (Ep, h)}
    out = {}
    for name, (ni, no) in shapes.items():
        out[name] = {"n_in": ni // nch, "n_out": no // nch, "nW": nw, "w_scale": w_scale_for(m[name], sc[name], wbits)}
    return out


def trim_block_matrices(res: dict, geom: DecoderGeometry = DECODER) -> dict:
    """The four prefill weights from `mapping.decoder_block_matrices`' output.

    qkv/out are already trimmed by the mapping; Gate/Up (hid x E) and Down (E x
    hid) are cut to the real hidden / Ep width as `llama/prefill.pcmm_weights`
    does (`examples/llama/prefill.py:455-467`): Qwen gives (5120, 55296) and
    (27648, 5120), 0.975 GB/block at 16-bit.
    """
    h, Er, Ep = geom.Kh * geom.nch, geom.E_real, geom.Ep
    Gate, Up, Down = res["Gate"], res["Up"], res["Down"]
    gate = np.pad(Gate[:h, :Er], ((0, 0), (0, Ep - Er))) if Ep != Er else Gate[:h, :Er]
    up = np.pad(Up[:h, :Er], ((0, 0), (0, Ep - Er))) if Ep != Er else Up[:h, :Er]
    down = np.pad(Down[:Er, :h], ((0, Ep - Er), (0, 0))) if Ep != Er else Down[:Er, :h]
    return {"qkv": res["qkv_w"], "out": res["out_w"], "gate_up": np.hstack([gate, up]), "down": down,
            "qkv_b": res["qkv_b"]}


def _store_get(store, name):
    if hasattr(store, "get"):
        return store.get(name)
    return store.tensor(name)


def _block_tensors(store, b):
    p = f"model.layers.{b}."
    t = lambda n: np.asarray(_store_get(store, p + n), dtype=np.float64)
    return {"q_w": t("self_attn.q_proj.weight"), "k_w": t("self_attn.k_proj.weight"),
            "v_w": t("self_attn.v_proj.weight"), "o_w": t("self_attn.o_proj.weight"),
            "q_b": t("self_attn.q_proj.bias"), "k_b": t("self_attn.k_proj.bias"),
            "v_b": t("self_attn.v_proj.bias"),
            "gate_w": t("mlp.gate_proj.weight"), "up_w": t("mlp.up_proj.weight"),
            "down_w": t("mlp.down_proj.weight"),
            "gamma1": t("input_layernorm.weight"), "gamma2": t("post_attention_layernorm.weight")}


def meta_linears(store, cfgs, layers: int, *, q_fold: float = 1.0, scales: dict | None = None,
                 geom: DecoderGeometry = DECODER, wbits: int | None = None) -> list:
    """Metadata-only `PcmmLinear` stubs for all blocks (dummy Wd shape `(nW, 0, 0)`).

    `session_specs` only reads `Wd.shape[0]`; the real Wd is built per stage.
    Reading the raw tensors to get `w_scale` is one pass over the checkpoint
    (~65 GB of reads, a few minutes from NVMe); cache the small result if the
    same metadata is needed across processes.
    """
    from perseus.impl.pcmm import PcmmLinear, band_shift
    out = []
    t = int(geom.t)
    for b in range(int(layers)):
        ln1, ln2, _sm, act = cfgs.block(b)
        tx = _block_tensors(store, b)
        meta = decoder_linear_meta(tx["q_w"], tx["k_w"], tx["v_w"], tx["o_w"], tx["gate_w"], tx["up_w"],
                                   tx["down_w"], tx["gamma1"], tx["gamma2"], ln1.descale, ln2.descale,
                                   act.xmax, q_fold, scales, geom, wbits)
        for name in ("qkv", "out", "gate_up", "down"):
            m = meta[name]
            nm = f"b{b}.{name}"
            stub = PcmmLinear(m["n_in"], m["n_out"], np.empty((m["nW"], 0, 0), dtype=np.int8), m["w_scale"],
                              int(band_shift(nm)), None, nm, t)
            out.append(stub)
    return out


def build_decoder_block(store, cfgs, b: int, *, q_fold: float = 1.0, scales: dict | None = None,
                        bias_factors: dict | None = None, geom: DecoderGeometry = DECODER) -> dict:
    """Build one block's four real `PcmmLinear`s from BF16/safetensors (NO npz cache)."""
    from perseus.impl.pcmm import PcmmLinear, band_shift
    from . import mapping
    from .spec import load_spec
    model_spec = load_spec()
    cfg = model_spec.decoder
    ln1, ln2, _sm, sm_act = cfgs.block(b)
    tx = _block_tensors(store, b)
    res = mapping.decoder_block_matrices(
        q_w=tx["q_w"], k_w=tx["k_w"], v_w=tx["v_w"], q_b=tx["q_b"], k_b=tx["k_b"], v_b=tx["v_b"],
        o_w=tx["o_w"], gate_w=tx["gate_w"], up_w=tx["up_w"], down_w=tx["down_w"],
        gamma1=tx["gamma1"], gamma2=tx["gamma2"], descale1=ln1.descale, descale2=ln2.descale,
        act_xmax=sm_act.xmax, q_fold=q_fold, geom=geom,
        bias_factors=bias_factors or DECODER_BIAS_FACTORS)
    w = trim_block_matrices(res, geom)
    sc = {**DECODER_SCALES, **(scales or {})}
    t = int(geom.t)
    out = {}
    for name in ("qkv", "out", "gate_up", "down"):
        nm = f"b{b}.{name}"
        bias = w["qkv_b"] if name == "qkv" else None
        out[name] = PcmmLinear.encode(w[name], t, sc[name], bias, shift=band_shift(nm), name=nm)
    return out


def upload_block_onfly(sess, store, cfgs, b: int, *, q_fold: float = 1.0, scales: dict | None = None,
                       bias_factors: dict | None = None, geom: DecoderGeometry = DECODER,
                       pin: bool = False) -> list:
    """Build block b, upload its four linears, return their names.

    `pin=False` (default under 120 GiB): the session must not keep a pinned copy
    of every block; the caller drops the returned Wd after upload.
    """
    lins = build_decoder_block(store, cfgs, b, q_fold=q_fold, scales=scales, bias_factors=bias_factors,
                               geom=geom)
    names = []
    for name in ("qkv", "out", "gate_up", "down"):
        lin = lins[name]
        sess.pcmm_upload(lin.name, np.ascontiguousarray(lin.Wd, dtype=np.int8).tobytes(), bool(pin))
        names.append(lin.name)
    return names


if __name__ == "__main__":
    print("decoder prefill shapes (Qwen):")
    nch = DECODER.nch
    for name, (ni, no) in {"qkv": (DECODER.Kh * nch, 2 * DECODER.Kkv * nch + DECODER.Ka * nch),
                           "out": (DECODER.Ka * nch, DECODER.Kh * nch),
                           "gate_up": (DECODER.Kh * nch, 2 * DECODER.Ep),
                           "down": (DECODER.Ep, DECODER.Kh * nch)}.items():
        print(f"  {name}: {ni} x {no} = {ni * no / 1e6:.1f}M params, {ni * no * 2 / 1e6:.1f} MB planes")
    tot = (DECODER.Kh * nch * (2 * DECODER.Kkv * nch + DECODER.Ka * nch)
           + DECODER.Ka * nch * DECODER.Kh * nch
           + DECODER.Kh * nch * 2 * DECODER.Ep
           + DECODER.Ep * DECODER.Kh * nch)
    print(f"  per block {tot / 1e6:.1f}M params = {tot * 2 / 1e9:.3f} GB; x64 = {tot * 2 * 64 / 1e9:.1f} GB")
