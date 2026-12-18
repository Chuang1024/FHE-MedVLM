"""Weight-layout maps from Lingshu-32B (HF / transformers 4.51.3) to Perseus slots.

Pure NumPy mirrors of Perseus's own rearrangements so the mapping can be checked
on a laptop:

* ``perseus_rearrange_qkv_weights``  = impl/layout.py:541-547
* ``perseus_rearrange_qkv_biases``   = impl/layout.py:550-554
* ``perseus_rearrange_wo_weights``   = impl/layout.py:557-563
* ``block_head_perm`` / ``block_group_cols`` / ``block_group_rows`` /
  ``block_kv_cols`` / ``block_kv_vec`` / ``block_group_vec`` = impl/blocked.py:55-103
* ``expand_kv`` = examples/llama/weights.py:95-99

Feed the outputs to the existing Perseus encoders:
  * prefill (blocked, PCMM): ``llama_prefill_block_blocked`` / ``vit_block``
    style code, ``PcmmLinear.encode(W, t, scale, bias, shift=band_shift(name))``;
  * decode: ``EncodedLinear.encode(W, N, d_in, d_out, bias)``.

Scale / bias conventions follow the ViT port's **blocked PCMM** path
(examples/vit/prefill.py:151-160, examples/gpt2/prefill.py:98-104, 316-331):
  qkv scale 0.25, bias factor 2.0; out scale 1.0, bias factor 1.0;
  gate/up scale 0.25, bias factor 2.0; down scale 0.5, bias factor 2.0.
These factors compensate the PCMM finish/band scaling (the same pattern works
for CLIP ViT with LayerNorm and for GPT-2; Llama's PCMM prefill has no biases to
show the factor).  RMSNorm without beta (Qwen) should not change the *layout*;
the 2.0 factors are the starting hypothesis and MUST be checked with a block-0
tap against the plaintext oracle (tolerance 1e-2; flip to 1.0 if the tap shows
a clean factor-2 mismatch).
For the **decode** (EncodedLinear) path instead: no 0.25/0.5 scales, and biases
are raw (examples/llama/weights.py block_matrices folds only the gammas;
examples/llama/model.py:303-320 has no bias sites).  The `bq_decode` etc. returned
by `decoder_block_matrices` are therefore the interleaved *unscaled* biases.
"""
from __future__ import annotations

import numpy as np

from .rope import phi_vision
from .spec import DECODER, VISION, DecoderGeometry, VisionGeometry

# ViT-port PCMM linear scales and bias factors (see module docstring).
VISION_SCALES = {"qkv": 0.25, "out": 1.0, "gate_up": 0.25, "down": 0.5}
VISION_BIAS_FACTORS = {"qkv": 2.0, "out": 1.0, "gate_up": 2.0, "down": 2.0}
DECODER_SCALES = {"qkv": 0.25, "out": 1.0, "gate_up": 0.25, "down": 0.5}
DECODER_BIAS_FACTORS = {"qkv": 2.0, "out": 1.0, "gate_up": 2.0, "down": 2.0}


def _pad(W: np.ndarray, r: int, c: int) -> np.ndarray:
    W = np.asarray(W, dtype=np.float64)
    if W.shape == (r, c):
        return W
    out = np.zeros((r, c), dtype=np.float64)
    out[:W.shape[0], :W.shape[1]] = W
    return out


def _pad_vec(v, n: int) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64).ravel()
    out = np.zeros(n, dtype=np.float64)
    out[:v.shape[0]] = v
    return out


# ── Perseus rearrangement mirrors ────────────────────────────────────────────────────────────────────────────────────

def perseus_rearrange_qkv_weights(W, H: int) -> np.ndarray:
    """out[:, r] = W[:, (r % H) * d_head + r // H]; d_head = d_out // H."""
    W = np.asarray(W, dtype=np.float64)
    d_out = W.shape[1]
    d_head = d_out // H
    r = np.arange(d_out)
    return W[:, (r % H) * d_head + r // H]


def perseus_rearrange_qkv_biases(b, H: int) -> np.ndarray:
    b = np.asarray(b, dtype=np.float64).ravel()
    d_head = b.shape[0] // H
    r = np.arange(b.shape[0])
    return b[(r % H) * d_head + r // H]


def perseus_rearrange_wo_weights(W, H: int) -> np.ndarray:
    """out[r, :] = W[(r % H) * d_head + r // H, :]; d_head = d_in // H."""
    W = np.asarray(W, dtype=np.float64)
    d_in = W.shape[0]
    d_head = d_in // H
    r = np.arange(d_in)
    return W[(r % H) * d_head + r // H, :]


def block_head_perm(dims, nch: int, G: int = 1) -> np.ndarray:
    """impl/blocked.py:55-68: interleaved channel r = j*H + h -> block-local slot."""
    N, hid, dim, H, H_real, E, E_real, head_real = dims
    d_head = hid // H
    hg = nch // d_head
    K = hid // nch
    Ka = min(K, -(-H_real // hg))
    Kkv = Ka // G if G else Ka
    r = np.arange(hid)
    j, h = r // H, r % H
    kv, g = h // G, h % G
    real = (g * Kkv + kv // hg) * nch + j * hg + (kv % hg)
    if G == 1 or H_real == H:
        return real
    p = h - H_real
    pad = (Ka + p // hg) * nch + j * hg + (p % hg)
    return np.where(h < H_real, real, pad)


def block_kv_perm(dims, nch: int, G: int = 1):
    """impl/blocked.py:70-76: (source column, index in the K/V blocks) of each KV head once."""
    N, hid, dim, H, H_real, E, E_real, head_real = dims
    d_head = hid // H
    hg = nch // d_head
    K = hid // nch
    Ka = min(K, -(-H_real // hg))
    Kkv = Ka // G if G else Ka
    dst = block_head_perm(dims, nch, G)
    r = np.arange(hid)
    h = r % H
    keep = (h % G == 0) & (dst < Kkv * nch)
    return r[keep], dst[keep]


def block_group_cols(W, dims, nch: int, G: int = 1) -> np.ndarray:
    out = np.zeros_like(np.asarray(W, dtype=np.float64))
    out[:, block_head_perm(dims, nch, G)] = W
    return out


def block_group_rows(W, dims, nch: int, G: int = 1) -> np.ndarray:
    W = np.asarray(W, dtype=np.float64)
    out = np.zeros_like(W)
    out[block_head_perm(dims, nch, G), :] = W
    return out


def block_group_vec(v, dims, nch: int, G: int = 1) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    out = np.zeros_like(v)
    out[block_head_perm(dims, nch, G)] = v
    return out


def _kv_block_width(dims, nch: int, G: int = 1) -> int:
    N, hid, dim, H, H_real, E, E_real, head_real = dims
    d_head = hid // H
    hg = nch // d_head
    K = hid // nch
    Ka = min(K, -(-H_real // hg))
    Kkv = Ka // G
    return Kkv * nch


def block_kv_cols(W, dims, nch: int, G: int = 1) -> np.ndarray:
    W = np.asarray(W, dtype=np.float64)
    src, dst = block_kv_perm(dims, nch, G)
    out = np.zeros((W.shape[0], _kv_block_width(dims, nch, G)), W.dtype)
    out[:, dst] = W[:, src]
    return out


def block_kv_vec(v, dims, nch: int, G: int = 1) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    src, dst = block_kv_perm(dims, nch, G)
    n = int(dst.max()) + 1
    out = np.zeros(n, np.float64)
    out[dst] = v[src]
    return out


# ── common embeddings / head padding ────────────────────────────────────────────────────────────────────────────────

def expand_kv(W, H: int, H_kv: int, d_head: int) -> np.ndarray:
    """(d_in, H_kv*d_head) -> (d_in, H*d_head): query head h reads KV head h // (H // H_kv)."""
    g = H // H_kv
    cols = (np.arange(H)[:, None] // g * d_head + np.arange(d_head)[None, :]).ravel()
    return np.asarray(W, dtype=np.float64)[:, cols]


def _pad_heads_matrix(M, n_heads: int, real_dim: int, pad_dim: int) -> np.ndarray:
    """M (in, n_heads*real_dim) -> (in, n_heads*pad_dim) with real dims in split-half ``phi``."""
    M = np.asarray(M, dtype=np.float64)
    phi = phi_vision(real_dim, pad_dim)
    out = np.zeros((M.shape[0], n_heads * pad_dim), dtype=np.float64)
    for h in range(n_heads):
        out[:, h * pad_dim + phi] = M[:, h * real_dim:(h + 1) * real_dim]
    return out


def _pad_heads_vector(v, n_heads: int, real_dim: int, pad_dim: int) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64).ravel()
    phi = phi_vision(real_dim, pad_dim)
    out = np.zeros(n_heads * pad_dim, dtype=np.float64)
    for h in range(n_heads):
        out[h * pad_dim + phi] = v[h * real_dim:(h + 1) * real_dim]
    return out


def vision_phi() -> np.ndarray:
    return phi_vision(80, 128)


def vision_patch_matrix(proj_weight) -> np.ndarray:
    """Conv3d(3, 1280, kernel=[2,14,14], stride same) on a still image.

    HF repeats the still frame twice (temporal_patch_size=2), so the two temporal
    slices of the kernel see the same 14x14 patch and fold into their sum:
    (1280, 3, 2, 14, 14) -> (1280, 3*14*14 = 588).  Matches route_a.projection.patches
    and the fold in route_a/projection.py:tiles.
    """
    W = np.asarray(proj_weight, dtype=np.float64)
    if W.shape[1:] != (3, 2, 14, 14):
        raise ValueError(f"unexpected patch weight shape {W.shape}")
    return W.sum(axis=2).reshape(W.shape[0], 3 * 14 * 14)


# ── vision block mapping ────────────────────────────────────────────────────────────────────────────────────────────

def vision_block_matrices(qkv_w, qkv_b, proj_w, proj_b, gate_w, gate_b, up_w, up_b, down_w, down_b,
                          gamma1, gamma2, descale1: float = 1.0, descale2: float = 1.0,
                          act_xmax: float = 1.0, geom: VisionGeometry = VISION,
                          scales=None, bias_factors=None) -> dict:
    """Map one Qwen2.5-VL vision block (HF tensors) to Perseus blocked linear layouts.

    HF block (modeling_qwen2_5_vl.py:322-346):
      h = h + attn.proj(attn(qkv(norm1(h))))   # RMSNorm, qkv bias, proj bias
      h = h + mlp.down_proj(silu(mlp.gate_proj(norm2(h))) * mlp.up_proj(norm2(h)))  # SwiGLU, 3 biases
    RMSNorm gammas are folded into the following linears (as Llama's port does,
    examples/llama/weights.py:251-265); no beta / shift.

    Returns:
      qkv_w (Kh*nch=1536, 6144)   K|V|Q channel blocks, G=1; bias (6144,)
      out_w (Ka*nch=2048, Kh*nch=1536)  attention output -> residual; bias (1536,)
      gate_up_w (1536, 7168)      gate | up, 7 blocks each; bias (7168,)
      down_w (3584, 1536)         MLP down; bias (1536,)
    The qkv rows are 0..1279 real + zeros; attention head channels are head-block
    grouped with 128-wide padded heads in split-half order.  ``gate_up_w`` output
    blocks are 512 channels of the 5120 padded MLP (7*512=3584 >= 3456).
    """
    scales = {**VISION_SCALES, **(scales or {})}
    bias_factors = {**VISION_BIAS_FACTORS, **(bias_factors or {})}
    g = geom
    d, H, nch, h, a = g.dim, g.H, g.nch, g.Kh * g.nch, g.Ka * g.nch
    g1 = np.asarray(gamma1, dtype=np.float64) * descale1
    g2 = np.asarray(gamma2, dtype=np.float64) * descale2
    qkv_w = np.asarray(qkv_w, dtype=np.float64)
    qkv_b = np.asarray(qkv_b, dtype=np.float64)
    if qkv_w.shape != (3 * d, d):
        raise ValueError(f"qkv weight shape {qkv_w.shape}, expected {(3 * d, d)}")
    q_w, k_w, v_w = qkv_w[:d], qkv_w[d:2 * d], qkv_w[2 * d:]
    q_b, k_b, v_b = qkv_b[:d], qkv_b[d:2 * d], qkv_b[2 * d:]

    def qkv_part(W, b):
        # M = W.T (input residual feature rows, output head-major padded cols)
        M = W.T * g1[:, None]
        Mp = _pad_heads_matrix(M, H, g.head_real, g.d_head)          # (1280, 2048)
        Mh = perseus_rearrange_qkv_weights(Mp, H)                    # (1280, 2048)
        Mb = block_group_cols(Mh, g.dims_tuple, nch, 1)              # (1280, 2048)
        Mb = _pad(Mb, h, g.Ka * nch)                                  # (1536, 2048)
        bp = _pad_heads_vector(b, H, g.head_real, g.d_head)          # (2048,)
        bh = perseus_rearrange_qkv_biases(bp, H)
        bb = block_group_vec(bh, g.dims_tuple, nch, 1)
        return Mb, bb

    Kc, bk = qkv_part(k_w, k_b)
    Vc, bv = qkv_part(v_w, v_b)
    Qc, bq = qkv_part(q_w, q_b)
    qkv = np.hstack([Kc, Vc, Qc])                                    # (1536, 6144)
    qkv_bias = np.concatenate([bk, bv, bq]) * bias_factors["qkv"]

    # out projection: HF W (out=1280, in=1280), bias (1280,)
    O = np.asarray(proj_w, dtype=np.float64).T                         # (1280 in [head-major], 1280 out residual)
    Op = np.zeros((g.hid, g.hid), dtype=np.float64)
    phi = phi_vision(g.head_real, g.d_head)
    for hh in range(H):
        Op[hh * g.d_head + phi, :d] = O[hh * g.head_real:(hh + 1) * g.head_real, :]
    Oh = perseus_rearrange_wo_weights(Op, H)                           # (2048, 2048)
    Ob = block_group_rows(Oh, g.dims_tuple, nch, 1)[:g.Ka * nch, :h]  # (2048, 1536)
    ob = np.zeros(h, dtype=np.float64)
    ob[:d] = np.asarray(proj_b, dtype=np.float64)
    ob = ob * bias_factors["out"]

    # SwiGLU MLP.  GELU_FOLD: the gate projection carries 1/xmax (as llama's block_matrices:
    # Gate = ... * (g2 / act.xmax)); `gelu` then computes xmax * f(gate/xmax) = SiLU(gate)
    E, Ep, Er = g.E, g.Ep, g.E_real
    xm = float(act_xmax)
    Gate = np.asarray(gate_w, dtype=np.float64).T * (g2 / xm)[:, None]  # (1280, 3456)
    Up = np.asarray(up_w, dtype=np.float64).T * g2[:, None]
    Gate = _pad(Gate, h, Ep)                                           # (1536, 3584)
    Up = _pad(Up, h, Ep)
    gate_up = np.hstack([Gate, Up])                                    # (1536, 7168)
    gb = np.zeros(Ep, dtype=np.float64)
    gb[:Er] = np.asarray(gate_b, dtype=np.float64) / xm
    ub = np.zeros(Ep, dtype=np.float64)
    ub[:Er] = np.asarray(up_b, dtype=np.float64)
    gate_up_bias = np.concatenate([gb, ub]) * bias_factors["gate_up"]

    Down = np.asarray(down_w, dtype=np.float64).T                      # (3456, 1280)
    Down = _pad(Down, Ep, h)                                           # (3584, 1536)
    down_bias = np.zeros(h, dtype=np.float64)
    down_bias[:d] = np.asarray(down_b, dtype=np.float64)
    down_bias = down_bias * bias_factors["down"]

    return {
        "qkv_w": qkv, "qkv_b": qkv_bias,
        "out_w": Ob, "out_b": ob,
        "gate_up_w": gate_up, "gate_up_b": gate_up_bias,
        "down_w": Down, "down_b": down_bias,
        "scales": scales, "bias_factors": bias_factors,
        "shapes": {"qkv": qkv.shape, "out": Ob.shape, "gate_up": gate_up.shape, "down": Down.shape},
    }


def vision_merger_matrices(ln_q_gamma, w0, b0, w2, b2, descale: float = 1.0,
                           geom: VisionGeometry = VISION) -> dict:
    """Qwen2.5-VL PatchMerger -> the 4-slice Perseus plan.

    HF (modeling_qwen2_5_vl.py:133-146):
        y = mlp(ln_q(x).view(-1, 4*1280))   # ln_q: RMSNorm(1280); mlp: Linear(5120,5120) + exact GELU + Linear(5120,5120)
    with x the 256 patch tokens after window reordering (groups of 4 consecutive
    patches = one merged token), then ``hidden_states[argsort(window_index)]``.

    Splitting W0 (5120x5120) into four blocks W0_j = W0[:, j*1280:(j+1)*1280]
    gives  z_i = sum_j W0_j @ ln_q(patch_{i,j})  + b0  and lets the blocks be
    evaluated on the 256 patch tokens in the vision blocked layout; with the
    compact lane order (positions.WindowPlan.compact_patch_order) the four
    contributions of a merged token sit at lanes i, i+16, i+32, i+48 and are
    summed with lane_rotate(-16*j).  The result lands at lanes 0..15 of each
    window chunk (64 merged tokens).  Scatter those to the decoder image rows
    (handoff.py), add b0, apply GELU, then W2 (5120->5120) in the decoder blocked
    layout at the image rows: 10 channel blocks, no head reordering.

    Returns W0 slices padded to (Kh*nch=1536, 5120), b0 padded to 5120,
    W2 (5120, 5120), b2 (5120,).  Rows of W0 slices: patch dims 0..1279 real.
    """
    g = geom
    d, nch, h = g.dim, g.nch, g.Kh * g.nch
    gq = np.asarray(ln_q_gamma, dtype=np.float64) * descale
    W0 = np.asarray(w0, dtype=np.float64).T                             # (5120 in = 4x1280, 5120 out)
    if W0.shape != (4 * d, 5120):
        raise ValueError(f"merger w0 shape {W0.shape}")
    W0 = W0 * np.tile(gq, 4)[:, None]                                   # fold ln_q gamma into rows
    slices = []
    for j in range(4):
        Wj = _pad(W0[j * d:(j + 1) * d, :], h, 5120)                    # (1536, 5120)
        slices.append(Wj)
    b0p = np.zeros(5120, dtype=np.float64)
    b0p[:5120] = np.asarray(b0, dtype=np.float64)
    W2 = np.asarray(w2, dtype=np.float64).T                             # (5120, 5120)
    if W2.shape != (5120, 5120):
        raise ValueError(f"merger w2 shape {W2.shape}")
    return {
        "w0_slices": slices, "b0": b0p, "w2": W2, "b2": np.asarray(b2, dtype=np.float64).copy(),
        "shapes": {"w0_slice": slices[0].shape, "w2": W2.shape},
        "scales": {"w0": 0.25, "w2": 0.5},
        "note": "ln_q gamma folded into w0 rows; b0 added once after the 4-slice sum; GELU is exact erf",
    }


# ── decoder mapping (64 layers) ──────────────────────────────────────────────────────────────────────────────────────

def decoder_block_matrices(*, q_w, k_w, v_w, q_b, k_b, v_b, o_w,
                           gate_w, up_w, down_w, gamma1, gamma2,
                           descale1: float = 1.0, descale2: float = 1.0, act_xmax: float = 1.0,
                           q_fold: float = 1.0, geom: DecoderGeometry = DECODER,
                           bias_factors=None) -> dict:
    """Map one Qwen2.5-VL decoder layer to the layouts of examples/llama/weights.py:block_matrices.

    HF layer (modeling_qwen2_5_vl.py:978-1059, 664-766):
      h = h + o_proj(attn(q_proj(norm1(h)), k_proj(norm1(h)), v_proj(norm1(h))))   # q/k/v biases, GQA 40Q/8KV, mRoPE
      h = h + down_proj(silu(gate_proj(norm2(h))) * up_proj(norm2(h)))             # no MLP biases
    GQA: K/V are expanded to 40 heads (expand_kv) -> G=1 in the decode path
    (LLAMA_GQA=1 is unusable: padded H=64 != 40 and gqa_dims needs hid % G).
    Prefill can use G=5 (PF_GQA=1; blocked.Blocks accepts it: Ka=10, Kkv=2).

    Returns matrices in ``block_matrices`` convention:
      Q,K,V,O (8192,8192); Gate,Up (8192,32768); Down (32768,8192); g1,g2 (5120,);
      biases bq (8192,), bk,bv (8192,), bup (32768,), bdown (8192,), bo = None.
    Fold note: K = gamma1*descale folded into rows; Q additionally * q_fold
    (Arch.q_fold; 1.0 for Qwen).  Gate *= 1/act_xmax into rows (GELU_FOLD).
    Bias factors default 2.0 for qkv/up/down (ViT convention), 1.0 for out;
    Q bias also * q_fold.  Validate on block 0 before trusting.
    """
    bias_factors = {**DECODER_BIAS_FACTORS, **(bias_factors or {})}
    g = geom
    H, H_kv, dh = g.H_real, g.H_real // g.G, g.d_head_real
    hid, nch, h, a, E = g.hid, g.nch, g.Kh * g.nch, g.Ka * g.nch, g.E
    g1 = np.asarray(gamma1, dtype=np.float64) * descale1
    g2 = np.asarray(gamma2, dtype=np.float64) * descale2

    def rein(W, gamma, fold=1.0):
        return np.asarray(W, dtype=np.float64).T * (gamma[:, None] * fold)

    Q = rein(q_w, g1, q_fold)
    # expand_kv already returns (d_in, H*d_head): no transpose here
    K = expand_kv(np.asarray(k_w, dtype=np.float64).T, H, H_kv, dh) * g1[:, None]
    V = expand_kv(np.asarray(v_w, dtype=np.float64).T, H, H_kv, dh) * g1[:, None]
    Q = perseus_rearrange_qkv_weights(_pad(Q, hid, hid), g.H)
    K = perseus_rearrange_qkv_weights(_pad(K, hid, hid), g.H)
    V = perseus_rearrange_qkv_weights(_pad(V, hid, hid), g.H)
    Qb = block_group_cols(Q, g.dims_tuple, nch, g.G)[:, :a]
    Kb = block_kv_cols(K, g.dims_tuple, nch, g.G)
    Vb = block_kv_cols(V, g.dims_tuple, nch, g.G)
    qkv = np.hstack([Kb, Vb, Qb])[:h]                                  # (5120, 7168)
    if qkv.shape != (h, 2 * g.Kkv * nch + g.Ka * nch):
        raise ValueError(f"unexpected qkv shape {qkv.shape}")

    # biases (expanded KV, head-major -> interleaved -> blocked)
    def _interleaved_q(b):
        v = _pad_vec(b, hid)
        return perseus_rearrange_qkv_biases(v, g.H) * bias_factors["qkv"] * q_fold

    def _interleaved_kv(b):
        be = np.asarray(b, dtype=np.float64).reshape(H_kv, dh)
        exp = np.repeat(be, g.G, axis=0).ravel()                       # 40 heads
        v = _pad_vec(exp, hid)
        return perseus_rearrange_qkv_biases(v, g.H) * bias_factors["qkv"]

    bq_de, bk_de, bv_de = _interleaved_q(q_b), _interleaved_kv(k_b), _interleaved_kv(v_b)  # decode layout (8192,)
    bq = block_group_vec(bq_de, g.dims_tuple, nch, g.G)[:a]
    bk = block_kv_vec(bk_de, g.dims_tuple, nch, g.G)
    bv = block_kv_vec(bv_de, g.dims_tuple, nch, g.G)
    qkv_bias = np.concatenate([bk, bv, bq])

    # out projection
    O = perseus_rearrange_wo_weights(_pad(np.asarray(o_w, dtype=np.float64).T, hid, hid), g.H)
    Ob = block_group_rows(O, g.dims_tuple, nch, g.G)[:a, :h]           # (5120, 5120)

    # SwiGLU (no biases)
    Gate = _pad(rein(gate_w, g2, 1.0 / act_xmax), hid, E)               # (8192, 32768)
    Up = _pad(rein(up_w, g2), hid, E)
    Down = _pad(np.asarray(down_w, dtype=np.float64).T, E, hid)         # (32768, 8192)

    return {
        # decode layout: head-interleaved channels (64 head slots), full 8192 padded width
        "Q": Q, "K": K, "V": V, "O": O, "Gate": Gate, "Up": Up, "Down": Down,
        # prefill layout: blocked channel order (G=5) and trimmed residual width
        "qkv_w": qkv, "qkv_b": qkv_bias, "out_w": Ob,
        "g1": g1, "g2": g2,
        "bq": bq, "bk": bk, "bv": bv,
        # decode-layout biases (head-interleaved, 64 head slots): fuse K+iV and Q as separate linears
        "bq_decode": bq_de, "bk_decode": bk_de, "bv_decode": bv_de,
        "bo": None, "bup": None, "bdown": None,
        "scales": DECODER_SCALES, "bias_factors": bias_factors,
        "shapes": {"qkv": qkv.shape, "out": Ob.shape, "gate": Gate.shape, "up": Up.shape, "down": Down.shape,
                   "qkv_bias": qkv_bias.shape},
    }


def decoder_lm_head_matrix(lm_head_weight, final_norm_gamma, descale: float = 1.0,
                           geom: DecoderGeometry = DECODER, vocab: int | None = None):
    """Final RMSNorm gamma folded into the untied LM head.

    Mirrors examples/llama/weights.py:418-444: W = lm_head.weight.T * (gamma*descale)[:, None],
    rows padded to hid=8192; ``lm_tiles`` then cuts ceil(vocab/N) = 5 tiles of
    N=32768 columns (3 complex tiles paired), tile 4 with 20,992 valid columns.
    Returns the (hid, ceil(vocab/N)*N) padded matrix and the per-tile valid lengths.
    """
    v = int(vocab or 152064)
    N = geom.N
    W = np.asarray(lm_head_weight, dtype=np.float64).T * (np.asarray(final_norm_gamma, dtype=np.float64) * descale)[:, None]
    if W.shape[0] != geom.dim:
        raise ValueError(f"lm head shape {W.shape}")
    K = -(-v // N)
    out = np.zeros((geom.hid, K * N), dtype=np.float64)
    out[: W.shape[0], :v] = W
    wreal = [min(N, v - k * N) for k in range(K)]
    return out, wreal


def blocked_bias_vector(bias, nch: int, t: int, n_real: int, n_imag: int) -> np.ndarray:
    """One channel block's blocked-layout bias slot vector (see prefill.diag_bias).

    bias length nch; slots c*t + lane carry bias[c] on filled real lanes and
    i*bias[c] on filled imaginary lanes (a chunk pair holds two chunks).
    """
    b = np.asarray(bias, dtype=np.float64)
    if b.shape[0] != nch:
        raise ValueError((b.shape, nch))
    v = np.zeros(nch * t, dtype=np.complex128)
    for c in range(nch):
        v[c * t:c * t + n_real] += b[c]
        v[c * t:c * t + n_imag] += 1j * b[c]
    return v
