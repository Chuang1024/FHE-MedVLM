"""ViT-GPT-2's ViT encoder on Perseus' channel-blocked prefill (PF_LAYOUT=blocked, PF_LINEAR=pcmm).

The model is the official ``nlpconnect/vit-gpt2-image-captioning`` ViT (revision dc68f91, see ``weights.py``):
patch embedding -> 12 pre-LN blocks -> final LayerNorm -> the 12 decoder layers' cross-attention K / V
projections.  The last stage (``xkv``, stage 12) writes what the GPT-2 decoder adopts as its cross caches.

Why PF_NCH=1024
---------------
``perseus.impl.layout.Dims.gpt2()`` has N=32768, hid=1024 (dim=768), H=16 (12 real), E=4096 (3072 real).
``perseus.impl.blocked.Blocks`` splits the hidden into K=N/(t*nch) channel blocks, t=N/nch token lanes.  With
``PF_NCH=1024`` a prefill block is one channel block (K=1) of 1024 channels and t=32 token lanes; a PcmmLinear with
t=32 has Shape(t).nch=1024, so a block's linears are whole PCMM blocks.  More importantly, the PcmmLinear output
block of the ``xkv`` projection (1024 channels, 32 lanes) holds exactly two decode key groups (chunks 2g, 2g+1) in
the decode's head order: it *is* one ComplexKVCache K pair (and the V diagonals are built from the V pairs by
``impl.cross_attention.fill_cache``).  Padded rows: 197 real tokens -> 256 rows (two 128-token pages), i.e. 4 chunk
pairs = 4 K pairs for keys=197; padded keys are masked by the attention and by fill_cache's key count.

Layout of the cross K / V projections
-------------------------------------
``weights.cross_kv_matrices(decoder_store, H=16)`` returns (1024, 24*1024) = per decoder layer its K block
(2l) then V block (2l+1), each in the decode's head-interleaved order over the padded 1024 channels.  The xkv
PCMM reads ``2 * inv_out_scale * (LN + shift)`` (the same convention as the blocks; shift = beta / (gamma *
descale)), carries gamma * descale in its input rows and adds the bias; with PCMM scale 0.5 and bias 2*b its output
is exactly K / V = W (gamma LN + beta) + b.  Full-scale K / V pairs then feed ``fill_cache`` per layer, and
``cross_caches`` returns 12 ``ComplexKVCache`` objects in layer order (36 ciphertexts each: 4 K buckets + 32 V
buckets for n=197).

No VIT_MASSIVE scaling: the encoder runs on the unscaled residual stream (``VIT_MASSIVE`` must be unset; this
module does not import the upstream ViT weights module for its block path).  ``scripts/capture_encoder.sh`` and
``encoder_runner --check`` report activation magnitudes.
"""
from __future__ import annotations

import os

import numpy as np

from perseus.impl import blocked as BL
from perseus.impl.cross_attention import cache_cts, cache_from, fill_cache
from perseus.impl.pcmm import PcmmLinear, band_shift, run as pcmm_run
from perseus.impl.prefill import Chunks, evict_block_masks, name_inputs

from perseus.examples.gpt2 import weights as GW
from perseus.examples.gpt2.prefill import Gpt2Prefill, _bias_blocks, _gelu_blocks, qkv_split
from perseus.examples.vit.prefill import VitPrefill, add_rows

from . import weights as WG

XKV = "xkv"
PF_NCH = 1024                 # one channel block: t=32 = decode key-group lane count, 1024 = the key-group width
N_DEC = WG.N_LAYERS           # 12 decoder layers -> 12 cross caches
SLOTS = 32768                 # Dims.gpt2() N
EXP_PAD = 4096                # Dims.gpt2() E
EXP_REAL = 3072               # Dims.gpt2() E_real
DTYPE = np.float64


def encoder_block(rt, Xs, w, cfgs, ch: Chunks, B, layer: int = 0, tap=None):
    """One bidirectional pre-LN ViT block in the channel-blocked layout (upstream examples/vit/prefill.py:vit_block,
    without VIT_MASSIVE's residual scaling).  ``layer`` is passed to the CCMM attention path; ``tap(name, rows)`` is
    a diagnostic hook at the hidden-width points."""
    ops = rt.ops
    ln1, ln2, sm, ge = cfgs
    dec = (lambda Xg: BL.decrypt_blocked(rt, Xg, ch, B, rt.dims.dim)) if tap else None
    skip = Xs
    with rt.step("ln_1"):
        N1 = BL.norm_blocked(rt, Xs, ln1, ch, B)
        if tap:
            tap("ln1", dec(N1))
        Y = [[BL.shift_blocked(rt, n, w["shift1"], ch, g, k, B, 2.0) for k, n in enumerate(row)]
             for g, row in enumerate(N1)]
    with rt.step("qkv"):
        Q, Kc, Vv = [], [], []
        for g, y in enumerate(Y):
            k, v, q = qkv_split(rt, _bias_blocks(rt, pcmm_run(rt, y, w["qkv"]), w["qkv"], ch, g, B), B)
            Kc.append(k)
            Vv.append(v)
            Q.append(q)
    with rt.step("attn"):
        O = BL.attention_blocked(rt, Q, Kc, Vv, sm, ch, B, layer=layer)
    with rt.step("out_proj"):
        A = [_bias_blocks(rt, pcmm_run(rt, o, w["out"]), w["out"], ch, g, B) for g, o in enumerate(O)]
        if tap:
            tap("attn_out", dec(A))
    Xs = [[ops.add(a, s) for a, s in zip(ra, rs)] for ra, rs in zip(A, skip)]
    skip = Xs
    with rt.step("ln_2"):
        N2 = BL.norm_blocked(rt, Xs, ln2, ch, B)
        if tap:
            tap("ln2", dec(N2))
        Y = [[BL.shift_blocked(rt, n, w["shift2"], ch, g, k, B, 2.0) for k, n in enumerate(row)]
             for g, row in enumerate(N2)]
    out = []
    for g, y in enumerate(Y):
        with rt.step("up"):
            H = _bias_blocks(rt, pcmm_run(rt, y, w["up"]), w["up"], ch, g, B)
        with rt.step("gelu"):
            G = _gelu_blocks(rt, H, ge)
        with rt.step("down"):
            out.append(_bias_blocks(rt, pcmm_run(rt, G, w["down"]), w["down"], ch, g, B))
    if tap:
        tap("mlp_out", dec(out))
    return [[ops.add(a, s) for a, s in zip(ra, rs)] for ra, rs in zip(out, skip)]


def _pad(Wm, r, c):
    out = np.zeros((r, c))
    out[:Wm.shape[0], :Wm.shape[1]] = Wm
    return out


class VitGpt2Encoder(VitPrefill):
    """The ViT half of ViT-GPT-2 on the blocked prefill: patch embedding PCMM + 12 blocks + final LN + xkv stage.

    Subclasses ``perseus.examples.vit.prefill.VitPrefill`` for the padded bidirectional ``prefill`` (rows -> 128-token
    pages, ``keys=197``), ``embed`` / ``add_rows`` and the ``extra_linears`` interface the planned runner reads.  The
    block loop, the final LayerNorm and the cross K / V stage are this module's own, so the encoder's geometry
    (PF_NCH=1024, K=1, t=32) is checked rather than assumed.
    """

    PF_NCH = PF_NCH

    def __init__(self, inf, store, cfgs, **kw):
        if getattr(store, "part", None) != "encoder":
            raise ValueError("VitGpt2Encoder needs VitGpt2Store(part='encoder')")
        super().__init__(inf, store, cfgs, **kw)
        self.dbg_embed = None      # diagnostic hook: callable(rows (256,768)) after the patch embedding
        self.dbg_lnf = None        # diagnostic hook: callable(rows (256,768)) after the final LayerNorm
        self.dec_store = None      # VitGpt2Store(part='decoder'), built by xkv_weights
        self._n_dec = None
        self._validate()

    # ── geometry / configuration guards ──
    def _validate(self):
        d = self.rt.dims
        want = (SLOTS, WG.HID, WG.DIM, WG.HEADS_PAD, WG.HEADS, EXP_PAD, EXP_REAL)
        got = (d.N, d.hid, d.dim, d.H, d.H_real, d.E, d.E_real)
        if got != want:
            raise ValueError(f"VitGpt2Encoder: Dims {got}, expected Dims.gpt2() {want}")
        if self.n_layers != WG.N_LAYERS:
            raise ValueError(f"VitGpt2Encoder: {self.n_layers} layers, expected {WG.N_LAYERS}")
        B = self.blocks
        if (B.nch, B.K, B.t, B.hg, B.Ka, B.Kkv, B.Kh) != (PF_NCH, 1, d.t, d.H, 1, 1, 1):
            raise ValueError(f"VitGpt2Encoder: block geometry nch={B.nch} K={B.K} t={B.t} hg={B.hg} Ka={B.Ka} "
                             f"Kkv={B.Kkv} Kh={B.Kh}; PF_NCH must be {PF_NCH}")
        if os.environ.get("PF_LAST_QUERY", "0") not in ("", "0"):
            raise ValueError("VitGpt2Encoder: every position feeds the cross caches; PF_LAST_QUERY must be 0")
        if os.environ.get("VIT_PAD", "1") in ("", "0"):
            raise ValueError("VitGpt2Encoder: padded 128-token pages are required (VIT_PAD=1)")
        if os.environ.get("VIT_MASSIVE", ""):
            raise ValueError("VitGpt2Encoder: no VIT_MASSIVE scaling; unset VIT_MASSIVE")
        eps = WG.ENC_LN_EPS
        bad = []
        if abs(self.cfgs.ln_f.epsilon - eps) > 1e-15:
            bad.append(("transformer.ln_f", self.cfgs.ln_f.epsilon))
        for b in range(self.n_layers):
            ln1, ln2, _sm, _ge = self.cfgs.block(b)
            for nm, c in ((f"transformer.h.{b}.ln_1", ln1), (f"transformer.h.{b}.ln_2", ln2)):
                if abs(c.epsilon - eps) > 1e-15:
                    bad.append((nm, c.epsilon))
        if bad:
            raise ValueError(f"VitGpt2Encoder: LayerNorm eps must be {eps} (the official encoder's), got {bad}")

    @property
    def blocks(self):
        nch = int(os.environ.get("PF_NCH", str(PF_NCH)))
        if nch != PF_NCH:
            raise ValueError(f"VitGpt2Encoder needs PF_NCH={PF_NCH}, got {nch}")
        return BL.Blocks(self.rt.dims, nch)

    # ── weights ──
    def embed_weights(self):
        """The patch embedding conv as a PCMM: rows (pixels) @ patch_matrix, padded 768 -> 1024."""
        if not hasattr(self, "_emb"):
            d, B = self.rt.dims, self.blocks
            Wm = _pad(WG.patch_matrix(self.store), d.hid, d.hid)
            self._emb = PcmmLinear.encode(Wm, B.t, 1.0, shift=band_shift("emb"), name="emb")
            self._emb_off = WG.embed_offsets(self.store)
        return self._emb

    def diag_weights(self, b):
        """The block's PCMM linears (no VIT_MASSIVE residual scaling); Gpt2Prefill's blocked-layout encoding."""
        return Gpt2Prefill.diag_weights(self, b)

    def xkv_weights(self):
        """(the cross K / V PCMM, the folded ln_f shift).

        Every decoder layer's K and V (``weights.cross_kv_matrices``, decoder store: 24 output blocks in the decode's
        head order) with the final LayerNorm's gain in its input rows, descaled, and the normalised input's shift
        (gamma * descale folded into the rows; shift = beta / gamma, the same convention as the blocks).  The PCMM
        reads 2 * inv_out_scale * (LN + shift) at scale 0.5 and gets bias 2*b (encoded as 0.5 * 2b), so K and V come
        out at full scale with the layer's own bias: K/V = W (gamma LN + beta) + b.
        """
        if not hasattr(self, "_xkv"):
            d, B = self.rt.dims, self.blocks
            dec = self.dec_store if self.dec_store is not None else WG.VitGpt2Store("decoder", path=self.store.path)
            Wm, b = WG.cross_kv_matrices(dec, H=d.H)
            if Wm.shape != (d.hid, 2 * dec.n_layers * B.nch) or b.shape != (2 * dec.n_layers * B.nch,):
                raise ValueError(f"xkv: cross_kv_matrices {Wm.shape}/{b.shape} for {dec.n_layers} layers of {B.nch} "
                                 f"channels")
            g, g_pad = (v * self.cfgs.ln_f.descale
                        for v in GW.load_vector(self.store, "transformer.ln_f.weight", d.dim, d.hid))
            beta = GW.load_vector(self.store, "transformer.ln_f.bias", d.dim, d.hid)[0]
            self._xkv = (PcmmLinear.encode(Wm * g_pad[:, None], B.t, 0.5, 2.0 * b, shift=band_shift(XKV), name=XKV),
                         GW.ln_input_shift(g, beta, d.dim))
            self.dec_store, self._n_dec = dec, dec.n_layers
        return self._xkv

    def extra_linears(self):
        """PCMM linears outside the blocks: the patch embedding (stage 0's stem) and the cross K / V projection."""
        return [self.embed_weights(), self.xkv_weights()[0]]

    def preload_prefill(self):
        self.xkv_weights()
        super().preload_prefill()

    @property
    def n_dec(self):
        if self._n_dec is None:
            self.xkv_weights()
        return self._n_dec

    # ── prefill stages: 12 blocks + the xkv stage ──
    def prefill_stages(self, ch: Chunks):
        rt, B = self.rt, self.blocks
        lin, shift = self.xkv_weights()

        def block_fn(b):
            def compute(Xs):
                cap = self.enter_stage(b, 0)
                name_inputs(self.inf, Xs)
                with rt.step(f"blk{b}"):
                    Xg = [Xs[g * B.K:(g + 1) * B.K] for g in range(len(Xs) // B.K)]
                    if b == 0:
                        with rt.step("embed"):
                            Xg = self.embed(Xg, ch)
                        if self.dbg_embed is not None:
                            self.dbg_embed(BL.decrypt_blocked(rt, Xg, ch, B, rt.dims.dim))
                    Xg = encoder_block(rt, Xg, self.diag_weights(b), self.cfgs.block(b), ch, B, layer=b)
                    Xs = [x for row in Xg for x in row]
                self.exit_stage(b, cap)
                evict_block_masks(rt)
                return Xs
            return compute

        def xkv(Xs):
            """ln_f -> the K / V PCMM -> each decoder layer's cache (fill_cache); output = cache_cts per layer."""
            b = self.n_layers
            cap = self.enter_stage(b, 0)
            name_inputs(self.inf, Xs)
            with rt.step(XKV):
                Xg = [Xs[g * B.K:(g + 1) * B.K] for g in range(len(Xs) // B.K)]
                with rt.step("ln_f"):
                    Nf = BL.norm_blocked(rt, Xg, self.cfgs.ln_f, ch, B)
                    if self.dbg_lnf is not None:
                        self.dbg_lnf(BL.decrypt_blocked(rt, Nf, ch, B, rt.dims.dim))
                    Y = [[BL.shift_blocked(rt, n, shift, ch, g, k, B, 2.0) for k, n in enumerate(row)]
                         for g, row in enumerate(Nf)]
                with rt.step("proj"):
                    out = [_bias_blocks(rt, pcmm_run(rt, y, lin), lin, ch, g, B) for g, y in enumerate(Y)]
                    if len(out) != ch.n_ct or any(len(o) != lin.n_out for o in out):
                        raise ValueError(f"xkv: proj outputs {[len(o) for o in out]} for {ch.n_ct} chunk pairs")
                caches = []
                for l in range(lin.n_out // 2):          # output block 2l: layer l's K pair, 2l + 1 its V pair
                    with rt.step(f"l{l}"):
                        caches.append(fill_cache(rt, [o[2 * l] for o in out], [o[2 * l + 1] for o in out],
                                                 ch.n_keys, tag=XKV))
            self.exit_stage(b, cap)
            return [x for kv in caches for x in cache_cts(kv)]

        return [(f"blk{b}", f"b{b}.", block_fn(b)) for b in range(self.n_layers)] + [(XKV, None, xkv)]

    # ── outputs ──
    def cross_caches(self, Xs, n: int = WG.T_VISUAL):
        """The xkv stage's flat output (cache_cts order) as the decoder's 12 ComplexKVCaches, in layer order."""
        nd, d = self.n_dec, self.rt.dims
        nk = -(-(-(-n // d.t)) // 2)
        nv = d.d_head_real // 2
        per = len(Xs) // nd
        if per * nd != len(Xs) or per != nk + nv:
            raise ValueError(f"cross_caches: {len(Xs)} ciphertexts for {nd} layers of n={n} keys (want {nd}x{nk + nv})")
        return [cache_from(Xs[l * per:(l + 1) * per], n, d) for l in range(nd)]
