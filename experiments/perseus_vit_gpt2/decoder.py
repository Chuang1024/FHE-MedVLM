"""ViT-GPT2's GPT-2 decoder with cross attention on Perseus' decode runtime.

``VitGpt2Decoder`` is ``perseus.examples.gpt2.model.Gpt2Model`` (``packing='cachemir_complex'``: fused
K + iV self-attention, output-packed MLP, paired LM-head tile and packed CutMax) with the encoder-decoder
cross-attention sub-block of ``examples/whisper/decoder.py``:

* ``block_cross(b)`` hands ``gpt2.block.transformer_block`` the block's cross-attention: its query and out
  projections, its folded ``ln_x`` shift, the filled ``ComplexKVCache`` and the cross softmax config;
* the caches come from the ViT encoder's xkv stage (``VitGpt2Encoder.cross_caches``): one ``ComplexKVCache``
  per decoder layer, 4 K buckets + 32 V buckets for the 197 visual keys (``weights.cross_cache_ref``);
* the LM head covers the **full 50257-token vocabulary** (no Whisper allowed-token slicing): its two
  ``W_tile=32768`` tiles are one paired complex tile, CutMax runs on the packed pair and the feedback embed
  runs through the one packed feedback tile.  ``BOS = EOS = 50256``.

Weight mapping (official ``nlpconnect/vit-gpt2-image-captioning``, see ``weights.py``): HF GPT-2's cross
attention stores Q separately (``crossattention.q_attn``) and K/V together (``crossattention.c_attn``); the
store exposes them as ``xattn.q`` (768, 768) and ``xattn.kv`` (1536, 768), both standard Linear (out, in)
layouts.  Only the K and V rows of ``xattn.kv`` are used here (via ``weights.cross_kv``); the decoder's
cross-attention linear is Q (``xattn.q``), its out projection ``xattn.c_proj`` and the LayerNorm ``ln_x``.
No Whisper combined qkv mapping is used.

Modes: the CPU/fake path fills the cross caches from the float encoder output (``fill_plain``) or from an
encoder's decrypted xkv vectors (``adopt_values``); the planned path (``generation.py`` / ``decoder_runner.py``)
imports the encoder plan's cache ciphertexts as fixed states (``fixed_cache_keys``), while the self-attention
caches remain the only growing states.  ``cross_metas`` carries the ``(level, deg)`` the encoder plan hands
its cache states at (``xkv_metas.json``).
"""
from __future__ import annotations

import dataclasses

import numpy as np

from perseus.impl.cross_attention import cross_masks
from perseus.impl.layout import rearrange_qkv_biases, rearrange_qkv_weights, rearrange_wo_weights
from perseus.impl.linear import EncodedLinear
from perseus.examples.gpt2 import weights as GW
from perseus.examples.gpt2.model import Gpt2Model

from . import weights as W


@dataclasses.dataclass
class CrossWeights:
    """One block's cross-attention: the query and out projections (EncodedLinear) and ``ln_x``'s folded shift."""
    q: EncodedLinear
    out: EncodedLinear
    shift: np.ndarray


def cross_weights(store, cfgs, b, dims):
    """Block b's ``CrossWeights``.

    ``gpt2.weights.block_matrices``' rules: ``ln_x``'s gain, descaled, is folded into the query's rows and
    its bias becomes the normalised input's shift; the query/out heads are reordered into the decode's
    layout.  The query comes from the official ``crossattention.q_attn`` (``xattn.q``); the out projection
    from ``crossattention.c_proj`` (``xattn.c_proj``).  K / V (``crossattention.c_attn`` -> ``xattn.kv``)
    are projected by the encoder's xkv stage (``weights.cross_kv`` / ``weights.cross_kv_matrices``).
    """
    p, dr, dp, H = f"transformer.h.{b}.", dims.dim, dims.hid, dims.H
    lnx = cfgs.cross(b)[0]
    g, g_pad = (v * lnx.descale for v in GW.load_vector(store, p + "ln_x.weight", dr, dp))
    beta = GW.load_vector(store, p + "ln_x.bias", dr, dp)[0]
    # y = x @ W_q^T; folding gamma into the input side gives (W_q^T * g) in the (in, out) encoding layout
    Q = GW.load_linear(store, p + "xattn.q.weight", dr, dr, dp, dp) * g_pad[:, None]
    bq = rearrange_qkv_biases(GW.load_vector(store, p + "xattn.q.bias", dr, dp)[1], H)
    O = rearrange_wo_weights(GW.load_linear(store, p + "xattn.c_proj.weight", dr, dr, dp, dp), H)
    bo = GW.load_vector(store, p + "xattn.c_proj.bias", dr, dp)[1]
    enc = EncodedLinear.encode
    return CrossWeights(q=enc(rearrange_qkv_weights(Q, H), dims.N, dp, dp, bq, name=f"b{b}.xq"),
                        out=enc(O, dims.N, dp, dp, bo, name=f"b{b}.xout"),
                        shift=GW.ln_input_shift(g, beta, dr))


class VitGpt2Decoder(Gpt2Model):
    """GPT-2 with cross attention over the ViT encoder's 197 visual keys; full 50257-token LM head."""

    def __init__(self, inf, store, cfgs, *, gen=None, **kw):
        kw.setdefault("packing", "cachemir_complex")
        super().__init__(inf, store, cfgs, **kw)
        self.gen = gen or W.Generation()
        # full vocabulary (no allowed-token slicing); Generation.allowed is all True over 50257 tokens
        self.tokens = np.arange(self.vocab)
        self.xkv = [None] * self.n_layers
        self.cross_n = 0
        # adopt_values: [(level, deg)] the handed cache states arrive at, cache_cts' order over the layers
        # (the encoder plan's xkv_metas.json; None: the landing the session's encode uses)
        self.cross_metas = None
        # (level, deg) every token enters block 0 at: the fed-back token's (planner.fed_back_entry), so the
        # forced start's row and the generated tokens share block 0's plan (None: a prompt row's fresh encryption)
        self.entry = None
        self._xw = {}
        if self.gen.start != [W.DECODER_START] or self.vocab != W.VOCAB:
            raise ValueError(f"decoder rules: start {self.gen.start}, vocab {self.vocab} (wanted {[W.DECODER_START]}, "
                             f"{W.VOCAB})")

    # ── cross-attention weights and caches ──
    def cross_weights(self, b):
        if b not in self._xw:
            self._xw[b] = cross_weights(self.store, self.cfgs, b, self.rt.dims)
        return self._xw[b]

    def preload(self):
        super().preload()
        for b in range(self.n_layers):
            lnx, xsm = self.cfgs.cross(b)
            if xsm.ref_keys:
                # fill_cache builds an uncentred ComplexKVCache (and the encoder cannot know a decoder-side
                # reference key): a reference-key-centred cross softmax would disagree with its cache
                raise ValueError(f"block {b}: cross softmax {list(xsm.ref_keys)} uses reference-key centring; "
                                 f"the cross cache is uncentred (ref_keys must be empty for xattn)")
            self.cross_weights(b)

    def adopt(self, caches):
        """Install the cross caches of one image (the encoder's last stage: ``cross_caches``)."""
        if len(caches) < self.n_layers:
            raise ValueError(f"{len(caches)} cross caches for {self.n_layers} blocks")
        self.xkv = list(caches[:self.n_layers])
        self.cross_n = int(getattr(self.xkv[0], "k_count", 0)) if self.xkv else 0

    def adopt_values(self, vecs, n=W.T_VISUAL):
        """``adopt`` from the caches' slot values (``cache_cts``' order, 36 states/layer for n=197), each
        encrypted in this session at ``cross_metas`` when given (the encoder plan's hand-off metadata), as
        the device hand-off leaves them."""
        from perseus.impl.cross_attention import cache_from
        ops, d = self.rt.ops, self.rt.dims
        vecs = list(vecs)
        if len(vecs) % self.n_layers:
            raise ValueError(f"adopt_values: {len(vecs)} states for {self.n_layers} layers")
        per = len(vecs) // self.n_layers
        ng = -(-n // d.t)                          # key groups of t keys
        k_states = -(-ng // 2) + d.d_head // 2     # K bucket pairs + V pair buckets
        if per != k_states:
            raise ValueError(f"adopt_values: {per} states per layer for n={n} keys (expected {k_states}: "
                             f"{k_states - d.d_head // 2} K + {d.d_head // 2} V buckets)")
        metas = self.cross_metas
        if metas is not None and len(metas) != len(vecs):
            raise ValueError(f"adopt_values: {len(vecs)} cache states, {len(metas)} handed metas")

        def enc(i, v):
            ct = ops.add_pt(ops.encode_token(np.zeros(d.dim)), v)
            if metas is not None:
                lvl, deg = int(metas[i][0]), int(metas[i][1])
                ops.fhe.drop_to_level(ct, lvl)
                # the fake's Shadow models a drop as level = max(level, target): it cannot lower a fresh
                # encode's level, while the encoder really hands its cache states at `metas` (xkv_metas.json).
                # The twin must record the handed (level, deg) so the plan compiles for them and the imported
                # limbs / plaintext encryptions match; on a real ciphertext drop_to_level already lands it.
                if int(ct.level) != lvl and hasattr(ct, "vec"):
                    ct.meta = ct.meta.replace(level=lvl, deg=deg)
                ct.noise_deg = deg
            return ct

        self.adopt([cache_from([enc(l * per + j, v) for j, v in enumerate(vecs[l * per:(l + 1) * per])], n, d)
                    for l in range(self.n_layers)])
        self.cross_n = int(n)

    def fill_plain(self, enc_out):
        """``adopt_values`` from the float encoder output (its final LayerNorm): the caches the encoder's
        xkv stage would fill (``weights.cross_cache_ref``); the padding keys' lanes zero.  A decoder check
        without the encrypted encoder."""
        enc_out = np.asarray(enc_out, dtype=np.float64)
        vecs = [np.nan_to_num(re) + 1j * np.nan_to_num(im)
                for K, V in W.cross_kv(self.store, enc_out)
                for re, im in W.cross_cache_ref(K, V, len(enc_out), self.rt.dims)]
        self.adopt_values(vecs, n=len(enc_out))

    # ── Gpt2Model's hooks ──
    def block_cross(self, b):
        if self.xkv[b] is None:
            raise RuntimeError(f"block {b}: the cross cache is empty (fill it from the encoder's K / V first)")
        return self.cross_weights(b), self.xkv[b], self.cfgs.cross(b)

    def stage_caches(self, i):
        out = super().stage_caches(i)
        if out is None or self.xkv[i] is None:
            return out
        cts, keys = self.xkv[i].cts(f"impl.b{i}.x")
        return out[0] + cts, out[1] + keys

    def fixed_cache_keys(self, b):
        """Block b's cross-cache keys: filled before the first token, only read (fixed states of the planned
        driver: ``give_kv`` / imported limbs)."""
        return set(self.xkv[b].cts(f"impl.b{b}.x")[1]) if self.xkv[b] is not None else set()

    def step_masks(self, pos):
        items = super().step_masks(pos)
        seen = {k for k, _ in items}
        for b in range(self.n_layers):
            if self.xkv[b] is not None:
                for key, build in cross_masks(self.rt, self.cfgs.cross(b)[1], self.xkv[b]):
                    if key not in seen:
                        seen.add(key)
                        items.append((key, build))
        return items

    def encode_input(self, row):
        """A row as the client encrypts it, at ``entry`` when set (the twin records only the metadata; the
        device run encrypts at its program's input metadata)."""
        x = super().encode_input(row)
        if self.entry is not None:
            x.meta = x.meta.replace(level=int(self.entry[0]), deg=int(self.entry[1]))
        return x

    # ── the client's side ──
    def prompt_rows(self):
        """The forced start's embedding rows (public tokens; BOS at position 0)."""
        return [W.token_embedding(self.store, tok, p) for p, tok in enumerate(self.gen.start)]

    def token_of(self, col):
        """The LM head covers the full vocabulary, so a column is its token id."""
        return int(col)

    def eos(self):
        return int(self.gen.eot)
