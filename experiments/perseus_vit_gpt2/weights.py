"""Official nlpconnect/vit-gpt2-image-captioning weights, preprocessing and float64 reference.

Pinned revision: dc68f91c06a1ba6f15268e5b9c13ae7a7c514084
(https://huggingface.co/nlpconnect/vit-gpt2-image-captioning).

The checkpoint is downloaded from the official repository (mirror allowed), verified against
the LFS sha256 recorded by the Hub, and converted to safetensors for safe numpy access.  All
weights here are public; no secret material is read by this module.

Perseus tensor names follow examples/gpt2/weights.py.  Two mappings are non-trivial:

* Encoder (ViT): ``encoder.encoder.layer.*`` -> ``transformer.h.*``; q/k/v are concatenated.
* Decoder (GPT-2): HF uses Conv1D weights stored (in, out), while Perseus expects standard
  Linear layout (out, in), so every projection is transposed.  GPT-2 with cross attention
  stores Q separately (``crossattention.q_attn``) and K/V together (``crossattention.c_attn``);
  the Perseus names expose them as ``xattn.q`` and ``xattn.kv``.
"""
from __future__ import annotations

import json
import os
import types
from pathlib import Path

import numpy as np

MODEL_ID = "nlpconnect/vit-gpt2-image-captioning"
MODEL_REV = "dc68f91c06a1ba6f15268e5b9c13ae7a7c514084"
# sha256 of the official pytorch_model.bin (Hub LFS metadata)
WEIGHTS_SHA256 = "2605a69b760d0b218c3b5d2069ba070d28f279a16ce4bc87bf019b75a91553e6"

WORK_DEFAULT = "/root/autodl-tmp/medveil-vitgpt2"
MODEL_DIR_DEFAULT = os.path.join(WORK_DEFAULT, "weights", "hf_vit_gpt2_dc68f91")
MODEL_DIR = Path(os.environ.get("VITGPT2_MODEL_DIR", MODEL_DIR_DEFAULT))

T_VISUAL = 197                 # [CLS] + 14 * 14 patches
PAD_VISUAL = 256               # rows the blocked prefill encrypts (two 128-token pages)
PATCH = 16
IMG = 224
DIM = 768
HID = 1024                     # Perseus padded hidden width
HEADS = 12
HEADS_PAD = 16
HEAD_DIM = 64
N_LAYERS = 12
VOCAB = 50257
BOS = 50256
EOS = 50256
DECODER_START = 50256
ENC_LN_EPS = 1e-12
DEC_LN_EPS = 1e-5
MAX_NEW = 16


def model_dir() -> Path:
    return Path(os.environ.get("VITGPT2_MODEL_DIR", str(MODEL_DIR)))


def snapshot() -> str:
    """Directory holding the pinned checkpoint (already verified and converted)."""
    return str(model_dir())


def config() -> dict:
    return json.load(open(os.path.join(snapshot(), "config.json")))


# ── the store ───────────────────────────────────────────────────────────────────────────────────────────────────────

class VitGpt2Store:
    """Perseus tensor names over one half of the official VisionEncoderDecoderModel.

    ``part``: "encoder" (ViT; ``transformer.ln_f`` is ``encoder.layernorm``) or "decoder"
    (GPT-2 with cross attention; ``transformer.ln_f`` is the decoder's final LayerNorm).
    """

    def __init__(self, part: str = "encoder", path: str | None = None):
        from safetensors.numpy import load_file
        if part not in ("encoder", "decoder"):
            raise ValueError(part)
        self.part = part
        self.path = str(path or snapshot())
        sp = os.path.join(self.path, "model.safetensors")
        if not os.path.exists(sp):
            sp = os.path.join(self.path, "pytorch_model.bin")
        if sp.endswith(".safetensors"):
            self.raw = load_file(sp)
        else:
            import torch
            obj = torch.load(sp, map_location="cpu", weights_only=True, mmap=True)
            self.raw = {k: v.numpy() for k, v in obj.items()}
        self.hf_config = json.loads(Path(self.path, "config.json").read_text(encoding="utf8"))
        enc, dec = self.hf_config["encoder"], self.hf_config["decoder"]
        if part == "encoder":
            self.config = {"num_attention_heads": enc["num_attention_heads"], "hidden_size": enc["hidden_size"],
                           "layer_norm_eps": enc["layer_norm_eps"], "num_hidden_layers": enc["num_hidden_layers"]}
        else:
            self.config = {"num_attention_heads": dec["n_head"], "hidden_size": dec["n_embd"],
                           "layer_norm_eps": dec["layer_norm_epsilon"], "num_hidden_layers": dec["n_layer"]}
        self._zip = types.SimpleNamespace(filename=sp)
        self._cache = {}

    @property
    def n_layers(self):
        return int(self.config["num_hidden_layers"])

    def r(self, name):
        """Raw official tensor (float64 numpy), by its HF name."""
        a = np.asarray(self.raw[name], dtype=np.float64)
        return a

    def names(self):
        return sorted(self.raw)

    def _enc_map(self, name):
        p = name.split(".")
        if name == "transformer.wpe.weight":
            return self.r("encoder.embeddings.position_embeddings")[0]
        if name == "transformer.wte.weight":
            # not read by the encoder; a minimal placeholder keeps Gpt2Model.__init__ importable
            # (vocab_size only reads shape[0]) without materialising a 50257x768 array
            return np.zeros((VOCAB, 1))
        if name.startswith("transformer.ln_f."):
            return self.r("encoder.layernorm." + p[-1])
        if name == "transformer.h.*":
            raise KeyError(name)
        if p[:2] == ["transformer", "h"]:
            b, rest, s = int(p[2]), ".".join(p[3:-1]), p[-1]
            L = f"encoder.encoder.layer.{b}."
            a = L + "attention.attention."
            if rest == "ln_1":
                return self.r(L + "layernorm_before." + s)
            if rest == "ln_2":
                return self.r(L + "layernorm_after." + s)
            if rest == "attn.c_attn":
                return np.concatenate([self.r(a + f"{x}.{s}") for x in ("query", "key", "value")], axis=0)
            if rest == "attn.c_proj":
                return self.r(L + "attention.output.dense." + s)
            if rest == "mlp.c_fc":
                return self.r(L + "intermediate.dense." + s)
            if rest == "mlp.c_proj":
                return self.r(L + "output.dense." + s)
        raise KeyError(name)

    def _dec_map(self, name):
        p = name.split(".")
        D = "decoder.transformer."
        if name == "transformer.wte.weight":
            return self.r(D + "wte.weight")
        if name == "transformer.wpe.weight":
            return self.r(D + "wpe.weight")
        if name.startswith("transformer.ln_f."):
            return self.r(D + "ln_f." + p[-1])
        if p[:2] == ["transformer", "h"]:
            b, rest, s = int(p[2]), ".".join(p[3:-1]), p[-1]
            L = f"{D}h.{b}."
            if rest in ("ln_1", "ln_2"):
                return self.r(L + rest + "." + s)
            if rest == "attn.c_attn":
                v = self.r(L + "attn.c_attn." + s)
                return v.T if s == "weight" else v
            if rest == "attn.c_proj":
                v = self.r(L + "attn.c_proj." + s)
                return v.T if s == "weight" else v
            if rest == "mlp.c_fc":
                v = self.r(L + "mlp.c_fc." + s)
                return v.T if s == "weight" else v
            if rest == "mlp.c_proj":
                v = self.r(L + "mlp.c_proj." + s)
                return v.T if s == "weight" else v
            if rest == "ln_x":
                return self.r(L + "ln_cross_attn." + s)
            if rest == "xattn.q":
                v = self.r(L + "crossattention.q_attn." + s)
                return v.T if s == "weight" else v
            if rest == "xattn.kv":
                v = self.r(L + "crossattention.c_attn." + s)
                return v.T if s == "weight" else v
            if rest == "xattn.c_proj":
                v = self.r(L + "crossattention.c_proj." + s)
                return v.T if s == "weight" else v
            if rest == "xattn.c_attn":
                # compatibility: [Q; K; V] standard layout (out, in)
                q = self.tensor(f"transformer.h.{b}.xattn.q.weight")
                kv = self.tensor(f"transformer.h.{b}.xattn.kv.weight")
                if s == "weight":
                    return np.concatenate([q, kv], axis=0)
                qb = self.tensor(f"transformer.h.{b}.xattn.q.bias")
                kvb = self.tensor(f"transformer.h.{b}.xattn.kv.bias")
                return np.concatenate([qb, kvb], axis=0)
        raise KeyError(name)

    def tensor(self, name):
        if name not in self._cache:
            self._cache[name] = self._enc_map(name) if self.part == "encoder" else self._dec_map(name)
        return self._cache[name]

    def has(self, name):
        try:
            self.tensor(name)
            return True
        except (KeyError, ValueError):
            return False

    def shape(self, name):
        return list(self.tensor(name).shape)


# ── official image preprocessing ───────────────────────────────────────────────────────────────────────────────────

def preprocess_image(path_or_image):
    """ViTImageProcessor (preprocessor_config.json): RGB, bilinear 224x224, /255, mean=std=0.5.

    Returns the official channel-first tensor ``(3, 224, 224)`` in float64.  Does not use the
    image content for anything but the public deterministic transform.
    """
    from PIL import Image
    im = path_or_image if hasattr(path_or_image, "convert") else Image.open(path_or_image)
    im = im.convert("RGB").resize((IMG, IMG), Image.BILINEAR)
    x = np.asarray(im, dtype=np.float64) / 255.0
    x = (x - 0.5) / 0.5
    return np.ascontiguousarray(x.transpose(2, 0, 1))


def patch_rows(px):
    """(3, 224, 224) -> (197, 768): row 0 is zero (CLS), row 1+14i+j is patch (i,j), channel-major."""
    px = np.asarray(px, dtype=np.float64)
    if px.shape != (3, IMG, IMG):
        raise ValueError(f"pixels {px.shape}, expected (3, 224, 224)")
    g = px.reshape(3, 14, PATCH, 14, PATCH).transpose(1, 3, 0, 2, 4).reshape(196, 3 * PATCH * PATCH)
    return np.vstack([np.zeros((1, 3 * PATCH * PATCH)), g])


def image_rows(path_or_image):
    return patch_rows(preprocess_image(path_or_image))


def pad_rows(rows, full=PAD_VISUAL):
    """VitPrefill.prefill's padding: whole 128-token pages with copies of the last rows."""
    rows = np.asarray(rows, dtype=np.float64)
    n = len(rows)
    full = -(-n // 128) * 128
    full = max(full, 128) if full < PAD_VISUAL else full
    if full > n:
        rows = np.vstack([rows, rows[n - (full - n):]])
    return rows


# ── encoder weights and float64 reference ──────────────────────────────────────────────────────────────────────────

def patch_matrix(store):
    """Conv2d as (768 in, 768 out)."""
    return np.asarray(store.r("encoder.embeddings.patch_embeddings.projection.weight"), dtype=np.float64).reshape(DIM, -1).T


def embed_offsets(store):
    """(197,768): CLS + position on row 0; conv bias + position on patch rows."""
    pos = store.r("encoder.embeddings.position_embeddings")[0]
    off = pos.copy()
    off[0] += store.r("encoder.embeddings.cls_token")[0, 0]
    off[1:] += store.r("encoder.embeddings.patch_embeddings.projection.bias")
    return off


def embed(store, rows):
    return np.asarray(rows, dtype=np.float64) @ patch_matrix(store) + embed_offsets(store)


def layer_norm(h, g, b, eps):
    mu = h.mean(axis=-1, keepdims=True)
    return (h - mu) / np.sqrt(((h - mu) ** 2).mean(axis=-1, keepdims=True) + eps) * g + b


def exact_blocks(store, x, n_layers=12):
    """Bidirectional pre-LN ViT blocks in float64; per-block hidden states after the residual."""
    from scipy.special import erf

    def ln(h, g, b):
        mu = h.mean(axis=1, keepdims=True)
        return (h - mu) / np.sqrt(((h - mu) ** 2).mean(axis=1, keepdims=True) + ENC_LN_EPS) * g + b

    x = np.asarray(x, dtype=np.float64)
    t = store.tensor
    out = []
    for blk in range(n_layers):
        n = _block_names(blk)
        h = ln(x, t(n["ln1_w"]), t(n["ln1_b"]))
        q, k, v = np.split(h @ t(n["qkv_w"]).T + t(n["qkv_b"]), 3, axis=1)
        o = np.zeros_like(q)
        for hh in range(HEADS):
            sl = slice(hh * HEAD_DIM, (hh + 1) * HEAD_DIM)
            s = q[:, sl] @ k[:, sl].T / np.sqrt(HEAD_DIM)
            p = np.exp(s - s.max(axis=1, keepdims=True))
            p /= p.sum(axis=1, keepdims=True)
            o[:, sl] = p @ v[:, sl]
        x = x + o @ t(n["out_w"]).T + t(n["out_b"])
        h = ln(x, t(n["ln2_w"]), t(n["ln2_b"]))
        u = h @ t(n["up_w"]).T + t(n["up_b"])
        u = 0.5 * u * (1.0 + erf(u / np.sqrt(2.0)))
        x = x + u @ t(n["down_w"]).T + t(n["down_b"])
        out.append(x.copy())
    return out


def encoder_ref(store, rows):
    """Float64 ViT: (per-block hidden states, final LayerNorm output (197,768))."""
    hs = exact_blocks(store, embed(store, rows), store.n_layers)
    return hs, layer_norm(hs[-1], store.tensor("transformer.ln_f.weight"), store.tensor("transformer.ln_f.bias"), ENC_LN_EPS)


def _block_names(b: int):
    base = f"transformer.h.{b}"
    return dict(ln1_w=f"{base}.ln_1.weight", ln1_b=f"{base}.ln_1.bias",
                ln2_w=f"{base}.ln_2.weight", ln2_b=f"{base}.ln_2.bias",
                qkv_w=f"{base}.attn.c_attn.weight", qkv_b=f"{base}.attn.c_attn.bias",
                out_w=f"{base}.attn.c_proj.weight", out_b=f"{base}.attn.c_proj.bias",
                up_w=f"{base}.mlp.c_fc.weight", up_b=f"{base}.mlp.c_fc.bias",
                down_w=f"{base}.mlp.c_proj.weight", down_b=f"{base}.mlp.c_proj.bias")


# ── decoder weights and float64 reference ───────────────────────────────────────────────────────────────────────────

def gelu_new(x):
    """GPT-2's gelu_new (the official decoder activation_function)."""
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x ** 3)))


def token_embedding(store, token: int, position: int):
    return store.tensor("transformer.wte.weight")[token] + store.tensor("transformer.wpe.weight")[position]


def _attn(q, k, v, H, causal):
    dh = q.shape[1] // H
    o = np.zeros_like(q)
    for h in range(H):
        sl = slice(h * dh, (h + 1) * dh)
        s = q[:, sl] @ k[:, sl].T / np.sqrt(dh)
        if causal:
            s = s + np.triu(np.full(s.shape, -np.inf), 1)
        p = np.exp(s - s.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        o[:, sl] = p @ v[:, sl]
    return o


def cross_kv(store, enc_out):
    """[(K,V)] per decoder layer in float64 (HF head order, (197,768))."""
    out = []
    for b in range(store.n_layers):
        w = store.tensor(f"transformer.h.{b}.xattn.kv.weight")
        bi = store.tensor(f"transformer.h.{b}.xattn.kv.bias")
        out.append((enc_out @ w[:DIM].T + bi[:DIM], enc_out @ w[DIM:].T + bi[DIM:]))
    return out


def decoder_ref(store, enc_out, tokens, return_cache=False):
    """Teacher-forced GPT-2 decoder with cross attention in float64; returns (T, vocab) logits."""
    t = store.tensor
    n = len(tokens)
    x = t("transformer.wte.weight")[tokens] + t("transformer.wpe.weight")[:n]
    caches = []
    for b in range(store.n_layers):
        nm = _block_names(b)
        h = layer_norm(x, t(nm["ln1_w"]), t(nm["ln1_b"]), DEC_LN_EPS)
        q, k, v = np.split(h @ t(nm["qkv_w"]).T + t(nm["qkv_b"]), 3, axis=1)
        x = x + _attn(q, k, v, HEADS, True) @ t(nm["out_w"]).T + t(nm["out_b"])
        p = f"transformer.h.{b}."
        h = layer_norm(x, t(p + "ln_x.weight"), t(p + "ln_x.bias"), DEC_LN_EPS)
        q = h @ t(p + "xattn.q.weight").T + t(p + "xattn.q.bias")
        wkv, bkv = t(p + "xattn.kv.weight"), t(p + "xattn.kv.bias")
        k, v = enc_out @ wkv[:DIM].T + bkv[:DIM], enc_out @ wkv[DIM:].T + bkv[DIM:]
        x = x + _attn(q, k, v, HEADS, False) @ t(p + "xattn.c_proj.weight").T + t(p + "xattn.c_proj.bias")
        h = layer_norm(x, t(nm["ln2_w"]), t(nm["ln2_b"]), DEC_LN_EPS)
        x = x + gelu_new(h @ t(nm["up_w"]).T + t(nm["up_b"])) @ t(nm["down_w"]).T + t(nm["down_b"])
        caches.append((k.copy(), v.copy()))
    hf = layer_norm(x, t("transformer.ln_f.weight"), t("transformer.ln_f.bias"), DEC_LN_EPS)
    logits = hf @ t("transformer.wte.weight").T
    return (logits, caches) if return_cache else logits


def greedy(store, enc_out, max_new=MAX_NEW, stop_at_eos=True):
    """Float64 greedy decoding from the public BOS; returns generated ids (BOS excluded)."""
    toks = [BOS]
    out = []
    for _ in range(max_new):
        lg = decoder_ref(store, enc_out, toks)[-1]
        tok = int(np.argmax(lg))
        out.append(tok)
        if stop_at_eos and tok == EOS:
            break
        toks.append(tok)
    return out


# ── cross-attention K/V cache helpers (layout verified by fill_cache tests) ─────────────────────────────────────────

def rearrange_qkv_padded(X, H=HEADS_PAD, hid=HID):
    """Pad (n, 768) to (n, 1024), then Perseus' head order: out[:, r] = X[:, (r % H) * d_head + r // H]."""
    X = np.asarray(X, dtype=np.float64)
    if X.shape[1] == DIM:
        Xp = np.zeros((X.shape[0], hid))
        Xp[:, :DIM] = X
    elif X.shape[1] == hid:
        Xp = X
    else:
        raise ValueError(f"rearrange: width {X.shape[1]}")
    d_head = hid // H
    r = np.arange(hid)
    return Xp[:, (r % H) * d_head + r // H]


def cross_kv_matrices(store, H=HEADS_PAD):
    """Every decoder layer's K and V as one (1024, 2 L 1024) matrix + bias, head order, padded hidden.

    Output channels 2l*1024 .. are layer l's K, then its V; each is Perseus' decode head order
    (j * H + h) over the padded hidden width.  Matches PcmmLinear.encode(Wm, t=32) with nch=1024.
    """
    t = store.tensor
    Ws, bs = [], []
    for b in range(store.n_layers):
        wkv = t(f"transformer.h.{b}.xattn.kv.weight")          # (1536, 768), rows [K; V]
        bkv = t(f"transformer.h.{b}.xattn.kv.bias")
        for i in range(2):
            # Linear input x (768) -> output y (768): y = x @ W.T, W (768, 768) = wkv[i*768:(i+1)*768]
            # Padded: input (1024) with zeros past 768, output (1024) head-ordered.
            W = np.zeros((HID, HID))
            W[:DIM, :DIM] = wkv[i * DIM:(i + 1) * DIM].T
            # rearrange columns into head order using the padded matrix, as block_matrices does
            W = W[:, _head_perm(HID, H)]
            bvec = np.zeros(HID)
            bvec[:DIM] = bkv[i * DIM:(i + 1) * DIM]
            bvec = bvec[_head_perm(HID, H)]
            Ws.append(W)
            bs.append(bvec)
    return np.hstack(Ws), np.concatenate(bs)


def _head_perm(dim, H):
    """Column permutation such that out[:, r] = W[:, (r % H) * (dim // H) + r // H]."""
    d_head = dim // H
    r = np.arange(dim)
    return (r % H) * d_head + r // H


def _groups(X, n, dims):
    """Perseus cross-cache group layout for n keys: group g, slot (j H + h) t + lane."""
    t = dims.t
    G = -(-n // t)
    G += G % 2
    Xr = rearrange_qkv_padded(X, dims.H, dims.hid)
    pad = np.full((G * t, Xr.shape[1]), np.nan)
    pad[:n] = Xr[:n]
    return pad.reshape(G, t, -1).transpose(0, 2, 1).reshape(G, -1)


def decode_pairs(X, dims):
    """Rows X as the cross cache's complex pairs (fill_cache's input)."""
    t = dims.t
    Xr = rearrange_qkv_padded(X, dims.H, dims.hid)
    G = -(-len(Xr) // t)
    G += G % 2
    pad = np.zeros((G * t, Xr.shape[1]))
    pad[:len(Xr)] = Xr
    grp = pad.reshape(G, t, -1).transpose(0, 2, 1).reshape(G, -1)
    return [grp[2 * c] + 1j * grp[2 * c + 1] for c in range(G // 2)]


def cross_cache_ref(K, V, n, dims):
    """Float slot values of fill_cache, cache_cts' order (K buckets then V buckets); NaN on padding lanes."""
    t, dh, H = dims.t, dims.d_head, dims.H
    gk, gv = _groups(K, n, dims), _groups(V, n, dims)
    ng = -(-n // t)
    out = [(gk[2 * c], gk[2 * c + 1]) for c in range(len(gk) // 2)]
    blk = np.arange(dims.N) // dims.tH
    zero = np.zeros(dims.N)
    for p in range(dims.d_head_real // 2):
        re, im = np.full(dims.N, np.nan), np.full(dims.N, np.nan)
        for g in range(-1, ng):
            sel = blk == (g - 2 * p) % dh
            re[sel] = (gv[g] if g >= 0 else zero)[sel]
            im[sel] = (gv[g + 1] if g + 1 < ng else zero)[sel]
        out.append((re, im))
    return out


class Generation:
    """Greedy rules of the official model: decoder_start=BOS=<|endoftext|>=50256, full vocabulary."""

    start = [DECODER_START]
    eot = EOS
    max_length = 20

    @staticmethod
    def allowed(vocab=VOCAB):
        return np.ones(vocab, dtype=bool)
