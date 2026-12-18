"""Lingshu-32B (Qwen2.5-VL) model specification and its Perseus slot geometries.

All numbers are derived from work/route_a/lingshu_meta/config.json (the official
Lingshu-32B config, transformers 4.51.3) and Perseus's packing rules at commit
fdf599841c78d27ac921aef655f67bef02f6ff79:

* ring 2^16, N = 32768 slots (``Dims.gpt2`` / ``llama_dims(N=32768)``), complex
  payload: two real chunks per ciphertext;
* ``Dims.t = N // hid``, ``Dims.d_head = hid // H``;
* blocked prefill: channel blocks of ``nch`` (multiple of d_head, dividing hid),
  t = N // nch lanes per chunk, two chunks per ciphertext;
* a padded model keeps its ``dim`` real channels as the first ``dim`` rows and
  zeros in ``dim..hid`` (``layout.Dims``; ``model_dims`` in examples/llama/arch.py).

Vision: 1280 hidden = 16 heads x 80.  1280 does not divide 32768, so the hidden
is padded to 2048; the 16 heads are padded to 128 channels each (80 real + 48
zero).  The 80 real dims are placed in the *split-half* order ``phi`` (dims 0..39
at slots 0..39, dims 40..79 at slots 64..103) so that Perseus's RoPE partner
``j <-> j + 64`` (a rotation by N/2) pairs exactly the HF rotate_half partners
``d <-> d + 40`` (see rope.py).  This keeps the residual stream in the standard
contiguous layout Perseus's RMSNorm/LayerNorm code assumes.

Decoder: 5120 hidden = 40 heads x 128 -> hid 8192, 64 head slots (40 real);
intermediate 27648 -> E 32768; vocab 152064; GQA G = 40 // 8 = 5; mRoPE
[16, 24, 24]; theta 1e6.
"""
from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path
from typing import Any

# Ring 2^16 / 32-bit chain: N = 32768 (examples/llama/weights.llama_dims, layout.Dims.gpt2).
N_SLOTS = 32768
# Channel block width used by the shipped blocked prefill plans (PF_NCH=512).
NCH = 512


def _find_config(explicit: str | os.PathLike | None = None) -> Path:
    if explicit is not None:
        p = Path(explicit)
        if not p.exists():
            raise FileNotFoundError(p)
        return p
    env = os.environ.get("LINGSHU_CONFIG")
    if env:
        return Path(env)
    here = Path(__file__).resolve()
    for parent in here.parents:
        for rel in ("lingshu_meta/config.json", "work/route_a/lingshu_meta/config.json"):
            p = parent / rel
            if p.exists():
                return p
    raise FileNotFoundError("lingshu_meta/config.json not found; pass explicit path or set LINGSHU_CONFIG")


@dataclasses.dataclass(frozen=True)
class VisionSpec:
    depth: int
    hidden: int
    heads: int
    head_dim: int
    intermediate: int
    patch: int
    temporal_patch: int
    in_ch: int
    merge: int
    window: int
    fullatt: tuple[int, ...]
    out_hidden: int
    eps: float
    rope_theta: float
    scan: tuple[int, int] = (16, 16)  # patch grid for 224x224 (224 // 14)

    @property
    def patches(self) -> int:
        return self.scan[0] * self.scan[1]

    @property
    def grid_224(self) -> tuple[int, int]:
        side = self.scan[0] * self.patch
        return (side, side)

    @property
    def merge_grid(self) -> tuple[int, int]:
        return (self.scan[0] // self.merge, self.scan[1] // self.merge)

    @classmethod
    def from_dict(cls, d: dict) -> "VisionSpec":
        return cls(
            depth=int(d["depth"]),
            hidden=int(d["hidden_size"]),
            heads=int(d["num_heads"]),
            head_dim=int(d["hidden_size"]) // int(d["num_heads"]),
            intermediate=int(d["intermediate_size"]),
            patch=int(d["patch_size"]),
            temporal_patch=int(d["temporal_patch_size"]),
            in_ch=int(d["in_channels"]),
            merge=int(d["spatial_merge_size"]),
            window=int(d["window_size"]),
            fullatt=tuple(int(x) for x in d["fullatt_block_indexes"]),
            out_hidden=int(d["out_hidden_size"]),
            eps=1e-6,  # Qwen2RMSNorm(eps=1e-6): modeling_qwen2_5_vl.py:325-326
            rope_theta=10000.0,  # Qwen2_5_VisionRotaryEmbedding default
        )


@dataclasses.dataclass(frozen=True)
class DecoderSpec:
    layers: int
    hidden: int
    q_heads: int
    kv_heads: int
    head_dim: int
    intermediate: int
    vocab: int
    eps: float
    rope_theta: float
    mrope_section: tuple[int, int, int]
    image_token_id: int
    vision_start_token_id: int
    vision_end_token_id: int
    video_token_id: int
    eos_token_id: int
    pad_token_id: int
    max_position_embeddings: int
    tied: bool = False

    @property
    def gqa(self) -> int:
        return self.q_heads // self.kv_heads

    @classmethod
    def from_dict(cls, cfg: dict) -> "DecoderSpec":
        rs = cfg.get("rope_scaling") or {}
        sec = rs.get("mrope_section") or rs.get("rope_type_mrope_section")
        if sec is None:
            raise ValueError("config.json has no rope_scaling.mrope_section")
        return cls(
            layers=int(cfg["num_hidden_layers"]),
            hidden=int(cfg["hidden_size"]),
            q_heads=int(cfg["num_attention_heads"]),
            kv_heads=int(cfg["num_key_value_heads"]),
            head_dim=int(cfg.get("head_dim") or int(cfg["hidden_size"]) // int(cfg["num_attention_heads"])),
            intermediate=int(cfg["intermediate_size"]),
            vocab=int(cfg["vocab_size"]),
            eps=float(cfg["rms_norm_eps"]),
            rope_theta=float(cfg["rope_theta"]),
            mrope_section=tuple(int(x) for x in sec),
            image_token_id=int(cfg["image_token_id"]),
            vision_start_token_id=int(cfg.get("vision_start_token_id", 151652)),
            vision_end_token_id=int(cfg.get("vision_end_token_id", 151653)),
            video_token_id=int(cfg.get("video_token_id", 151656)),
            eos_token_id=int(cfg["eos_token_id"]),
            pad_token_id=int(cfg["pad_token_id"]),
            max_position_embeddings=int(cfg.get("max_position_embeddings", 128000)),
            tied=bool(cfg.get("tie_word_embeddings", False)),
        )


@dataclasses.dataclass(frozen=True)
class ModelSpec:
    vision: VisionSpec
    decoder: DecoderSpec
    raw: dict = dataclasses.field(repr=False, compare=False, default_factory=dict)

    @property
    def patches_224(self) -> int:
        return self.vision.scan[0] * self.vision.scan[1]

    @property
    def visual_tokens_224(self) -> int:
        return self.patches_224 // (self.vision.merge ** 2)

    def validate(self) -> None:
        v, d = self.vision, self.decoder
        assert v.hidden == v.heads * v.head_dim, (v.hidden, v.heads, v.head_dim)
        assert v.head_dim == 80 and v.hidden == 1280 and v.heads == 16
        assert v.depth == 32 and v.fullatt == (7, 15, 23, 31)
        assert v.window == 112 and v.patch == 14 and v.merge == 2
        assert v.intermediate == 3456 and v.out_hidden == 5120
        assert (v.scan[0], v.scan[1]) == (16, 16)
        assert d.hidden == d.q_heads * d.head_dim == 5120
        assert d.q_heads == 40 and d.kv_heads == 8 and d.head_dim == 128
        assert d.layers == 64 and d.intermediate == 27648 and d.vocab == 152064
        assert d.mrope_section == (16, 24, 24) and d.rope_theta == 1_000_000.0
        assert d.image_token_id == 151655 and not d.tied


def load_config(path: str | os.PathLike | None = None) -> dict:
    return json.loads(_find_config(path).read_text(encoding="utf-8"))


def load_spec(path: str | os.PathLike | None = None) -> ModelSpec:
    cfg = load_config(path)
    spec = ModelSpec(vision=VisionSpec.from_dict(cfg["vision_config"]),
                     decoder=DecoderSpec.from_dict(cfg), raw=cfg)
    spec.validate()
    return spec


# ── Perseus geometries ────────────────────────────────────────────────────────────────────────────────────────────

def _pow2_ceil(n: int) -> int:
    return 1 << (n - 1).bit_length()


@dataclasses.dataclass(frozen=True)
class VisionGeometry:
    """Perseus ``Dims`` for the vision tower (padded model).

    Residual layout: real channels 0..1279, zeros 1280..2047; the blocked layout
    carries Kh = ceil(1280/512) = 3 channel blocks (1536 channels; the last 256
    are zeroed by the RMSNorm output masks).  Attention: H=16 head slots of
    d_head=128 padded channels, real 80 in split-half order ``rope.phi_vision``;
    one head group per block is hg = nch // d_head = 4 heads.
    """
    N: int = N_SLOTS
    nch: int = NCH
    hid: int = 2048
    dim: int = 1280
    H: int = 16
    H_real: int = 16
    E: int = 4096
    E_real: int = 3456
    head_real: int = 80

    @property
    def t(self) -> int:
        return self.N // self.nch              # 64 lanes / chunk (blocked.Blocks.t)

    @property
    def t_dims(self) -> int:
        return self.N // self.hid              # 16: Dims.t (non-blocked layouts)

    @property
    def d_head(self) -> int:
        return self.hid // self.H              # 128

    @property
    def d_head_real(self) -> int:
        return self.head_real                  # 80

    @property
    def tH(self) -> int:
        """Dims.tH = Dims.t * H = 16 * 16 = 256 (the plan sparse-route key)."""
        return self.t_dims * self.H

    @property
    def tH_group(self) -> int:
        """Blocked head-group sub-geometry tH = t * hg = 64 * 4 = 256."""
        return self.t * self.hg

    @property
    def K(self) -> int:
        return self.hid // self.nch            # 4 head blocks

    @property
    def Kh(self) -> int:
        return -(-self.dim // self.nch)        # 3 residual channel blocks

    @property
    def Ka(self) -> int:
        return min(self.K, -(-self.H_real // self.hg))  # 4

    @property
    def hg(self) -> int:
        return self.nch // self.d_head         # 4 heads per block

    @property
    def Kkv(self) -> int:
        return self.Ka                         # G=1

    @property
    def Ep(self) -> int:
        return -(-self.E_real // self.nch) * self.nch   # 3584

    @property
    def residual_channels(self) -> int:
        return self.Kh * self.nch              # 1536

    @property
    def mlp_blocks(self) -> int:
        return self.Ep // self.nch             # 7

    @property
    def dims_tuple(self) -> tuple:
        """(N, hid, dim, H, H_real, E, E_real, head_real) for perseus.impl.layout.Dims."""
        return (self.N, self.hid, self.dim, self.H, self.H_real, self.E, self.E_real, self.head_real)

    @property
    def chunks_for_256(self) -> int:
        return 256 // self.t                   # 4

    @property
    def pairs_for_256(self) -> int:
        return (self.chunks_for_256 + 1) // 2  # 2

    @property
    def blocks_tuple(self) -> tuple:
        """(dims, nch, G) of perseus.impl.blocked.Blocks."""
        return (self.dims_tuple, self.nch, 1)

    def validate(self) -> None:
        assert self.N % self.nch == 0 and self.hid % self.nch == 0
        assert self.nch % self.d_head == 0 and self.t <= self.d_head
        assert self.hid % self.H == 0 and self.H * self.d_head == self.hid
        assert self.H_real * self.head_real == self.dim
        assert self.Ka % 1 == 0


@dataclasses.dataclass(frozen=True)
class DecoderGeometry:
    """Perseus ``Dims`` for the 64-layer decoder (padded model).

    Blocked prefill with PF_NCH=512: t=64, K=16 channel blocks (10 real head
    blocks, hg=4 heads), G=5 (40 Q heads / 8 KV heads), Kkv=2.  Decode uses the
    same Dims: t = N/hid = 4 (4 token lanes; one token per ciphertext in practice).
    """
    N: int = N_SLOTS
    nch: int = NCH
    hid: int = 8192
    dim: int = 5120
    H: int = 64
    H_real: int = 40
    E: int = 32768
    E_real: int = 27648
    head_real: int = 128
    G: int = 5

    @property
    def t(self) -> int:
        return self.N // self.nch              # 64 (blocked prefill chunk width)

    @property
    def t_decode(self) -> int:
        return self.N // self.hid              # 4: Dims.t (decode-style geometry)

    @property
    def d_head(self) -> int:
        return self.hid // self.H              # 128

    @property
    def d_head_real(self) -> int:
        return self.head_real                  # 128

    @property
    def tH(self) -> int:
        """Dims.tH = t_decode * H = 4 * 64 = 256 (same as Llama-3.1-8B's)."""
        return self.t_decode * self.H

    @property
    def tH_group(self) -> int:
        """Blocked head-group sub-geometry tH = t * hg = 64 * 4 = 256."""
        return self.t * self.hg

    @property
    def K(self) -> int:
        return self.hid // self.nch            # 16

    @property
    def Kh(self) -> int:
        return -(-self.dim // self.nch)        # 10

    @property
    def Ka(self) -> int:
        return min(self.K, -(-self.H_real // self.hg))  # 10

    @property
    def hg(self) -> int:
        return self.nch // self.d_head         # 4

    @property
    def Kkv(self) -> int:
        return self.Ka // self.G               # 2

    @property
    def dims_tuple(self) -> tuple:
        return (self.N, self.hid, self.dim, self.H, self.H_real, self.E, self.E_real, self.head_real)

    @property
    def blocks_tuple(self) -> tuple:
        return (self.dims_tuple, self.nch, self.G)

    @property
    def mlp_parts_split(self) -> tuple[tuple[int, int, int], ...]:
        """Power-of-two MLP slices (off, width, real) for LLAMA_MLP_SPLIT=4 (weights.mlp_parts).

        NOT recommended for Qwen: the blocked path already trims the MLP to
        Ep = 27648 (54 blocks of 512, no padding since 27648 % 512 == 0), while
        the power-of-two slices cost more plaintexts (13,440 vs 12,288 per block
        for the 32B shape; see design section 4).  Kept here only to document
        the choice ``LLAMA_MLP_SPLIT=0``.
        """
        out, off, Er = [], 0, self.E_real
        while off < Er:
            rest = Er - off
            w = 1 << (rest.bit_length() - 1)
            out.append((off, w, min(w, rest)))
            off += w
        return tuple(out)

    @property
    def Ep(self) -> int:
        """MLP width on whole channel blocks: ceil(27648/512)*512 = 27648 (54 blocks)."""
        return -(-self.E_real // self.nch) * self.nch

    @property
    def mlp_blocks(self) -> int:
        return self.Ep // self.nch             # 54

    def validate(self) -> None:
        assert self.N % self.nch == 0 and self.hid % self.nch == 0
        assert self.nch % self.d_head == 0 and self.t <= self.d_head
        assert self.H_real % (self.G * self.hg) == 0
        assert self.Ka % self.G == 0
        assert self.K * self.nch == self.hid
        assert self.H * self.d_head == self.hid


VISION = VisionGeometry()
DECODER = DecoderGeometry()


def vision_geometry() -> VisionGeometry:
    g = VisionGeometry()
    g.validate()
    return g


def decoder_geometry() -> DecoderGeometry:
    g = DecoderGeometry()
    g.validate()
    return g


if __name__ == "__main__":
    spec = load_spec()
    spec.validate()
    print(json.dumps({"vision": dataclasses.asdict(spec.vision), "decoder": dataclasses.asdict(spec.decoder),
                      "vision_geom": dataclasses.asdict(VISION), "decoder_geom": dataclasses.asdict(DECODER)},
                     indent=1, default=list))
