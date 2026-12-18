"""Perseus-compatible RoPE tables for the vision tower and the mRoPE decoder.

Perseus applies RoPE in ``impl/attention.py:Rope`` / ``impl/prefill.py:rope_lanes``
as::

    out = x * cos + rotate(x, N / 2) * sin'

where slot s and slot s + N/2 are partner lanes inside one head (feature j and
j + d_head/2 in the head-interleaved layout; ``rotate(x, N/2)`` is the partner
fetch).  ``sin'`` is ``-sin`` on the first half of the head dims and ``+sin`` on
the second half.  ``rope_lanes`` builds the cos / sin' vectors from
``rope.lane_cs(d, position)`` per token, and the decode ``rope_step_masks`` from
``rope.slot_vecs(d, position)``.

Consequences used here (both verified in tests):

* **mRoPE (decoder)** fits that shape unchanged *if* cos/sin may differ between
  the two halves (HF's mixed t/h/w mapping does exactly that).  A custom
  ``Rope``-duck-typed object returning per-position (cos, sin') is enough: no
  Perseus source change, only a different ``rope=`` object and a position table
  indexed by absolute sequence position (prefill chunks pass
  ``ch.lanes(k)``; decode passes the position index).
* **2D vision RoPE**: 80 real dims are embedded in a 128-wide padded head in
  split-half order ``phi``: dims 0..39 -> slots 0..39, dims 40..79 -> slots
  64..103.  HF pairs d with d+40 and Perseus pairs j with j+64, so they agree on
  the real dims; padded slots (40..63, 104..127) get cos=1, sin=0 and stay zero.
  This still uses Perseus's N/2 rotation, so ``rope_lanes`` is unchanged.

``phi`` keeps the *residual* stream (and RMSNorm / MLP / embeddings) in the
standard contiguous 0..1279 order; only Q/K/V head channels are re-ordered.
"""
from __future__ import annotations

import numpy as np

from .positions import mrope_cos_sin, mrope_decode_positions, mrope_generation_positions, vision_rope_angles


# ── padded head layout for the 80-wide vision heads ────────────────────────────────────────────────────────────────

def phi_vision(real_dim: int = 80, pad_dim: int = 128) -> np.ndarray:
    """Real head dim 0..real_dim-1 -> padded head slot 0..pad_dim-1 (split-half)."""
    if real_dim % 2 or pad_dim % 2 or real_dim > pad_dim:
        raise ValueError((real_dim, pad_dim))
    half = real_dim // 2
    out = np.empty(real_dim, dtype=np.int64)
    out[:half] = np.arange(half)
    out[half:] = (pad_dim // 2) + np.arange(half)
    return out


def inverse_phi_vision(real_dim: int = 80, pad_dim: int = 128) -> np.ndarray:
    """Padded head slot -> real head dim, or -1 for padding slots."""
    phi = phi_vision(real_dim, pad_dim)
    inv = np.full(pad_dim, -1, dtype=np.int64)
    inv[phi] = np.arange(real_dim)
    return inv


def pad_vision_rope(cos80: np.ndarray, sin80: np.ndarray, real_dim: int = 80,
                    pad_dim: int = 128) -> tuple[np.ndarray, np.ndarray]:
    """HF 80-wide cos/sin -> 128-wide padded head slots (cos=1, sin=0 on pads)."""
    cos80 = np.asarray(cos80, dtype=np.float64)
    sin80 = np.asarray(sin80, dtype=np.float64)
    if cos80.shape[-1] != real_dim or sin80.shape[-1] != real_dim:
        raise ValueError(f"expected last dim {real_dim}")
    phi = phi_vision(real_dim, pad_dim)
    cos = np.ones(cos80.shape[:-1] + (pad_dim,), dtype=np.float64)
    sin = np.zeros(sin80.shape[:-1] + (pad_dim,), dtype=np.float64)
    cos[..., phi] = cos80
    sin[..., phi] = sin80
    return cos, sin


# ── HF (cos, sin) -> Perseus (cos, sin') ─────────────────────────────────────────────────────────────────────────────

def to_perseus_table(cos_hf: np.ndarray, sin_hf: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(cos, sin) for HF ``x*cos + rotate_half(x)*sin`` -> (cos, sin') for Perseus
    ``x*cos + rotate(x, N/2)*sin'``.  Holds for every width, including the mixed
    mRoPE tables where the two halves use different position axes."""
    cos = np.asarray(cos_hf, dtype=np.float64)
    sin = np.asarray(sin_hf, dtype=np.float64)
    if cos.shape != sin.shape or cos.shape[-1] % 2:
        raise ValueError("cos/sin must be equal with an even last dim")
    h = cos.shape[-1] // 2
    sin_prime = np.concatenate([-sin[..., :h], sin[..., h:]], axis=-1)
    return cos, sin_prime


def vision_table_from_coords(coords, theta: float = 10000.0, real_dim: int = 80,
                             pad_dim: int = 128) -> tuple[np.ndarray, np.ndarray]:
    """(T, 2) (h, w) coordinates -> Perseus (cos, sin') tables of width pad_dim."""
    cos80, sin80 = vision_rope_angles(coords, head_dim=real_dim, theta=theta)
    cos, sin = pad_vision_rope(cos80, sin80, real_dim, pad_dim)
    return to_perseus_table(cos, sin)


def vision_table_from_plan(plan, theta: float = 10000.0, real_dim: int = 80,
                           pad_dim: int = 128) -> tuple[np.ndarray, np.ndarray]:
    """Perseus tables for a ``positions.WindowPlan``: position index i is the
    i-th token in *window order* (0..255 for 224x224).  With a 4-window fallback
    run, pass ``Chunks(base=64*w)`` so the absolute positions land in
    64*w..64*w+63 and select window w's tokens."""
    return vision_table_from_coords(plan.coords, theta=theta, real_dim=real_dim, pad_dim=pad_dim)


# ── duck-typed Perseus Rope objects ─────────────────────────────────────────────────────────────────────────────────

class TableRope:
    """Per-position RoPE table with Perseus's ``Rope`` interface.

    ``cos`` / ``sin_prime``: (n_positions, d_head).  ``lane_cs(d, pos)`` returns
    the vectors for absolute position ``pos`` (the index ``rope_lanes`` passes is
    ``ch.lanes(k)`` = ``Chunks.base + token index``; the decode step passes the
    cache position).  Works for padded heads: Perseus's ``Rope.lane_cs`` refuses
    ``d_head_real != d_head`` and equal halves; this object does not.
    """

    def __init__(self, cos, sin_prime, name: str = "table"):
        cos = np.asarray(cos, dtype=np.float64)
        sin_prime = np.asarray(sin_prime, dtype=np.float64)
        if cos.shape != sin_prime.shape or cos.ndim != 2:
            raise ValueError("cos/sin_prime must both be (n_positions, d_head)")
        self.cos, self.sin_prime, self.name = cos, sin_prime, name

    @property
    def n_positions(self) -> int:
        return self.cos.shape[0]

    @property
    def d_head(self) -> int:
        return self.cos.shape[1]

    def lane_cs(self, d, pos: int):
        pos = int(pos)
        if pos < 0 or pos >= self.cos.shape[0]:
            raise IndexError(f"{self.name}: position {pos} outside the table (0..{self.cos.shape[0] - 1})")
        if int(getattr(d, "d_head", self.d_head)) != self.d_head:
            raise ValueError(f"{self.name}: table width {self.d_head} != d_head {getattr(d, 'd_head', None)}")
        return self.cos[pos], self.sin_prime[pos]

    def slot_vecs(self, d, pos: int):
        c, s = self.lane_cs(d, pos)
        tH = int(d.tH)
        return np.repeat(c, tH), np.repeat(s, tH)

    @classmethod
    def from_hf(cls, cos_hf, sin_hf, name: str = "table") -> "TableRope":
        c, s = to_perseus_table(cos_hf, sin_hf)
        return cls(c, s, name=name)

    @classmethod
    def vision(cls, plan, theta: float = 10000.0, real_dim: int = 80, pad_dim: int = 128) -> "TableRope":
        c, s = vision_table_from_plan(plan, theta=theta, real_dim=real_dim, pad_dim=pad_dim)
        return cls(c, s, name="vision2d")


class MropeRope(TableRope):
    """mRoPE table indexed by absolute sequence position.

    Build it with :meth:`from_prompt` for a prefill prompt (positions from
    ``positions.mrope_position_ids``) plus the generated tokens; ``rope_delta``
    is HF's ``mrope_position_deltas``.  The decode step's ``pos`` is the absolute
    sequence index (0-based, including prompt tokens); text decode position is
    ``index + rope_delta`` on all three axes.
    """

    def __init__(self, cos, sin_prime, rope_delta: int = 0, prompt_len: int = 0):
        super().__init__(cos, sin_prime, name="mrope")
        self.rope_delta = int(rope_delta)
        self.prompt_len = int(prompt_len)

    @classmethod
    def from_positions(cls, position_ids, head_dim: int = 128, theta: float = 1_000_000.0,
                       mrope_section=(16, 24, 24), rope_delta: int = 0,
                       prompt_len: int = 0) -> "MropeRope":
        cos, sin = mrope_cos_sin(position_ids, head_dim, theta, mrope_section)
        c, s = to_perseus_table(cos, sin)
        return cls(c, s, rope_delta=rope_delta, prompt_len=prompt_len)

    @classmethod
    def from_prompt(cls, prompt_positions, n_new: int = 0, rope_delta: int | None = None,
                    head_dim: int = 128, theta: float = 1_000_000.0,
                    mrope_section=(16, 24, 24)) -> "MropeRope":
        prompt_positions = np.asarray(prompt_positions, dtype=np.int64)
        prompt_len = prompt_positions.shape[1]
        if rope_delta is None:
            rope_delta = int(prompt_positions.max()) + 1 - prompt_len
        positions = mrope_generation_positions(prompt_positions, n_new, int(rope_delta))
        return cls.from_positions(positions, head_dim=head_dim, theta=theta, mrope_section=mrope_section,
                                  rope_delta=int(rope_delta), prompt_len=prompt_len)

    @property
    def n_positions(self) -> int:
        return self.cos.shape[0]
