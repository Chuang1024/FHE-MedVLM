"""Pure-NumPy reference of the Qwen2.5-VL vision tower (HF transformers 4.51.3).

This is the *plaintext* reference for the Perseus scaffold: exact HF semantics
(stem, window order, 2D RoPE, RMSNorm, SwiGLU, window/full attention, 2x2 merger,
raster restore) without torch.  It works with

* **synthetic weights** (`--synthetic`): deterministic pseudo-random tensors with
  the real shapes; only for structure/plumbing tests, NOT accuracy;
* **real weights** (`--checkpoint DIR`): reads `visual.*` tensors from the official
  safetensors shards via `safetensors` (or Perseus's SafetensorsStore);
* any `get(name)` callable.

Model facts checked against work/route_a/tmp/qwen_ref/modeling_qwen2_5_vl.py:
patch Conv3d folded over its 2 temporal frames, 2D RoPE on (h,w) patch coords,
window order from get_window_index, fullatt blocks [7,15,23,31], RMSNorm eps 1e-6,
SwiGLU with biases, merger ln_q + Linear + exact-erf GELU + Linear, raster restore
by argsort(window_index).

Run:  python -m route_a.qwen25vl.vision_ref --synthetic --layers 2
      python -m route_a.qwen25vl.vision_ref --checkpoint /path/to/ckpt --layers 32 --out ref.npz
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np

from . import manifest
from .mapping import vision_patch_matrix
from .positions import vision_rope_angles, window_plan
from .spec import ModelSpec, load_spec

EPS = 1e-6
THETA = 10000.0


# ── weights ──────────────────────────────────────────────────────────────────────────────────────────────────────────

class SyntheticVisionWeights:
    """Deterministic synthetic weights of the real shapes.

    NOT model weights: values are random with a small scale.  For structure tests
    and for plumbing a fake Perseus capture; never report accuracy from these.
    """

    def __init__(self, spec: ModelSpec | None = None, seed: int = 0, scale: float = 0.02):
        self.spec = spec or load_spec()
        self.seed = int(seed)
        self.scale = float(scale)
        self._shapes = manifest.expected_tensors(self.spec)
        self._cache: dict[str, np.ndarray] = {}

    def _rng(self, name: str):
        h = hashlib.blake2b(f"{self.seed}|{name}".encode(), digest_size=8).digest()
        return np.random.default_rng(int.from_bytes(h, "little"))

    def get(self, name: str) -> np.ndarray:
        if name in self._cache:
            return self._cache[name]
        shape = self._shapes[name]
        rng = self._rng(name)
        if name.endswith("norm1.weight") or name.endswith("norm2.weight") or name.endswith("ln_q.weight"):
            out = 1.0 + 0.05 * rng.standard_normal(shape)
        elif name.endswith(".bias") or name.endswith("proj.bias"):
            out = 0.01 * rng.standard_normal(shape)
        else:
            out = self.scale * rng.standard_normal(shape)
        self._cache[name] = out.astype(np.float64)
        return self._cache[name]

    def __getitem__(self, name: str) -> np.ndarray:
        return self.get(name)


class SafetensorsVisionWeights:
    """Lazy `visual.*` tensor reader for the official checkpoint (safetensors)."""

    def __init__(self, checkpoint: str | os.PathLike, spec: ModelSpec | None = None):
        self.spec = spec or load_spec()
        self.dir = Path(checkpoint)
        idx_path = self.dir / "model.safetensors.index.json"
        if not idx_path.exists():
            raise FileNotFoundError(idx_path)
        self.index = json.loads(idx_path.read_text(encoding="utf-8"))
        self._files: dict[str, object] = {}
        self._cache: dict[str, np.ndarray] = {}

    def _shard(self, shard: str):
        if shard not in self._files:
            try:
                from safetensors import safe_open
            except ImportError as exc:  # pragma: no cover - server env has safetensors
                raise RuntimeError("reading real weights needs safetensors (or pass synthetic)") from exc
            self._files[shard] = safe_open(str(self.dir / shard), framework="numpy")
        return self._files[shard]

    def get(self, name: str) -> np.ndarray:
        if name in self._cache:
            return self._cache[name]
        shard = self.index["weight_map"].get(name)
        if shard is None:
            raise KeyError(name)
        with self._shard(shard) as f:  # noqa: SIM117 - safe_open supports context manager
            arr = np.asarray(f.get_tensor(name), dtype=np.float64)
        self._cache[name] = arr
        return arr

    def __getitem__(self, name: str) -> np.ndarray:
        return self.get(name)


# ── ops ─────────────────────────────────────────────────────────────────────────────────────────────────────────────

def rms_norm(x: np.ndarray, weight: np.ndarray, eps: float = EPS) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * weight


def silu(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return x / (1.0 + np.exp(-np.clip(x, -80.0, 80.0)))


def gelu_erf(x: np.ndarray) -> np.ndarray:
    """Exact erf GELU (`nn.GELU()` default), vectorised over math.erf."""
    x = np.asarray(x, dtype=np.float64)
    erf = np.fromiter((math.erf(v) for v in (x.ravel() / math.sqrt(2.0))), dtype=np.float64, count=x.size)
    return (0.5 * x.ravel() * (1.0 + erf)).reshape(x.shape)


def _rotate_half_80(x: np.ndarray) -> np.ndarray:
    """HF rotate_half on a head dim of 80: pairs d with d+40."""
    return np.concatenate([-x[..., 40:], x[..., :40]], axis=-1)


def _rope2d(q: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    """q: (T, H, 80); cos/sin: (T, 80) -> q*cos + rotate_half(q)*sin (qwen_ref:206-217)."""
    return q * cos[:, None, :] + _rotate_half_80(q) * sin[:, None, :]


def _softmax(s: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(s, axis=axis, keepdims=True)
    e = np.exp(s - m)
    return e / np.sum(e, axis=axis, keepdims=True)


# ── blocks ───────────────────────────────────────────────────────────────────────────────────────────────────────────

def _attn(x, wts, b, cos, sin, full: bool, window: int = 64, taps=None):
    """Bidirectional attention within each window (64) or across all 256 tokens."""
    T = x.shape[0]
    qkv = x @ wts[f"visual.blocks.{b}.attn.qkv.weight"].T + wts[f"visual.blocks.{b}.attn.qkv.bias"]
    q, k, v = np.split(qkv, 3, axis=-1)
    q = q.reshape(T, 16, 80)
    k = k.reshape(T, 16, 80)
    v = v.reshape(T, 16, 80)
    q = _rope2d(q, cos, sin)
    k = _rope2d(k, cos, sin)
    o = np.empty_like(q)
    groups = [np.arange(T)] if full else [np.arange(s, s + window) for s in range(0, T, window)]
    for idx in groups:
        qs = q[idx].transpose(1, 0, 2)             # (H, n, 80)
        ks = k[idx].transpose(1, 0, 2)
        vs = v[idx].transpose(1, 0, 2)
        sc = qs @ ks.transpose(0, 2, 1) / math.sqrt(80.0)
        p = _softmax(sc, axis=-1)
        out = p @ vs                                 # (H, n, 80)
        o[idx] = out.transpose(1, 0, 2)
    o = o.reshape(T, 1280)
    y = o @ wts[f"visual.blocks.{b}.attn.proj.weight"].T + wts[f"visual.blocks.{b}.attn.proj.bias"]
    if taps is not None:
        taps[f"b{b}.attn"] = y.copy()
        taps[f"b{b}.scores"] = sc.copy()
    return y


def _mlp(x, wts, b):
    g = x @ wts[f"visual.blocks.{b}.mlp.gate_proj.weight"].T + wts[f"visual.blocks.{b}.mlp.gate_proj.bias"]
    u = x @ wts[f"visual.blocks.{b}.mlp.up_proj.weight"].T + wts[f"visual.blocks.{b}.mlp.up_proj.bias"]
    h = silu(g) * u
    return h @ wts[f"visual.blocks.{b}.mlp.down_proj.weight"].T + wts[f"visual.blocks.{b}.mlp.down_proj.bias"]


def vision_forward(patch_rows, wts, *, spec: ModelSpec | None = None, layers: int | None = None,
                   merger: bool = True, taps=None, fullatt=None) -> dict:
    """Run the vision tower on 256 patch rows in the processor's patch order.

    ``patch_rows``: (256, 588) = (3,14,14) per patch, 2x2-merge-group order
    (route_a.projection.patches order).  Returns the window-order hidden states,
    the 64 merged tokens in raster order (the sequence the decoder consumes), and
    any requested taps.
    """
    spec = spec or load_spec()
    v = spec.vision
    n_layers = v.depth if layers is None else int(layers)
    plan = window_plan((1, v.scan[0], v.scan[1]), v.merge, v.patch, v.window)
    patch_rows = np.asarray(patch_rows, dtype=np.float64)
    if patch_rows.shape != (plan.n_patches, 3 * v.patch * v.patch):
        raise ValueError(f"patch rows {patch_rows.shape}, expected {(plan.n_patches, 3 * v.patch * v.patch)}")

    # stem: fold the Conv3d kernel over its 2 temporal frames; no bias, no CLS/pos emb
    w_patch = vision_patch_matrix(wts["visual.patch_embed.proj.weight"])   # (1280, 588)
    emb = patch_rows @ w_patch.T                                            # (256, 1280) processor order
    x = emb[plan.patch_order]                                               # window order
    cos, sin = vision_rope_angles(plan.coords, head_dim=v.head_dim, theta=v.rope_theta)

    fullatt = set(v.fullatt if fullatt is None else fullatt)
    for b in range(n_layers):
        n1 = rms_norm(x, wts[f"visual.blocks.{b}.norm1.weight"])
        a = _attn(n1, wts, b, cos, sin, full=(b in fullatt), window=plan.patches_per_window, taps=taps)
        x = x + a
        n2 = rms_norm(x, wts[f"visual.blocks.{b}.norm2.weight"])
        x = x + _mlp(n2, wts, b)
        if taps is not None:
            taps[f"b{b}.out"] = x.copy()

    out = {"window_order": x, "patch_order": plan.patch_order, "reverse_indices": plan.reverse_indices}
    if merger:
        h = rms_norm(x, wts["visual.merger.ln_q.weight"])                  # per patch (1280)
        h = h.reshape(plan.n_groups, 4 * v.hidden)                         # 4 consecutive patches = 1 merged token
        z = h @ wts["visual.merger.mlp.0.weight"].T + wts["visual.merger.mlp.0.bias"]
        z = gelu_erf(z)
        z = z @ wts["visual.merger.mlp.2.weight"].T + wts["visual.merger.mlp.2.bias"]
        out["tokens_window"] = z
        out["tokens_raster"] = z[plan.reverse_indices]                     # HF: hidden_states[argsort(window_index)]
        if taps is not None:
            taps["merger.out"] = z.copy()
    return out


def synthetic_patch_rows(seed: int = 0, n_patches: int = 256, width: int = 588) -> np.ndarray:
    """Fixed synthetic patch rows (unit-variance RGB-like values); NOT a real image."""
    return np.random.default_rng(seed).standard_normal((n_patches, width)) * 0.5


def _as_weights(src, synthetic_seed: int = 0):
    if src is None:
        return SyntheticVisionWeights(seed=synthetic_seed)
    if isinstance(src, (str, os.PathLike)):
        return SafetensorsVisionWeights(src)
    return src


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--checkpoint", default=None, help="checkpoint dir (visual.* tensors) or omit for --synthetic")
    ap.add_argument("--synthetic", action="store_true", help="use deterministic synthetic weights (structure only)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--layers", type=int, default=None)
    ap.add_argument("--no-merger", action="store_true")
    ap.add_argument("--taps", action="store_true")
    ap.add_argument("--patch-rows", default=None, help=".npy of (256,588) patch rows; default synthetic")
    ap.add_argument("--out", default=None, help=".npz to save (tokens_raster, window_order, taps)")
    a = ap.parse_args(argv)
    spec = load_spec()
    if a.synthetic or not a.checkpoint:
        wts = SyntheticVisionWeights(spec, seed=a.seed)
        note = "synthetic-placeholder (structure only, NOT accuracy)"
    else:
        wts = SafetensorsVisionWeights(a.checkpoint, spec)
        note = f"real checkpoint {a.checkpoint}"
    rows = np.load(a.patch_rows) if a.patch_rows else synthetic_patch_rows(seed=a.seed)
    taps = {} if a.taps else None
    res = vision_forward(rows, wts, spec=spec, layers=a.layers, merger=not a.no_merger, taps=taps)
    print(f"[vision_ref] {note}; layers={a.layers or spec.vision.depth}; "
          f"window_order {res['window_order'].shape}; "
          + (f"tokens_raster {res['tokens_raster'].shape}; " if 'tokens_raster' in res else "")
          + f"|x| max {np.abs(res['window_order']).max():.3g}")
    if a.out:
        arrs = {"window_order": res["window_order"]}
        if "tokens_raster" in res:
            arrs["tokens_raster"] = res["tokens_raster"]
        if taps:
            arrs.update({f"tap.{k}": v for k, v in taps.items()})
        np.savez(a.out, **arrs)
        print(f"[vision_ref] wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
