"""Lingshu still-image and decoder K projection layouts for encrypted dot products."""
from pathlib import Path

import numpy as np

from .weights import WIDTH

STRIDE = 1024   # one 3 x 14 x 14 still patch padded to a power of two
STEPS = [1 << i for i in range(STRIDE.bit_length() - 1)]
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


def make_rgb(side, path: Path | None):
    if side % 28 or not 28 <= side <= 448:
        raise ValueError('side must be a multiple of 28 in [28,448]')
    if path is None:
        return np.random.default_rng(321).integers(0, 256, (side, side, 3), dtype=np.uint8)
    if path.suffix.lower() == '.npy':
        return np.load(path, allow_pickle=False)
    from PIL import Image
    with Image.open(path) as im:
        return np.asarray(im.convert('RGB'))


def patches(rgb, side):
    if rgb.shape != (side, side, 3) or rgb.dtype != np.uint8 or side % 28:
        raise ValueError('provide a fixed side x side RGB uint8 image, no implicit resizing')
    x = (rgb.astype(np.float32) / 255 - MEAN) / STD
    g = side // 28
    # Spatial merge group, then 2x2 within-group order, then C,H,W.
    return x.reshape(g, 2, 14, g, 2, 14, 3).transpose(
        0, 3, 1, 4, 6, 2, 5).reshape(-1, WIDTH // 2)


def reference(x, store, channels):
    if store.stage == 'k0':
        y = np.empty((len(x), channels))
        for i in range(0, channels, 32):
            w = store.get(i, min(32, channels-i))
            y[:, i:i+len(w)] = x @ w.astype(np.float64).T + store.bias[i:i+len(w)]
        return y
    # Independent oracle uses the original 3x2x14x14 kernel and two frames.
    frames = np.repeat(x.reshape(len(x), 3, 1, 14, 14), 2, axis=2)
    frames = frames.reshape(len(x), WIDTH).astype(np.float64)
    out = np.empty((len(x), channels))
    for i in range(0, channels, 32):
        w = store.get(i, min(32, channels-i))
        out[:, i:i+len(w)] = frames @ w.astype(np.float64).T
    return out


def lanes(slots):
    if slots < STRIDE or slots % STRIDE:
        raise ValueError('slots must be a positive multiple of 1024')
    return slots // STRIDE


def chunks(stage):
    return {'patch': 1, 'k0': 5}[stage]


def encode_input(row, slots):
    for i in range(0, len(row), STRIDE):
        part = row[i:i+STRIDE]
        v = np.zeros((lanes(slots), STRIDE))
        v[:, :len(part)] = part
        yield v.ravel()


def tiles(store, slots, channels):
    n = lanes(slots)
    for i in range(0, channels, n):
        rows = store.get(i, min(n, channels-i)).astype(np.float64)
        if store.stage == 'patch':
            # The still processor repeats a frame. Fold public coefficients.
            fold = rows.reshape(len(rows), 3, 2, 14, 14).sum(axis=2)
            rows = fold.reshape(len(rows), -1)
        count = chunks(store.stage)
        v = np.zeros((n, count * STRIDE))
        v[:len(rows), :rows.shape[1]] = rows
        yield v.reshape(n, count, STRIDE).transpose(1, 0, 2).reshape(count, slots)


def bias_tile(store, i, slots, channels):
    if store.bias is None:
        return None
    b = np.zeros(slots)
    rows = store.bias[i:min(i + lanes(slots), channels)]
    b[:len(rows)*STRIDE:STRIDE] = rows
    return b


def unpack(values, count):
    return np.asarray(values).real[::STRIDE][:count].copy()
