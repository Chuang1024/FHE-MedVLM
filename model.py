"""Public toy weights and a dense reference for one next-token prediction."""

import numpy as np


def weights(width):
    if width not in (8, 16):
        raise ValueError("decoder width must be 8 or 16")

    def matrix(n, m):
        scale = 0.7 * np.sqrt(3 / n)
        return rng.uniform(-scale, scale, (n, m))

    def block(d):
        return matrix(d, d), matrix(d, d), matrix(d, d), matrix(d, 2*d), matrix(2*d, d)

    # Both decoders use the same vision tower and attribute classifiers.
    rng = np.random.default_rng(20261214)
    w = dict(patch=matrix(12, 8), pos=rng.uniform(-0.1, 0.1, (64, 8)),
             vision=block(8), heads=[matrix(8, 4) for _ in range(2)])
    rng = np.random.default_rng(20261214 + width)
    w.update(visual=matrix(8, width), attr=[matrix(4, width) for _ in range(2)],
             embed=rng.uniform(-0.5, 0.5, (32, width)),
             tpos=rng.uniform(-0.1, 0.1, (26, width)), text=block(width),
             out=matrix(width, 32))
    w["embed"][0] = 0
    return w


def inputs(w, image, tokens):
    """Client preprocessing. Each group of four patches forms a pooling window."""
    if image.shape != (16, 16, 3) or not np.all(np.abs(image) <= 1):
        raise ValueError("expected a 16x16 RGB image in [-1, 1]")
    if len(tokens) > 7 or any(not isinstance(t, (int, np.integer)) or not 2 <= t < 32
                              for t in tokens):
        raise ValueError("expected up to seven token IDs in [2, 31]")
    ids = [0] * (7 - len(tokens)) + [int(t) for t in tokens] + [1]
    patches = image.reshape(4, 2, 2, 4, 2, 2, 3).transpose(0, 3, 1, 4, 2, 5, 6)
    return patches.reshape(64, 12), w["embed"][ids]


def _block(x, params):
    wq, wk, wv, up, down = params
    heads = []
    for q, k, v in zip(*(np.hsplit(x @ w, 2) for w in (wq, wk, wv))):
        scores = q @ k.T / q.shape[1]
        a = (1 + scores - scores.mean(axis=1, keepdims=True)) / len(x)
        heads.append(a @ v)
    h = x + np.hstack(heads)
    return h + np.square(h @ up) @ down


def reference(w, patches, text):
    h = _block(patches @ w["patch"] + w["pos"], w["vision"])
    visual = h.reshape(16, 4, 8).mean(axis=1) @ w["visual"]
    attrs = [h.mean(axis=0) @ a @ b for a, b in zip(w["heads"], w["attr"])]
    x = np.vstack([visual, *attrs, text]) + w["tpos"]
    return _block(x, w["text"])[-1] @ w["out"]
