"""Single-key, leveled CKKS. Each ciphertext stores one channel in 64 slots."""

from functools import reduce

import numpy as np

VISUAL = np.arange(0, 64, 4)
ATTR = [1, 2]
TEXT = [3, 5, 6, 7, 9, 10, 11, 13]
OUTPUT = (TEXT[-1] - np.arange(32)) % 64
ROTATIONS = [1, 2, 4, 8, 16, 32]


def scatter(rows, slots):
    out = np.zeros((64, rows.shape[1]))
    out[slots] = rows
    return out


class Evaluator:
    """Only the public model, crypto context and evaluation keys are needed."""

    def __init__(self, cc):
        self.cc = cc

    def linear(self, x, matrix, slots=None):
        def product(c, a):
            if slots is None:
                return self.cc.EvalMult(c, float(a))
            coeff = np.zeros(64)
            coeff[slots] = a
            pt = self.cc.MakeCKKSPackedPlaintext(coeff, 1, c.GetLevel())
            return self.cc.EvalMult(c, pt)

        return [reduce(self.cc.EvalAdd, (product(c, a) for c, a in zip(x, col, strict=True)))
                for col in matrix.T]

    def positions(self, x, pos):
        return [self.cc.EvalAdd(c, self.cc.MakeCKKSPackedPlaintext(
                    p.copy(), c.GetNoiseScaleDeg(), c.GetLevel()))
                for c, p in zip(x, pos.T, strict=True)]

    def sum_slots(self, x, steps=ROTATIONS):
        for step in steps:
            x = self.cc.EvalAdd(x, self.cc.EvalRotate(x, step))
        return x

    def block(self, x, params, length):
        cc = self.cc
        wq, wk, wv, up, down = params
        h = len(x) // 2
        q = self.linear(x, wq / (length * h))
        k = self.linear(x, wk)
        v = self.linear(x, wv / length)
        # Center keys before forming the small per-head K^T V matrix.
        kc = [cc.EvalSub(cc.EvalMult(c, float(length)), self.sum_slots(c)) for c in k]
        residual = []
        for j, value in enumerate(v):
            start = (j // h) * h
            y = self.sum_slots(value)
            for i in range(start, start + h):
                cross = self.sum_slots(cc.EvalMult(kc[i], value))
                y = cc.EvalAdd(y, cc.EvalMult(q[i], cross))
            residual.append(cc.EvalAdd(x[j], y))
        hidden = [cc.EvalSquare(c) for c in self.linear(residual, up)]
        return list(map(cc.EvalAdd, residual, self.linear(hidden, down)))

    def forward(self, w, patches, text):
        cc = self.cc
        x = self.positions(self.linear(patches, w["patch"]), w["pos"])
        h = self.block(x, w["vision"], 64)
        pooled = [self.sum_slots(c, (1, 2)) for c in h]
        visual = self.linear(pooled, w["visual"] / 4, VISUAL)
        total = [self.sum_slots(c) for c in h]
        fused = list(map(cc.EvalAdd, visual, text))
        for a, b, slot in zip(w["heads"], w["attr"], ATTR, strict=True):
            z = self.linear(total, a / 64)
            fused = list(map(cc.EvalAdd, fused, self.linear(z, b, slot)))
        pos = scatter(w["tpos"], np.r_[VISUAL, ATTR, TEXT])
        decoded = self.block(self.positions(fused, pos), w["text"], 26)
        # Keep only the readout slot and fold all 32 logits into one ciphertext.
        cols = self.linear(decoded, w["out"], TEXT[-1])
        for step in ROTATIONS[:-1]:
            cols = [cc.EvalAdd(a, cc.EvalRotate(b, step))
                    for a, b in zip(cols[::2], cols[1::2])]
        return cols[0]
