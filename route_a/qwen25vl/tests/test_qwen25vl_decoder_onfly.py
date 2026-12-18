"""Offline validation of the per-block decoder PCMM metadata/build helpers.

The point: under 120 GiB we cannot materialise 64 blocks of Wd (58.1 GiB) plus
planes/pins (~174 GiB).  The on-the-fly driver needs metadata-only `PcmmLinear`
stubs whose `(n_in, n_out, nW, w_scale)` match what a real `PcmmLinear.encode`
of the same block produces.  This test checks that equivalence on the mini
geometry (pure NumPy; no Perseus session, no torch).
"""
from __future__ import annotations

import unittest

import numpy as np

from route_a.qwen25vl import decoder_onfly, mapping
from route_a.qwen25vl.spec import DECODER, DecoderGeometry

MINI = DecoderGeometry(N=32, nch=8, hid=64, dim=40, H=16, H_real=10, E=64, E_real=40,
                       head_real=4, G=5)
# keep the import local so the pure tests do not require Perseus when it is absent
try:
    from perseus.impl.pcmm import PcmmLinear
except Exception:  # pragma: no cover - workstation without perseus._pc
    PcmmLinear = None


def _raw(g, seed=0):
    rng = np.random.default_rng(seed)
    H, Hk, dh, d = g.H_real, g.H_real // g.G, g.d_head_real, g.dim
    return dict(
        q_w=rng.standard_normal((H * dh, d)), k_w=rng.standard_normal((Hk * dh, d)),
        v_w=rng.standard_normal((Hk * dh, d)), o_w=rng.standard_normal((d, H * dh)),
        q_b=rng.standard_normal(d), k_b=rng.standard_normal(Hk * dh), v_b=rng.standard_normal(Hk * dh),
        gate_w=rng.standard_normal((g.E_real, d)), up_w=rng.standard_normal((g.E_real, d)),
        down_w=rng.standard_normal((d, g.E_real)),
        gamma1=1.0 + 0.1 * rng.standard_normal(d), gamma2=1.0 + 0.1 * rng.standard_normal(d),
    )


class TestDecoderOnfly(unittest.TestCase):
    def test_full_shapes_and_pcmm_bytes(self):
        g = DECODER
        nch = g.nch
        shapes = {
            "qkv": (g.Kh * nch, 2 * g.Kkv * nch + g.Ka * nch),
            "out": (g.Ka * nch, g.Kh * nch),
            "gate_up": (g.Kh * nch, 2 * g.Ep),
            "down": (g.Ep, g.Kh * nch),
        }
        self.assertEqual(shapes, {"qkv": (5120, 7168), "out": (5120, 5120),
                                  "gate_up": (5120, 55296), "down": (27648, 5120)})
        tot = sum(a * b for a, b in shapes.values())
        self.assertEqual(tot, 487_587_840)          # params per block (padded)
        self.assertAlmostEqual(tot * 2 / 1e9, 0.9752, places=3)   # 16-bit planes GB/block
        self.assertAlmostEqual(tot * 2 * 64 / 1e9, 62.41, places=1)  # 64 blocks

    @unittest.skipIf(PcmmLinear is None, "perseus.impl.pcmm not importable")
    def test_meta_w_scale_matches_encode(self):
        g = MINI
        for seed in (0, 1, 2):
            r = _raw(g, seed)
            dx = 0.5 + 0.25 * (seed + 1)
            ax = 4.0 + seed
            qf = 1.0
            res = mapping.decoder_block_matrices(
                q_w=r["q_w"], k_w=r["k_w"], v_w=r["v_w"], q_b=r["q_b"], k_b=r["k_b"], v_b=r["v_b"],
                o_w=r["o_w"], gate_w=r["gate_w"], up_w=r["up_w"], down_w=r["down_w"],
                gamma1=r["gamma1"], gamma2=r["gamma2"], descale1=dx, descale2=dx, act_xmax=ax,
                q_fold=qf, geom=g)
            w = decoder_onfly.trim_block_matrices(res, g)
            meta = decoder_onfly.decoder_linear_meta(
                r["q_w"], r["k_w"], r["v_w"], r["o_w"], r["gate_w"], r["up_w"], r["down_w"],
                r["gamma1"], r["gamma2"], dx, dx, ax, qf, geom=g)
            sc = mapping.DECODER_SCALES
            for name in ("qkv", "out", "gate_up", "down"):
                bias = res["qkv_b"] if name == "qkv" else None
                lin = PcmmLinear.encode(w[name], g.t, sc[name], bias, shift=0, name=f"b0.{name}", wbits=16)
                m = meta[name]
                self.assertEqual((lin.n_in, lin.n_out), (m["n_in"], m["n_out"]), name)
                self.assertEqual(lin.Wd.shape[0], m["nW"], name)
                self.assertAlmostEqual(lin.w_scale, m["w_scale"], places=6,
                                       msg=f"{name}: encode w_scale {lin.w_scale} vs meta {m['w_scale']}")
                # the encoded planes match the trimmed mapping matrix
                re = decoder_onfly.w_scale_for(
                    decoder_onfly.decoder_linear_maxabs(
                        r["q_w"], r["k_w"], r["v_w"], r["o_w"], r["gate_w"], r["up_w"], r["down_w"],
                        r["gamma1"], r["gamma2"], dx, dx, ax, qf)[name], sc[name])
                self.assertEqual(re, lin.w_scale)
                self.assertLessEqual(np.abs(w[name]).max() * sc[name] * lin.w_scale, 32639.0)

    def test_stub_shape_contract(self):
        """A metadata stub must satisfy the only Wd use in session_specs: .shape[0] == nW."""
        nw = decoder_onfly.w_nplanes(16)
        self.assertEqual(nw, 2)
        stub = np.empty((nw, 0, 0), dtype=np.int8)
        self.assertEqual(stub.shape[0], 2)
        # 16-bit top: min(2^15-1, 127*(256^2-1)//255) = 32639
        self.assertEqual(decoder_onfly._top(16), 32639)
        self.assertEqual(decoder_onfly._top(8), 127)
        ws = decoder_onfly.w_scale_for(1.0, 0.25)
        self.assertEqual(ws, 2.0 ** 17)             # 32639/0.25 = 130556 -> floor(log2)=17


if __name__ == "__main__":
    unittest.main()
