"""Circuit-level tests on the NumPy ops mirror (CPU only)."""
from __future__ import annotations

import unittest

import numpy as np

from experiments.adaptive_column_fhe import circuit, fit as fitlib, layout, spec

try:
    from perseus.impl.ops import NumpyOps
except Exception:  # pragma: no cover
    NumpyOps = None


@unittest.skipIf(NumpyOps is None, "perseus package not on PYTHONPATH")
class CircuitTests(unittest.TestCase):
    def test_diagonal_batch_matches_loop(self):
        rng = np.random.default_rng(21)
        m, p, b = 4, 8, 2
        w = rng.standard_normal((2 * p, 3 * p))
        idx = [0, 2]
        for g in range(p // b):
            batch = circuit.diagonal_batch(w, 1, idx, g, b, m, p)
            for ii, i in enumerate(idx):
                for j in range(b):
                    r = g * b + j
                    want = layout.rotate_left(layout.diagonal_vector(w, 1, i, r, m, p), -g * b * m)
                    np.testing.assert_allclose(batch[ii, j], want, atol=1e-14)

    def test_linear_output_bsgs(self):
        ops = NumpyOps()
        rng = np.random.default_rng(22)
        m, p, b = 4, 8, 2
        c_in, c_out = 16, 16
        w = rng.standard_normal((c_out, c_in))
        bias = rng.standard_normal(c_out)
        x = rng.standard_normal((m, c_in))
        vecs, _ = layout.pack_columns(x, m, p)
        baby = circuit.baby_rotations(ops, list(vecs), b, m)
        outs = [circuit.linear_output(ops, baby, w, bias, o, list(range(2)), b, m, p)
                for o in range(2)]
        got = layout.unpack_columns(outs, m, p, c_out)
        np.testing.assert_allclose(got, x @ w.T + bias, atol=1e-11)

    def test_rmsnorm_packs(self):
        ops = NumpyOps()
        rng = np.random.default_rng(23)
        m, p = 4, 8
        c = 16
        x = rng.standard_normal((m, c)) * 0.7
        gamma = np.ones(c)
        vecs, _ = layout.pack_columns(x, m, p)
        z = np.mean(x * x, axis=-1) + spec.EPS
        zmin, zmax = float(z.min()) * 0.95, float(z.max()) * 1.05
        coeffs = fitlib.cheb_fit_rsqrt(zmin, zmax, 20)
        plan = {"eps": spec.EPS, "mean_features": c, "zmin": zmin, "zmax": zmax,
                "coeffs": coeffs, "newton": 1}
        got, r = circuit.rmsnorm_packs(ops, list(vecs), plan, m, p)
        z_ref = x / np.sqrt(z[:, None])
        got_x = layout.unpack_columns(got, m, p, c)
        np.testing.assert_allclose(got_x, z_ref, atol=5e-4, rtol=5e-4)

    def test_silu_pack_scaled(self):
        ops = NumpyOps()
        rng = np.random.default_rng(24)
        m, p = 4, 8
        g = rng.standard_normal((m * p,)) * 1.3
        pack = fitlib.fit_silu_package(g.reshape(m, p), 12, r=float(np.abs(g).max()) * 1.05)
        ys = g / pack["R"]
        got = circuit.silu_pack(ops, ys, pack)
        want = fitlib.eval_silu_package(g, pack) / pack["R"]
        np.testing.assert_allclose(got, want, atol=1e-12)
        exact = fitlib._silu_exact(g) / pack["R"]
        self.assertLess(float(np.max(np.abs(got - exact))), 5e-3)

    def test_scaled_weights_reconstruct_exact_ffn(self):
        # algebra of the 1/R and R^2 folding used by the circuit
        rng = np.random.default_rng(25)
        m, inp, hid, out = 3, 8, 256, 8
        w = {
            "norm2": rng.uniform(0.5, 1.5, inp),
            "gate_w": rng.standard_normal((hid, inp)) * 0.2,
            "gate_b": rng.standard_normal(hid) * 0.1,
            "up_w": rng.standard_normal((hid, inp)) * 0.2,
            "up_b": rng.standard_normal(hid) * 0.1,
            "down_w": rng.standard_normal((out, hid)) * 0.2,
            "down_b": rng.standard_normal(out) * 0.1,
        }
        x = rng.standard_normal((m, inp)) * 0.5
        ex = layout.ffn_exact(x, w)
        order = np.arange(hid)
        radii = rng.uniform(1.0, 4.0, hid // spec.P)
        we = circuit.effective_weights(w, order, radii)
        # circuit RMSNorm output excludes gamma (folded into Gate/Up weights)
        z = ex["Z"] / w["norm2"][None, :]
        gs = z @ we["gate_w"].T + we["gate_b"]
        us = z @ we["up_w"].T + we["up_b"]
        r = np.repeat(radii, spec.P)[None, :]
        silu_s = layout.silu(gs * r) / r
        f = (silu_s * us) @ we["down_w"].T + we["down_b"]
        np.testing.assert_allclose(f, ex["F"], atol=1e-12)


if __name__ == "__main__":
    unittest.main()
