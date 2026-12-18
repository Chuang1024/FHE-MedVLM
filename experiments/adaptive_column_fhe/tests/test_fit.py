"""Unit tests for the SiLU/RMSNorm fitting and plaintext mirror (CPU only)."""
from __future__ import annotations

import unittest

import numpy as np

from experiments.adaptive_column_fhe import fit as fitlib
from experiments.adaptive_column_fhe import layout, spec


class SiluFitTests(unittest.TestCase):
    def test_single_package_fit(self):
        r = 3.0
        pack = fitlib.fit_silu_package(np.array([[-r, -1.0, 0.0, 1.0, r]]), 8, r=r)
        x = np.linspace(-r, r, 2001)
        got = fitlib.eval_silu_package(x, pack)
        want = fitlib._silu_exact(x)
        self.assertLess(float(np.max(np.abs(got - want))), 2e-3)
        self.assertEqual(pack["R"], r)

    def test_silu_packages_3d_and_2d(self):
        rng = np.random.default_rng(5)
        x = rng.standard_normal((2, 3, 8)) * 1.5
        packs = [fitlib.fit_silu_package(x[..., k * 4:(k + 1) * 4], 6) for k in range(2)]
        got = fitlib.eval_silu_packages(x, packs, 4)
        ref = np.concatenate([
            fitlib.eval_silu_package(x[..., k * 4:(k + 1) * 4], packs[k]) for k in range(2)
        ], axis=-1)
        np.testing.assert_allclose(got, ref, atol=1e-14)
        x2 = x.reshape(-1, 8)
        np.testing.assert_allclose(fitlib.eval_silu_packages(x2, packs, 4),
                                   got.reshape(-1, 8), atol=1e-14)

    def test_rsqrt_cheb_and_newton(self):
        z = np.linspace(0.02, 0.8, 5000)
        c = fitlib.cheb_fit_rsqrt(0.018, 0.82, 15)
        e0 = fitlib.rsqrt_relative_error(z, c, 0.018, 0.82)
        self.assertLess(e0, 1e-2)
        r = fitlib.cheb_eval(c, z, 0.018, 0.82)
        r = r * (3.0 - z * r * r) / 2.0
        e1 = float(np.max(np.abs(r - 1.0 / np.sqrt(z)) / (1.0 / np.sqrt(z))))
        self.assertLess(e1, e0)
        self.assertLess(e1, 2e-4)


class MirrorTests(unittest.TestCase):
    def _toy(self, seed=9):
        rng = np.random.default_rng(seed)
        w = {
            "norm2": rng.uniform(0.5, 1.5, 16),
            "gate_w": rng.standard_normal((16, 16)) * 0.2,
            "gate_b": rng.standard_normal(16) * 0.1,
            "up_w": rng.standard_normal((16, 16)) * 0.2,
            "up_b": rng.standard_normal(16) * 0.1,
            "down_w": rng.standard_normal((16, 16)) * 0.2,
            "down_b": rng.standard_normal(16) * 0.1,
        }
        x = rng.standard_normal((3, 16)) * 0.5
        return x, w

    def test_ffn_mirror_matches_exact_when_degrees_high(self):
        x, w = self._toy()
        ex = layout.ffn_exact(x, w)
        # one 16-channel package, high degree approximation
        r = float(np.abs(ex["G"]).max()) * 1.02
        pack = fitlib.fit_silu_package(ex["G"], 16, r=r)
        res = fitlib.eval_ffn_with_packages(x, w, np.arange(16), [pack], 16)
        ferr = layout.error_metrics(res["F"], ex["F"])
        yerr = layout.error_metrics(res["Y"], ex["Y"])
        self.assertLess(ferr["rel_l2"], 1e-2)
        self.assertLess(yerr["rel_l2"], 1e-2)

    def test_rms_plan_improves_with_newton(self):
        x, w = self._toy()
        ex = layout.ffn_exact(x, w)
        z = np.mean(x * x, axis=-1) + spec.EPS
        zmin, zmax = float(z.min()) * 0.98, float(z.max()) * 1.02
        c = fitlib.cheb_fit_rsqrt(zmin, zmax, 15)
        packs = [fitlib.fit_silu_package(ex["G"], 12, r=float(np.abs(ex["G"]).max()) * 1.02)]
        base = {"coeffs": c, "zmin": zmin, "zmax": zmax, "newton": 0}
        newton = {"coeffs": c, "zmin": zmin, "zmax": zmax, "newton": 1}
        r0 = fitlib.eval_ffn_with_packages(x, w, np.arange(16), packs, 16, rms_plan=base)
        r1 = fitlib.eval_ffn_with_packages(x, w, np.arange(16), packs, 16, rms_plan=newton)
        e0 = layout.error_metrics(r0["Y"], ex["Y"])["rel_l2"]
        e1 = layout.error_metrics(r1["Y"], ex["Y"])["rel_l2"]
        self.assertLess(e1, e0)


if __name__ == "__main__":
    unittest.main()
