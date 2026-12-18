"""Unit tests for the column layout, diagonals and BSGS simulation (CPU only)."""
from __future__ import annotations

import unittest

import numpy as np

from experiments.adaptive_column_fhe import layout, spec


class PackingTests(unittest.TestCase):
    def test_slot_semantics_and_roundtrip(self):
        rng = np.random.default_rng(7)
        m, p, c = 4, 4, 6
        x = rng.standard_normal((m, c))
        vecs, meta = layout.pack_columns(x, m, p)
        self.assertEqual(meta["packs"], 2)
        self.assertEqual(meta["padding_columns"], 2)
        for i in range(meta["packs"]):
            for l in range(p):
                for t in range(m):
                    col = i * p + l
                    want = x[t, col] if col < c else 0.0
                    self.assertAlmostEqual(vecs[i, l * m + t], want, places=14)
        back = layout.unpack_columns(vecs, m, p, c)
        np.testing.assert_allclose(back, x, atol=1e-14)
        mask = layout.pack_mask(c, m, p)
        self.assertEqual(int(mask.sum()), m * c)
        np.testing.assert_array_equal(mask.reshape(-1), np.repeat(
            np.concatenate([np.ones(c, bool), np.zeros(2, bool)]), m))

    def test_diagonal_repetition(self):
        m, p = 3, 2
        wp = np.arange(24, dtype=float).reshape(4, 6)  # 2 out packs, 3 in packs
        d = layout.diagonal_vector(wp, 1, 0, 1, m, p)
        for t in range(m):
            for l in range(p):
                self.assertEqual(d[l * m + t], wp[p + l, (l + 1) % p])
        # every row t of a pack is identical
        np.testing.assert_array_equal(d.reshape(p, m)[:, 0], d.reshape(p, m)[:, 1])


class LinearTests(unittest.TestCase):
    def test_impulse(self):
        rng = np.random.default_rng(11)
        m, p, b = 8, 4, 2
        c_in, c_out = 8, 8
        w = rng.standard_normal((c_out, c_in))
        bias = rng.standard_normal(c_out)
        x = np.zeros((m, c_in))
        x[3, 5] = 1.0
        vecs, _ = layout.pack_columns(x, m, p)
        direct, _ = layout.simulate_direct(vecs, w, bias, m, p)
        bsgs, _ = layout.simulate_bsgs(vecs, w, bias, m, p, b)
        ref = x @ w.T + bias
        np.testing.assert_allclose(layout.unpack_columns(direct, m, p, c_out), ref, atol=1e-12)
        np.testing.assert_allclose(layout.unpack_columns(bsgs, m, p, c_out), ref, atol=1e-12)

    def test_asymmetric_dense_and_padding(self):
        rng = np.random.default_rng(12)
        m, p, b = 8, 4, 2
        c_in, c_out = 5, 6
        w = rng.standard_normal((c_out, c_in))
        bias = rng.standard_normal(c_out)
        x = rng.standard_normal((m, c_in))
        vecs, _ = layout.pack_columns(x, m, p)
        direct, _ = layout.simulate_direct(vecs, w, bias, m, p)
        bsgs, _ = layout.simulate_bsgs(vecs, w, bias, m, p, b)
        ref = x @ w.T + bias
        np.testing.assert_allclose(layout.unpack_columns(direct, m, p, c_out), ref, atol=1e-12)
        np.testing.assert_allclose(layout.unpack_columns(bsgs, m, p, c_out), ref, atol=1e-12)

    def test_bsgs_matches_direct_and_counts(self):
        rng = np.random.default_rng(13)
        m, p = 6, 8
        b = 4
        c_in, c_out = 16, 16
        w = rng.standard_normal((c_out, c_in))
        x = rng.standard_normal((m, c_in))
        vecs, _ = layout.pack_columns(x, m, p)
        direct, dcount = layout.simulate_direct(vecs, w, None, m, p)
        got, count = layout.simulate_bsgs(vecs, w, None, m, p, b)
        np.testing.assert_allclose(np.stack(direct), np.stack(got), atol=1e-11)
        self.assertEqual(count["mults"], 2 * 2 * 8)
        self.assertEqual(count["mults"], dcount["mults"])
        self.assertEqual(count["rotations"], 2 * (b - 1) + 2 * (p // b - 1))
        self.assertEqual(count["diagonals"], count["mults"])

    def test_bsgs_rejects_non_dividing_baby(self):
        with self.assertRaises(ValueError):
            layout.bsgs_schedule(8, 3, 4)

    def test_pure_column_example(self):
        # Task book example: [1,3,7,9] * 5 + [2,4,8,10] * 6 = [17,39,83,105].
        x = np.array([[1.0, 2.0], [3.0, 4.0], [7.0, 8.0], [9.0, 10.0]])
        w = np.array([[5.0, 6.0], [5.0, 6.0]])
        y, count = layout.simulate_pure_column(x, w, None, m=4)
        ref = np.array([[17.0, 17.0], [39.0, 39.0], [83.0, 83.0], [105.0, 105.0]])
        np.testing.assert_array_equal(y, ref)
        self.assertEqual(count["rotations"], 0)
        self.assertEqual(count["mults"], 4)

    def test_pure_column_matches_hybrid(self):
        rng = np.random.default_rng(14)
        m, p = 8, 4
        x = rng.standard_normal((m, 8))
        w = rng.standard_normal((8, 8))
        b = rng.standard_normal(8)
        pure, _ = layout.simulate_pure_column(x, w, b, m)
        ref = x @ w.T + b
        np.testing.assert_allclose(pure, ref, atol=1e-12)
        vecs, _ = layout.pack_columns(x, m, p)
        hyb, _ = layout.simulate_bsgs(vecs, w, b, m, p, 2)
        np.testing.assert_allclose(layout.unpack_columns(hyb, m, p, 8), ref, atol=1e-12)


class ScheduleTests(unittest.TestCase):
    def test_production_schedule(self):
        s = layout.bsgs_schedule(spec.P, spec.B_DEFAULT, spec.M)
        self.assertEqual(s["rotation_steps"], sorted(
            [256, 512, 768, 1024, 1280, 1536, 1792] +
            [2048 * g for g in range(1, 16)]))
        self.assertEqual(len(s["rotation_steps"]), 22)
        self.assertIn(16384, s["rotation_steps"])  # RMSNorm ladder
        self.assertEqual(s["rotations"], 7 + 15)
        self.assertEqual(spec.check_geometry()["exact_no_padding"], True)
        self.assertEqual((spec.I_PACKS, spec.H_PACKS, spec.O_PACKS), (10, 27, 10))
        self.assertEqual(spec.M * spec.P, spec.S)

    def test_term_count(self):
        terms = (spec.I_PACKS * spec.H_PACKS * spec.P +
                 spec.I_PACKS * spec.H_PACKS * spec.P +
                 spec.H_PACKS * spec.O_PACKS * spec.P)
        self.assertEqual(terms, 103680)


class FfnReferenceTests(unittest.TestCase):
    def _toy(self, seed=3):
        rng = np.random.default_rng(seed)
        m, inp, hid, out = 4, 8, 8, 8
        w = {
            "norm2": rng.uniform(0.5, 1.5, inp),
            "gate_w": rng.standard_normal((hid, inp)) * 0.1,
            "gate_b": rng.standard_normal(hid) * 0.1,
            "up_w": rng.standard_normal((hid, inp)) * 0.1,
            "up_b": rng.standard_normal(hid) * 0.1,
            "down_w": rng.standard_normal((out, hid)) * 0.1,
            "down_b": rng.standard_normal(out) * 0.1,
        }
        x = rng.standard_normal((m, inp))
        return x, w

    def test_exact_and_permutation_equivalence(self):
        x, w = self._toy()
        base = layout.ffn_exact(x, w)
        order = np.array([3, 0, 7, 2, 5, 1, 6, 4])
        perm = layout.ffn_exact(x, w, order=order)
        np.testing.assert_allclose(perm["Y"], base["Y"], atol=1e-13)
        np.testing.assert_allclose(perm["F"], base["F"], atol=1e-13)
        # reordered gate rows equal the original rows at `order`
        np.testing.assert_allclose(perm["G"], base["G"][:, order], atol=1e-14)
        np.testing.assert_allclose(perm["Z"], base["Z"], atol=1e-14)

    def test_rmsnorm(self):
        rng = np.random.default_rng(4)
        x = rng.standard_normal((5, 16)) * 2.0
        gamma = rng.uniform(0.5, 1.5, 16)
        y = layout.rmsnorm(x, gamma)
        np.testing.assert_allclose(
            np.mean((y / gamma) ** 2, axis=-1), 1.0 - spec.EPS / (np.mean(x * x, axis=-1) + spec.EPS),
            atol=1e-12)

    def test_error_metrics(self):
        a = np.array([1.0, 2.0, 3.0])
        m = layout.error_metrics(a + np.array([0.01, 0.0, 0.0]), a)
        self.assertGreater(m["rel_l2"], 0)
        self.assertAlmostEqual(m["max_abs"], 0.01)
        self.assertEqual(m["nonfinite"], 0)
        bad = layout.error_metrics(np.array([1.0, np.nan, 3.0]), a)
        self.assertEqual(bad["nonfinite"], 1)
        self.assertFalse(bad["all_finite"])


if __name__ == "__main__":
    unittest.main()
