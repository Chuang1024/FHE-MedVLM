import unittest
import numpy as np

from experiments.adaptive_column_fhe import block0_qk as qk, spec


class QKLayoutTests(unittest.TestCase):
    def test_score_diag_layout(self):
        rng = np.random.default_rng(11)
        q = rng.normal(size=(spec.M, 16, 80))
        k = rng.normal(size=(spec.M, 16, 80))
        sc = qk.score_diag_ref(q, k)
        self.assertEqual(sc.shape, (spec.M, 16, 127))
        # valid same-window entries, both directions
        for w in range(4):
            for t in range(0, 64, 7):
                for s in range(0, 64, 9):
                    ta, sa = w * 64 + t, w * 64 + s
                    want = (q[ta] * k[sa]).sum(axis=-1) / np.sqrt(80.0)  # (16,)
                    np.testing.assert_allclose(sc[ta, :, s - t + 63], want, atol=1e-12, rtol=0)
        # invalid pairs stay zero: t=0, r=-1, and t=63, r=+1
        self.assertEqual(float(np.abs(sc[0, :, 62]).max()), 0.0)
        self.assertEqual(float(np.abs(sc[63, :, 64]).max()), 0.0)

    def test_score_masks(self):
        masks = qk.score_masks()
        self.assertEqual(set(masks), set(range(-63, 64)))
        for r, m in masks.items():
            nz = np.nonzero(m)[0]
            cols = nz // spec.M
            self.assertTrue(np.all(cols == r + 63))
            rows = nz % spec.M
            self.assertTrue(np.all(m[nz] == 1.0 / np.sqrt(80.0)))
            if r >= 0:
                self.assertTrue(np.all((rows % 64 + r) <= 63))
            else:
                self.assertTrue(np.all((rows % 64) >= -r))


if __name__ == "__main__":
    unittest.main()
