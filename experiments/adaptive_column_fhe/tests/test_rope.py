import unittest
import numpy as np
from perseus.impl.ops import NumpyOps

from route_a.qwen25vl.positions import window_plan, vision_rope_angles
from experiments.adaptive_column_fhe import block0_rope as br, layout, spec


class RopeGadgetTests(unittest.TestCase):
    def setUp(self):
        self.ops = NumpyOps()
        self.plan = window_plan((1, 16, 16), 2, 14, 112)

    def test_window_permutation_matches_patch_order(self):
        order = np.asarray(self.plan.patch_order)
        x = np.tile(np.arange(spec.M, dtype=np.float64), spec.P)
        y = br.window_permute(self.ops, x)
        self.assertTrue(np.array_equal(y[:spec.M].astype(int), order))
        for l in range(spec.P):
            self.assertTrue(np.array_equal(y[l * spec.M:(l + 1) * spec.M], y[:spec.M]))

    def test_rope_pack_matches_reference(self):
        rng = np.random.default_rng(7)
        h = rng.normal(size=(spec.M, br.HEAD_DIM))
        x = np.zeros(spec.S)
        for l in range(br.HEAD_DIM):
            x[l * spec.M:(l + 1) * spec.M] = h[:, l]
        cos, sin = vision_rope_angles(self.plan.coords, head_dim=br.HEAD_DIM, theta=10000.0)
        rot = np.concatenate([-h[:, 40:], h[:, :40]], axis=1)
        ref = h * cos + rot * sin
        rm = br.rope_masks(self.plan.coords)
        out = br.rope_pack(self.ops, x, rm)
        got = np.stack([out[l * spec.M:(l + 1) * spec.M] for l in range(br.HEAD_DIM)], axis=1)
        np.testing.assert_allclose(got, ref, atol=1e-12, rtol=0)

    def test_padded_qkv_layout(self):
        rng = np.random.default_rng(3)
        qkv = rng.normal(size=(spec.M, 3840))
        p = br.pad_qkv(qkv)
        self.assertEqual(p.shape, (spec.M, br.QKV_PACKS * br.PAD_DIM))
        h = p.reshape(spec.M, 3, br.HEADS, br.PAD_DIM)
        np.testing.assert_array_equal(h[:, 0, :, :80], qkv[:, :1280].reshape(spec.M, 16, 80))
        np.testing.assert_array_equal(h[:, 1, :, :80], qkv[:, 1280:2560].reshape(spec.M, 16, 80))
        np.testing.assert_array_equal(h[:, 2, :, :80], qkv[:, 2560:].reshape(spec.M, 16, 80))
        self.assertEqual(float(np.abs(h[:, :, :, 80:]).max()), 0.0)


if __name__ == "__main__":
    unittest.main()
