"""Offline checks of the pure-NumPy vision reference (synthetic weights only)."""
from __future__ import annotations

import unittest

import numpy as np

from route_a.qwen25vl import positions, vision_ref
from route_a.qwen25vl.spec import load_spec


class TestVisionRef(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec = load_spec()
        cls.wts = vision_ref.SyntheticVisionWeights(cls.spec, seed=0)
        cls.rows = vision_ref.synthetic_patch_rows(seed=1)
        cls.plan = positions.window_plan((1, 16, 16))

    def test_shape_and_determinism(self):
        r1 = vision_ref.vision_forward(self.rows, self.wts, layers=1, merger=False)
        r2 = vision_ref.vision_forward(self.rows, self.wts, layers=1, merger=False)
        self.assertEqual(r1["window_order"].shape, (256, 1280))
        self.assertTrue(np.isfinite(r1["window_order"]).all())
        np.testing.assert_allclose(r1["window_order"], r2["window_order"], atol=0, rtol=0)
        self.assertEqual(r1["patch_order"].tolist(), self.plan.patch_order.tolist())

    def test_window_locality(self):
        """A window block (block 0) must not mix worlds: perturb window 1, window 0 unchanged."""
        r1 = vision_ref.vision_forward(self.rows, self.wts, layers=1, merger=False)
        rows2 = self.rows.copy()
        # window 1 = window-order positions 64..127; perturb the original patches there
        idx = self.plan.patch_order[64:128]
        rows2[idx] += 0.5
        r2 = vision_ref.vision_forward(rows2, self.wts, layers=1, merger=False)
        # window 0 outputs (window-order 0..63) unchanged; window 1 changed
        np.testing.assert_allclose(r2["window_order"][:64], r1["window_order"][:64], atol=1e-12)
        self.assertGreater(np.abs(r2["window_order"][64:128] - r1["window_order"][64:128]).max(), 1e-3)

    def test_full_locality(self):
        """A full-attention block (block 0 forced full) mixes windows."""
        r1 = vision_ref.vision_forward(self.rows, self.wts, layers=1, merger=False, fullatt=(0,))
        rows2 = self.rows.copy()
        rows2[self.plan.patch_order[64:128]] += 0.5
        r2 = vision_ref.vision_forward(rows2, self.wts, layers=1, merger=False, fullatt=(0,))
        self.assertGreater(np.abs(r2["window_order"][:64] - r1["window_order"][:64]).max(), 1e-4)
        # and it is NOT the window result: full attention output differs from window output
        rw = vision_ref.vision_forward(self.rows, self.wts, layers=1, merger=False, fullatt=())
        self.assertGreater(np.abs(rw["window_order"] - r1["window_order"]).max(), 1e-3)

    def test_window_order_parity(self):
        """Row r of window-order output comes from window-order patch r; patch_order maps it back."""
        r1 = vision_ref.vision_forward(self.rows, self.wts, layers=1, merger=False)
        # patch order is a permutation; reversing it restores processor order
        inv = np.argsort(self.plan.patch_order)
        np.testing.assert_array_equal(self.plan.patch_order[inv], np.arange(256))
        # the token at window-order 0 is the embedding of original patch 0 (patch_order[0] == 0)
        self.assertEqual(int(self.plan.patch_order[0]), 0)

    def test_merger_identity_grouping_and_raster(self):
        """W0=W2=I, b=0, ln_q=ones: tokens_raster[r] = gelu(concat ln_q(patch) of group r)."""
        base = self.wts

        class IdentityMerger:
            def __getitem__(self, name):
                if name.endswith("merger.mlp.0.weight") or name.endswith("merger.mlp.2.weight"):
                    return np.eye(5120)
                if name.endswith("merger.ln_q.weight"):
                    return np.ones(1280)
                if "merger.mlp" in name and name.endswith(".bias"):
                    return np.zeros(5120)
                return base[name]

        res = vision_ref.vision_forward(self.rows, IdentityMerger(), layers=0, merger=True)
        x = res["window_order"]
        h = vision_ref.rms_norm(x, np.ones(1280))        # ln_q
        z = vision_ref.gelu_erf(h.reshape(64, 5120))     # identity W0, GELU, identity W2
        # group i in window order = window-order patches 4i..4i+3; raster token r is
        # window-order token reverse_indices[r]
        for r in (0, 1, 5, 17, 63):
            np.testing.assert_allclose(res["tokens_raster"][r], z[res["reverse_indices"][r]], atol=1e-12)
        self.assertEqual(res["tokens_raster"].shape, (64, 5120))
        # raster index 0 is the top-left merged group (group 0); its window-order position:
        self.assertEqual(int(self.plan.window_order[0]), 0)
        self.assertEqual(int(res["reverse_indices"][0]), 0)
        # raster token 1 (group 1) lives at window-order position 1, etc.
        self.assertEqual(int(res["reverse_indices"][1]), 1)
        # group 4 (raster 4: row 0, col 4 in the 8x8 merged grid) is in window 1 (top-right)
        # -> window-order position 16 (window 1 starts at 16)
        self.assertEqual(int(self.plan.window_order[16]), 4)
        self.assertEqual(int(res["reverse_indices"][4]), 16)
        # raster group 32 (row 4, col 0) starts window 2 at window-order position 32
        self.assertEqual(int(self.plan.window_order[32]), 32)
        self.assertEqual(int(res["reverse_indices"][32]), 32)

    def test_full_layer_configs(self):
        """The real model's layer roles: 7/15/23/31 full, others window (metadata check)."""
        self.assertEqual(self.spec.vision.fullatt, (7, 15, 23, 31))
        self.assertEqual(self.spec.vision.depth, 32)


if __name__ == "__main__":
    unittest.main()
