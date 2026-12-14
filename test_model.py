import unittest

import numpy as np

from ckks import ATTR, OUTPUT, TEXT, VISUAL
from model import inputs, reference, weights


class ModelTest(unittest.TestCase):
    def test_layout(self):
        self.assertEqual(len(set(np.r_[VISUAL, ATTR, TEXT])), 26)
        self.assertEqual(len(set(OUTPUT)), 32)

    def test_inputs(self):
        w = weights(8)
        image = np.zeros((16, 16, 3))
        image[:4, :4] = 1
        patches, text = inputs(w, image, [2])
        np.testing.assert_array_equal(patches[:4], 1)
        np.testing.assert_array_equal(patches[4:], 0)
        np.testing.assert_array_equal(text, w["embed"][[0] * 6 + [2, 1]])
        for tokens in ([2] * 8, [1], [-1], [32], [2.5]):
            with self.assertRaises(ValueError):
                inputs(w, image, tokens)

    def test_branches(self):
        image = np.random.default_rng(11).uniform(-1, 1, (16, 16, 3))
        for width in (8, 16):
            w = weights(width)
            args = inputs(w, image, [2, 7, 12])
            y = reference(w, *args)
            self.assertEqual(y.shape, (32,))
            self.assertTrue(np.isfinite(y).all())
            for data in (inputs(w, -image, [2, 7, 12]), inputs(w, image, [3])):
                self.assertFalse(np.allclose(y, reference(w, *data)))
            for branch in (w["visual"], *w["heads"]):
                saved = branch.copy()
                branch.fill(0)
                self.assertFalse(np.allclose(y, reference(w, *args)))
                branch[:] = saved
