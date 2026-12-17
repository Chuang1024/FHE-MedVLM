"""Offline layout tests. No checkpoint, CUDA or HE binding required."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from .coefficients import (coefficients, compile_stream, compress, decode, expand,
                           quant_reference, row_type, stream)
from .demo import load_native
from .projection import (STEPS, STRIDE, bias_tile, encode_input, lanes, make_rgb,
                         patches, reference, tiles, unpack)
from .weights import SPECS, read_range, verify, write_q8


class Fixture:
    def __init__(self, stage, channels=7):
        self.stage = stage
        rng = np.random.default_rng(11)
        self.w = rng.normal(0, .01, (channels, SPECS[stage].width))
        self.bias = rng.standard_normal(channels) if stage == 'k0' else None

    def get(self, start, count):
        return self.w[start:start+count]


def simulate(x, w, slots, channels, packed):
    """Separate SIMD emulation used in tests only."""
    v = np.array(list(encode_input(x, slots)))
    rows = []
    for j, tile in enumerate(packed):
        z = np.sum(v * tile, axis=0)
        for step in STEPS:
            z += np.roll(z, -step)
        start = j * lanes(slots)
        b = bias_tile(w, start, slots, channels)
        if b is not None:
            z += b
        rows.extend(unpack(z, min(lanes(slots), channels-start)))
    return np.array(rows)


class RouteATest(unittest.TestCase):
    def test_native_and_partial_lanes(self):
        for stage in SPECS:
            w = Fixture(stage)
            x = np.random.default_rng(12).normal(size=588 if stage == 'patch' else 5120)
            expect = reference(x[None, :], w, 7)[0]
            for slots in (4096, 16384):
                with self.subTest(stage=stage, slots=slots):
                    y = simulate(x, w, slots, 7, tiles(w, slots, 7))
                    np.testing.assert_allclose(y, expect, atol=1e-12)

    def test_polynomial_roundtrip(self):
        rng = np.random.default_rng(222)
        values = rng.normal(size=(2, 1024))
        values[0, :] = 0
        np.testing.assert_allclose(decode(coefficients(values)), values, atol=1e-12)
        records = compress(values)
        self.assertEqual(records.dtype, row_type(1024))
        approx = decode(expand(records))
        np.testing.assert_array_equal(approx[0], 0)
        self.assertLess(np.max(np.abs(approx - values)), .001)

    def test_coefficient_file(self):
        for stage in SPECS:
            w = Fixture(stage)
            x = np.random.default_rng(123).normal(size=588 if stage == 'patch' else 5120)
            with TemporaryDirectory() as directory:
                path = Path(directory) / 'rows'
                size = compile_stream(path, w, 4096, 7)
                self.assertEqual(size, 2 * (1 if stage == 'patch' else 5) * (16384 + 2))
                vecs = (decode(r).real for r in stream(path, stage, 4096, 7))
                actual = simulate(x, w, 4096, 7, vecs)
                expect = quant_reference(path, x[None, :], w, 4096, 7)
                np.testing.assert_allclose(actual, expect[0], atol=1e-12)
                np.testing.assert_allclose(expect, reference(x[None, :], w, 7), atol=.002)

    def test_image_groups(self):
        img = make_rgb(56, None)
        rows = patches(img, 56)
        self.assertEqual(rows.shape, (16, 588))
        for j, (i, k) in enumerate(((0, 0), (0, 28), (28, 0), (28, 28))):
            np.testing.assert_array_equal(rows[4*j:4*j+4], patches(img[i:i+28, k:k+28], 28))
        with self.assertRaises(ValueError):
            patches(img.astype(float), 56)
        with self.assertRaises(ValueError):
            make_rgb(30, None)
        with self.assertRaises(ValueError):
            lanes(STRIDE - 1)

    def test_weight_checks(self):
        spec = SPECS['patch']
        block = np.zeros((2, spec.width), np.float32)
        block[1, :2] = [-2, 2]
        q = np.empty(2, spec.qtype)
        write_q8(block, q)
        self.assertTrue(np.all(q['code'][0] == 0))
        np.testing.assert_array_equal(q['code'][1, :2], [-127, 127])
        with self.assertRaises(ValueError):
            verify(bytes(spec.nbytes), spec)
        with TemporaryDirectory() as directory:
            f = Path(directory) / 'test'
            f.write_bytes(b'abc')
            self.assertEqual(read_range(directory, 'test', 1, 2), b'bc')
            with self.assertRaises(ValueError):
                read_range(directory, 'test', 1, 3)
            with self.assertRaises(ValueError):
                read_range(directory, '../test')

    def test_native_shape_and_values(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'input.npz'
            x = np.zeros(5120, np.float32)
            y = np.zeros(1024, np.float32)
            np.savez(path, x=x, y=y)
            self.assertEqual(load_native(path)[0].shape, (1, 5120))
            np.savez(path, x=x, y=y[:1])
            with self.assertRaises(ValueError):
                load_native(path)
            x[2] = np.nan
            np.savez(path, x=x, y=y)
            with self.assertRaises(ValueError):
                load_native(path)


if __name__ == '__main__':
    unittest.main()
