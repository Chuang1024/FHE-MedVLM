"""Offline tests for the native oracle and calibration fit.

No checkpoint, network or CUDA is required.  Pure NumPy helpers, image
generation, manifest hashing, statistics on tiny CPU torch tensors, a tiny
mock Qwen2.5-VL-shaped model for the full runner, and the NumPy calibration
fit are covered.  The mock model is intentionally small and is not Lingshu.
"""
from __future__ import annotations

import hashlib
import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from route_a import calibrate, native
from route_a.projection import make_rgb, patches

try:
    import torch
    import torch.nn.functional as F
    HAS_TORCH = True
except Exception:  # pragma: no cover - torch is installed in the reference env
    torch = None
    F = None
    HAS_TORCH = False

REPO_ROOT = Path(__file__).resolve().parents[1]

# Tiny Qwen2.5-VL-shaped structure used by CPU tests.  Image geometry (224 px,
# 256 patches, 64 image tokens, 2x2 merge, 112 px windows) is unchanged; only
# hidden widths, heads and layer counts are reduced.
TINY = native.Expected(
    vision_blocks=2, vision_heads=2, vision_hidden=16, vision_intermediate=24,
    fullatt_blocks=(1,), language_layers=2, language_heads=4, kv_heads=2,
    language_hidden=24, language_intermediate=36, vocab_size=64,
    image_token_id=7, vision_start_token_id=5, vision_end_token_id=6,
    mrope_section=(1, 1, 1),
)

TINY_IDS = [1, 2, 3, 4, 5] + [TINY.image_token_id] * 64 + [6, 8, 9, 10, 11]


def tiny_mrope_positions(input_ids, image_positions, merge=2, grid_h=16, grid_w=16):
    """Small stand-in for Qwen2_5_VLForConditionalGeneration.get_rope_index."""
    ids = np.asarray(input_ids, dtype=np.int64)
    length = int(ids.shape[0])
    first, last = int(image_positions[0]), int(image_positions[-1])
    llm_h, llm_w = grid_h // merge, grid_w // merge
    positions = np.zeros((3, length), dtype=np.int64)
    positions[:, :first] = np.arange(first)
    hs = np.arange(llm_h)[:, None].repeat(llm_w, axis=1).reshape(-1)
    ws = np.arange(llm_w)[None, :].repeat(llm_h, axis=0).reshape(-1)
    positions[0, first:last + 1] = first
    positions[1, first:last + 1] = first + hs
    positions[2, first:last + 1] = first + ws
    if last + 1 < length:
        start = int(positions[:, first:last + 1].max()) + 1
        positions[:, last + 1:] = start + np.arange(length - last - 1)
    return positions


# ---------------------------------------------------------------------------
# Synthetic image set
# ---------------------------------------------------------------------------

class ImageTests(unittest.TestCase):
    def test_fixed_image_set(self):
        specs = native.IMAGE_SPECS
        self.assertGreaterEqual(len(specs), 4)
        self.assertEqual(tuple(spec.name for spec in specs), native.IMAGE_NAMES)
        self.assertEqual(len({spec.seed for spec in specs}), len(specs))
        roles = {spec.role for spec in specs}
        self.assertEqual(roles, {'calibration', 'holdout'})
        families = {spec.generator for spec in specs}
        self.assertTrue({'random_rgb', 'color_blocks', 'checkerboard', 'geometry',
                         'gradient'} <= families)
        images = native.build_images()
        for spec in specs:
            rgb = images[spec.name]
            self.assertEqual(rgb.shape, (224, 224, 3))
            self.assertEqual(rgb.dtype, np.uint8)
            np.testing.assert_array_equal(rgb, native.make_image(spec.name))
        self.assertEqual(len({rgb.tobytes() for rgb in images.values()}), len(images))

    def test_image_families_have_expected_structure(self):
        images = native.build_images()
        # Random image matches the pre-existing projection fixture for seed 321.
        np.testing.assert_array_equal(images['random_rgb'], make_rgb(224, None))
        self.assertFalse(np.array_equal(images['random_rgb'], images['random_rgb_b']))
        self.assertEqual(len(np.unique(images['color_blocks'].reshape(-1, 3), axis=0)), 16)
        self.assertEqual(len(np.unique(images['checkerboard'].reshape(-1, 3), axis=0)), 2)
        self.assertGreater(len(np.unique(images['gradient'].reshape(-1, 3), axis=0)), 500)
        geometry_colors = len(np.unique(images['geometry'].reshape(-1, 3), axis=0))
        self.assertGreaterEqual(geometry_colors, 5)
        self.assertLessEqual(geometry_colors, 8)

    def test_image_code_hash_and_manifest(self):
        digest = native.image_generation_code_sha256()
        self.assertEqual(len(digest), 64)
        int(digest, 16)
        self.assertEqual(digest, native.image_generation_code_sha256())
        images = native.build_images()
        specs = native.image_specs_manifest(images)
        self.assertEqual([item['name'] for item in specs], list(native.IMAGE_NAMES))
        for item in specs:
            self.assertEqual(item['sha256'], native.array_sha256(images[item['name']]))
            self.assertEqual(item['shape'], [224, 224, 3])
            self.assertEqual(item['dtype'], 'uint8')
            self.assertIn('rule', item)

    def test_parse_image_names(self):
        self.assertEqual(native.parse_image_names('all'), native.IMAGE_NAMES)
        self.assertEqual(native.parse_image_names('geometry,random_rgb'), ('geometry', 'random_rgb'))
        self.assertEqual(native.parse_image_names(' geometry , geometry '), ('geometry',))
        with self.assertRaises(ValueError):
            native.parse_image_names('geometry,bogus')
        with self.assertRaises(ValueError):
            native.parse_image_names(',,')
        with tempfile.TemporaryDirectory() as root:
            out = Path(root) / 'run'
            with self.assertRaises(ValueError):
                native.build_images(('geometry', 'geometry'))
            self.assertEqual(native.validate_output_dir(out, checkpoint=Path(root) / 'ckpt'),
                             out.resolve())


# ---------------------------------------------------------------------------
# Replay point resolution
# ---------------------------------------------------------------------------

class ReplayTests(unittest.TestCase):
    def test_defaults_always_include_k0(self):
        ids = np.asarray(TINY_IDS, dtype=np.int64)
        points = native.resolve_replay_points(
            '0,1', native.DEFAULT_REPLAY_POSITIONS,
            ids, TINY.language_layers, TINY.image_token_id)
        self.assertEqual((points[0]['layer'], points[0]['position']), (0, 5))
        self.assertEqual(points[0]['name'], 'L0@first_image')
        self.assertEqual(points[0]['token_id'], TINY.image_token_id)
        self.assertEqual(len({(point['layer'], point['position']) for point in points}), len(points))
        layers = {point['layer'] for point in points}
        self.assertEqual(layers, {0, 1})
        positions = {point['position'] for point in points}
        self.assertEqual(positions, {5, 68})

    def test_k0_is_prepended_even_when_not_requested(self):
        ids = np.asarray(TINY_IDS, dtype=np.int64)
        points = native.resolve_replay_points('1', 'last_prompt', ids, 2, 7)
        self.assertEqual([(p['layer'], p['position']) for p in points], [(0, 5), (1, 73)])
        self.assertEqual(points[0]['name'], 'L0@first_image')

    def test_numeric_positions_and_selectors(self):
        ids = np.asarray(TINY_IDS, dtype=np.int64)
        points = native.resolve_replay_points(
            '0', 'first_text,last_prompt,3,69,3', ids, 2, 7)
        got = [(p['layer'], p['position']) for p in points]
        self.assertEqual(got, [(0, 5), (0, 69), (0, 73), (0, 3)])
        self.assertEqual(points[1]['position_selector'], 'first_text')
        self.assertEqual(points[2]['position_selector'], 'last_prompt')
        self.assertEqual(points[3]['position_selector'], '3')
        # None/empty produce the single default point.
        self.assertEqual([(p['layer'], p['position']) for p in
                          native.resolve_replay_points('none', 'none', ids, 2, 7)], [(0, 5)])

    def test_invalid_replay_requests(self):
        ids = np.asarray(TINY_IDS, dtype=np.int64)
        with self.assertRaises(ValueError):
            native.resolve_replay_points('2', 'first_image', ids, 2, 7)
        with self.assertRaises(ValueError):
            native.resolve_replay_points('-1', 'first_image', ids, 2, 7)
        with self.assertRaises(ValueError):
            native.resolve_replay_points('0', '74', ids, 2, 7)
        with self.assertRaises(ValueError):
            native.resolve_replay_points('0', 'bogus', ids, 2, 7)
        with self.assertRaises(ValueError):
            native.resolve_replay_points('0', 'first_image', np.asarray([1, 2, 3]), 2, 7)


# ---------------------------------------------------------------------------
# Pure layout, rope, pixel and manifest tests
# ---------------------------------------------------------------------------

class LayoutTests(unittest.TestCase):
    def test_vision_layout_lingshu(self):
        layout = native.vision_layout(native.LINGSHU)
        window = layout['window_index']
        self.assertEqual(window.shape, (64,))
        self.assertEqual(sorted(window.tolist()), list(range(64)))
        self.assertEqual(layout['cu_window_seqlens'].tolist(), [0, 64, 128, 192, 256])
        self.assertEqual(layout['cu_seqlens'].tolist(), [0, 256])
        self.assertEqual(layout['block_kinds'].count('full'), 4)
        self.assertEqual(layout['block_kinds'][7], 'full')
        self.assertEqual(layout['block_kinds'][0], 'window')
        # The first window covers merged rows 0..3 and columns 0..3.
        self.assertEqual(window[:16].tolist(), [0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 24, 25, 26, 27])
        self.assertEqual(layout['vision_pos_ids'].shape, (256, 2))
        self.assertEqual(sorted(layout['vision_patch_order'].tolist()), list(range(256)))
        self.assertEqual(layout['vision_cos'].shape, (256, 80))
        self.assertEqual(layout['vision_sin'].shape, (256, 80))
        self.assertEqual(layout['vision_rotary'].shape, (256, 40))
        # The reordered first patch of the first window is original patch 0.
        self.assertEqual(int(layout['vision_patch_order'][0]), 0)
        np.testing.assert_allclose(layout['vision_cos'] ** 2 + layout['vision_sin'] ** 2, 1.0,
                                   atol=1e-5)

    @unittest.skipUnless(HAS_TORCH, 'torch is required for the block-mask check')
    def test_vision_layout_tiny_and_block_mask(self):
        layout = native.vision_layout(TINY)
        self.assertEqual(layout['window_index'].shape, (64,))
        self.assertEqual(layout['block_kinds'], ['window', 'full'])
        mask_full = native._block_mask(256, layout['cu_seqlens'])
        self.assertTrue(bool(mask_full.all()))
        mask_window = native._block_mask(256, layout['cu_window_seqlens'])
        self.assertEqual(int(mask_window.sum()), 4 * 64 * 64)
        self.assertEqual([int(row.sum()) for row in mask_window[:5]], [64] * 5)
        with self.assertRaises(ValueError):
            native._block_mask(256, [0, 100, 200])
        with self.assertRaises(ValueError):
            native._block_mask(256, [0, 64, 64, 256])

    @unittest.skipUnless(HAS_TORCH, 'torch is required for pixel validation tests')
    def test_pixel_validation(self):
        rgb = native.make_image('geometry')
        oracle = patches(rgb, 224).reshape(256, 3, 14, 14)
        pv = np.repeat(oracle[:, :, None, :, :], 2, axis=2).reshape(256, -1)
        diff = native.validate_pixel_values(torch.from_numpy(pv.astype(np.float32)), rgb, native.LINGSHU)
        self.assertEqual(diff, 0.0)
        corrupted = pv[::-1].copy()
        with self.assertRaises(ValueError):
            native.validate_pixel_values(torch.from_numpy(corrupted.astype(np.float32)), rgb,
                                         native.LINGSHU)
        with self.assertRaises(ValueError):
            native.validate_pixel_values(torch.zeros((255, pv.shape[1])), rgb, native.LINGSHU)

    def test_checkpoint_metadata_and_pinning(self):
        with tempfile.TemporaryDirectory() as root:
            checkpoint = Path(root) / 'ckpt'
            checkpoint.mkdir()
            (checkpoint / 'config.json').write_text('{"a": 1}', encoding='utf-8')
            (checkpoint / 'generation_config.json').write_text('{"b": 2}', encoding='utf-8')
            metadata = native.hash_metadata_files(checkpoint)
            self.assertEqual(metadata['config.json']['sha256'],
                             native.hash_file(checkpoint / 'config.json'))
            self.assertEqual(metadata['config.json']['bytes'], 8)
            self.assertIsNone(native.pinned_metadata_status(metadata, 'other-revision'))
            self.assertFalse(native.pinned_metadata_status(metadata, native.PINNED_REVISION))
            # Simulate a fully matching pinned metadata set.
            pinned = {
                'config.json': metadata['config.json']['sha256'],
                'generation_config.json': metadata['generation_config.json']['sha256'],
            }
            with mock.patch.object(native, 'PINNED_METADATA', pinned), \
                    mock.patch.object(native, 'METADATA_FILES', tuple(pinned)), \
                    mock.patch.object(native, 'PINNED_REVISION', 'rev-test'):
                self.assertTrue(native.pinned_metadata_status(metadata, 'rev-test'))
                metadata['config.json']['sha256'] = '0' * 64
                self.assertFalse(native.pinned_metadata_status(metadata, 'rev-test'))

    @unittest.skipUnless(HAS_TORCH, 'torch is required for the layout cross-check')
    def test_vision_layout_crosscheck(self):
        layout = native.vision_layout(TINY)
        raw_cu = [0, 64, 128, 128, 192, 256, 256, 256, 256, 256]
        visual = types.SimpleNamespace(
            get_window_index=lambda grid: (torch.from_numpy(layout['window_index']), raw_cu),
            rot_pos_emb=lambda grid: torch.from_numpy(layout['rotary_merge'].astype(np.float32)),
        )
        model = types.SimpleNamespace(visual=visual, parameters=lambda: iter([torch.zeros(1)]))
        grid = torch.tensor([[1, 16, 16]], dtype=torch.long)
        checks = native.crosscheck_vision_layout(model, layout, TINY, grid)
        self.assertTrue(checks['window_index_matches_model'])
        self.assertLess(checks['rotary_max_abs_diff'], 1e-6)
        visual.get_window_index = lambda grid: (torch.from_numpy(layout['window_index'][::-1].copy()), raw_cu)
        with self.assertRaises(RuntimeError):
            native.crosscheck_vision_layout(model, layout, TINY, grid)
        visual.get_window_index = lambda grid: (torch.from_numpy(layout['window_index']), raw_cu)
        visual.rot_pos_emb = lambda grid: torch.from_numpy(
            (layout['rotary_merge'] + 0.01).astype(np.float32))
        with self.assertRaises(RuntimeError):
            native.crosscheck_vision_layout(model, layout, TINY, grid)

    def test_validate_output_dir(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            fresh = root / 'fresh'
            self.assertEqual(native.validate_output_dir(fresh), fresh.resolve())
            fresh.mkdir()
            with self.assertRaises(FileExistsError):
                native.validate_output_dir(fresh)
            with self.assertRaises(ValueError):
                native.validate_output_dir(REPO_ROOT / 'should-not-exist')
            checkpoint = root / 'checkpoint'
            checkpoint.mkdir()
            with self.assertRaises(ValueError):
                native.validate_output_dir(checkpoint / 'oracle', checkpoint=checkpoint)

    def test_manifest_roundtrip_and_tamper(self):
        with tempfile.TemporaryDirectory() as root:
            out = Path(root)
            (out / 'sub').mkdir()
            (out / 'a.bin').write_bytes(b'alpha')
            (out / 'sub' / 'b.txt').write_text('beta', encoding='utf-8')
            payload = {'schema': 'test', 'private': True, 'x': 1}
            manifest = native.write_manifest(out, payload)
            self.assertEqual(manifest['schema'], 'test')
            self.assertEqual(set(manifest['files']), {'a.bin', 'sub/b.txt'})
            self.assertEqual(manifest['files']['a.bin']['sha256'], native.hash_file(out / 'a.bin'))
            self.assertTrue((out / 'manifest.sha256').read_text(encoding='utf-8').endswith('  manifest.json\n'))
            verified = native.verify_output_manifest(out)
            self.assertEqual(verified['files'], manifest['files'])
            with self.assertRaises(FileExistsError):
                native.write_manifest(out, payload)
            (out / 'sub' / 'b.txt').write_text('tampered', encoding='utf-8')
            with self.assertRaises(ValueError):
                native.verify_output_manifest(out)


# ---------------------------------------------------------------------------
# Torch helper tests (CPU only)
# ---------------------------------------------------------------------------

@unittest.skipUnless(HAS_TORCH, 'torch is required for tensor statistic tests')
class TensorStatTests(unittest.TestCase):
    def test_quantile_helper(self):
        values = torch.arange(10, dtype=torch.float32)
        actual = native._quantile_tensor(values)
        expected = np.quantile(np.arange(10, dtype=np.float32), calibrate.QUANTILES)
        np.testing.assert_allclose(actual, expected, atol=1e-5)
        self.assertEqual(actual.dtype, np.float32)
        with self.assertRaises(ValueError):
            native._quantile_tensor(torch.empty(0))
        with self.assertRaises(FloatingPointError):
            native._quantile_tensor(torch.tensor([1.0, float('nan')]))

    def test_norm_pair_matches_reference(self):
        rng = np.random.default_rng(3)
        x = torch.from_numpy(rng.normal(size=(1, 7, 24)).astype(np.float32))
        var, mean = native._norm_pair(x)
        array = x[0].numpy()
        np.testing.assert_allclose(var, np.quantile((array ** 2).mean(-1), calibrate.QUANTILES), atol=1e-5)
        np.testing.assert_allclose(mean, np.quantile(array.mean(-1), calibrate.QUANTILES), atol=1e-5)
        with self.assertRaises(ValueError):
            native._norm_pair(torch.zeros(2, 5, 24))

    def test_mlp_quantiles_use_sampled_rows_and_full_absmax(self):
        rng = np.random.default_rng(4)
        x = torch.from_numpy(rng.normal(size=(1, 10, 36)).astype(np.float32) * 5)
        rows = calibrate.even_rows(10, 4)
        quantiles, absmax, sample = native._mlp_quantiles(x, rows)
        chosen = x[0, rows].numpy().reshape(-1)
        np.testing.assert_allclose(quantiles, np.quantile(chosen, calibrate.QUANTILES), atol=1e-4)
        self.assertAlmostEqual(absmax, float(x.abs().max()), places=5)
        np.testing.assert_array_equal(sample, torch.from_numpy(chosen))
        quantiles2, absmax2, sample2 = native._mlp_quantiles(x[0], rows)
        np.testing.assert_array_equal(sample, sample2)
        self.assertEqual(absmax, absmax2)

    def test_attention_summary_matches_numpy(self):
        rng = np.random.default_rng(5)
        scores_np = rng.normal(size=(2, 3, 3)).astype(np.float32)
        scores = torch.from_numpy(scores_np)
        mask = torch.tril(torch.ones((3, 3), dtype=torch.bool))
        summary = native._attention_summary(scores, mask)
        valid = np.stack([scores_np[h][np.tril_indices(3)] for h in range(2)])
        self.assertEqual(summary['rows'], 3)
        self.assertEqual(summary['valid_pairs'], 6)
        np.testing.assert_allclose(summary['score_q'],
                                   np.quantile(valid, calibrate.QUANTILES, axis=1).T, atol=1e-5)
        for h in range(2):
            row_max = np.array([scores_np[h, i, :i + 1].max() for i in range(3)])
            row_min = np.array([scores_np[h, i, :i + 1].min() for i in range(3)])
            row_sum = np.array([scores_np[h, i, :i + 1].sum() for i in range(3)])
            denom = np.array([np.exp(scores_np[h, i, :i + 1] - row_max[i]).sum() for i in range(3)])
            row_range = row_max - row_min
            for key, values in (('row_max_q', row_max), ('row_min_q', row_min),
                                ('row_sum_q', row_sum), ('row_range_q', row_range),
                                ('denom_q', denom)):
                np.testing.assert_allclose(summary[key][h],
                                           np.quantile(values, calibrate.QUANTILES), atol=1e-4)
            self.assertAlmostEqual(summary['absmax'][h], float(np.abs(valid[h]).max()), places=5)
        with self.assertRaises(ValueError):
            native._attention_summary(scores, torch.zeros((3, 3), dtype=torch.bool))

    def test_rope_helpers_match_reference(self):
        rng = np.random.default_rng(6)
        q = torch.from_numpy(rng.normal(size=(4, 2, 8)).astype(np.float32))
        k = torch.from_numpy(rng.normal(size=(4, 2, 8)).astype(np.float32))
        cos = torch.from_numpy(rng.normal(size=(4, 8)).astype(np.float32))
        sin = torch.from_numpy(rng.normal(size=(4, 8)).astype(np.float32))
        q_out, k_out = native._apply_rotary_pos_emb_vision(q, k, cos, sin)
        q_np, k_np = q.numpy(), k.numpy()
        c = cos.numpy()[:, None, :]
        s = sin.numpy()[:, None, :]
        rotate = lambda x: np.concatenate((-x[..., x.shape[-1] // 2:], x[..., :x.shape[-1] // 2]), axis=-1)
        np.testing.assert_allclose(q_out.numpy(), q_np * c + rotate(q_np) * s, atol=1e-6)
        np.testing.assert_allclose(k_out.numpy(), k_np * c + rotate(k_np) * s, atol=1e-6)

        # Multimodal RoPE: [t,h,w,t,h,w] chunk selection over [1,1,1] doubled.
        q = torch.from_numpy(rng.normal(size=(1, 4, 3, 6)).astype(np.float32))
        k = torch.from_numpy(rng.normal(size=(1, 2, 3, 6)).astype(np.float32))
        cos = torch.from_numpy(rng.normal(size=(3, 1, 3, 6)).astype(np.float32))
        sin = torch.from_numpy(rng.normal(size=(3, 1, 3, 6)).astype(np.float32))
        q_out, k_out = native._apply_multimodal_rotary_pos_emb(q, k, cos, sin, (1, 1, 1))
        sections = [1, 1, 1, 1, 1, 1]
        # Each chunk m_i of the (3, batch, seq, dim) table contributes row i%3.
        pieces = np.split(cos.numpy(), np.cumsum(sections)[:-1], axis=-1)
        selected = np.concatenate([pieces[i][i % 3] for i in range(len(pieces))], axis=-1)[:, None, :, :]
        sin_pieces = np.split(sin.numpy(), np.cumsum(sections)[:-1], axis=-1)
        selected_sin = np.concatenate([sin_pieces[i][i % 3] for i in range(len(sin_pieces))],
                                      axis=-1)[:, None, :, :]
        q_np = q.numpy()
        np.testing.assert_allclose(q_out.numpy(), q_np * selected + rotate(q_np) * selected_sin, atol=1e-6)
        k_np = k.numpy()
        np.testing.assert_allclose(k_out.numpy(), k_np * selected + rotate(k_np) * selected_sin, atol=1e-6)

    def test_vision_and_language_attention_summaries(self):
        rng = np.random.default_rng(7)
        layout = native.vision_layout(TINY)
        seq = TINY.vision_patches
        qkv = torch.from_numpy(rng.normal(size=(seq, 3 * TINY.vision_hidden)).astype(np.float32))
        cos = torch.from_numpy(layout['vision_cos'])
        sin = torch.from_numpy(layout['vision_sin'])
        window = native._vision_attention_summary(qkv, cos, sin, layout['cu_window_seqlens'], TINY)
        full = native._vision_attention_summary(qkv, cos, sin, layout['cu_seqlens'], TINY)
        self.assertEqual(window['score_q'].shape, (TINY.vision_heads, len(calibrate.QUANTILES)))
        self.assertEqual(window['valid_pairs'], 4 * 64 * 64)
        self.assertEqual(full['valid_pairs'], 256 * 256)
        self.assertEqual(window['rows'], 256)
        self.assertTrue(np.isfinite(window['score_q']).all())
        self.assertTrue(np.isfinite(full['denom_q']).all())
        self.assertGreaterEqual(float(window['denom_q'].min()), 1.0)
        self.assertLessEqual(float(full['denom_q'].max()), 256.0)

        length = 5
        q_pre = torch.from_numpy(rng.normal(size=(1, length, TINY.language_heads * TINY.language_head_dim)).astype(np.float32))
        k_pre = torch.from_numpy(rng.normal(size=(1, length, TINY.kv_dim)).astype(np.float32))
        pe_cos = torch.from_numpy(rng.normal(size=(3, 1, length, TINY.language_head_dim)).astype(np.float32))
        pe_sin = torch.from_numpy(rng.normal(size=(3, 1, length, TINY.language_head_dim)).astype(np.float32))
        language = native._language_attention_summary(q_pre, k_pre, (pe_cos, pe_sin), TINY)
        self.assertEqual(language['score_q'].shape, (TINY.language_heads, len(calibrate.QUANTILES)))
        self.assertEqual(language['valid_pairs'], length * (length + 1) // 2)
        self.assertEqual(language['rows'], length)
        self.assertTrue(np.isfinite(language['score_q']).all())

    def test_check_inputs_and_special_tokens(self):
        layout = native.vision_layout(TINY)
        rgb = native.make_image('random_rgb')
        oracle = patches(rgb, 224).reshape(256, 3, 14, 14)
        pv = np.repeat(oracle[:, :, None, :, :], 2, axis=2).reshape(256, -1)
        ids = torch.tensor([TINY_IDS], dtype=torch.long)
        batch = {
            'input_ids': ids,
            'attention_mask': torch.ones_like(ids),
            'pixel_values': torch.from_numpy(pv.astype(np.float32)),
            'image_grid_thw': torch.tensor([[1, 16, 16]], dtype=torch.long),
        }
        info = native.check_inputs(batch, rgb, TINY)
        self.assertEqual(info['input_length'], len(TINY_IDS))
        self.assertEqual(info['image_positions'], list(range(5, 69)))
        self.assertEqual(info['first_image_position'], 5)
        # Wrong grid, missing vision_end and wrong image count are rejected.
        bad = dict(batch)
        bad['image_grid_thw'] = torch.tensor([[1, 16, 32]])
        with self.assertRaises(ValueError):
            native.check_inputs(bad, rgb, TINY)
        bad_ids = ids.clone()
        bad_ids[0, -1] = TINY.image_token_id
        bad = dict(batch)
        bad['input_ids'] = bad_ids
        bad['attention_mask'] = torch.ones_like(bad_ids)
        with self.assertRaises(ValueError):
            native.check_inputs(bad, rgb, TINY)
        bad = dict(batch)
        bad['attention_mask'] = torch.zeros_like(ids)
        with self.assertRaises(ValueError):
            native.check_inputs(bad, rgb, TINY)


# ---------------------------------------------------------------------------
# Tiny mock Qwen2.5-VL-shaped model (CPU only, no checkpoint, not Lingshu)
# ---------------------------------------------------------------------------

if HAS_TORCH:
    class FakeRMSNorm(torch.nn.Module):
        def __init__(self, hidden):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(hidden))

        def forward(self, hidden_states):
            return hidden_states * self.weight

    class FakeRotary(torch.nn.Module):
        def __init__(self, head_dim):
            super().__init__()
            self.head_dim = head_dim

        def forward(self, hidden_states, position_ids):
            base = torch.arange(self.head_dim, dtype=torch.float32, device=position_ids.device)
            angles = position_ids.float().unsqueeze(-1) * (base / self.head_dim)
            half = self.head_dim // 2
            emb = torch.cat([angles[..., :half], angles[..., :half]], dim=-1)
            return emb.cos().to(hidden_states.dtype), emb.sin().to(hidden_states.dtype)

    class FakeMLP(torch.nn.Module):
        def __init__(self, hidden, intermediate, bias=False):
            super().__init__()
            self.gate_proj = torch.nn.Linear(hidden, intermediate, bias=bias)
            self.up_proj = torch.nn.Linear(hidden, intermediate, bias=bias)
            self.down_proj = torch.nn.Linear(intermediate, hidden, bias=bias)

        def forward(self, x):
            return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

    class FakeVisionAttention(torch.nn.Module):
        def __init__(self, hidden, heads):
            super().__init__()
            self.num_heads = heads
            self.head_dim = hidden // heads
            self.qkv = torch.nn.Linear(hidden, 3 * hidden, bias=True)
            self.proj = torch.nn.Linear(hidden, hidden)

        def forward(self, hidden_states, cu_seqlens=None, position_embeddings=None, **kwargs):
            qkv = self.qkv(hidden_states)
            return self.proj(qkv[:, : self.qkv.out_features // 3])

    class FakeVisionBlock(torch.nn.Module):
        def __init__(self, expected):
            super().__init__()
            hidden = expected.vision_hidden
            self.norm1 = FakeRMSNorm(hidden)
            self.norm2 = FakeRMSNorm(hidden)
            self.attn = FakeVisionAttention(hidden, expected.vision_heads)
            self.mlp = FakeMLP(hidden, expected.vision_intermediate, bias=True)

        def forward(self, hidden_states, cu_seqlens=None, position_embeddings=None, **kwargs):
            h = hidden_states + self.attn(
                self.norm1(hidden_states), cu_seqlens=cu_seqlens,
                position_embeddings=position_embeddings)
            h = h + self.mlp(self.norm2(h))
            return h

    class FakeMerger(torch.nn.Module):
        def __init__(self, context_dim, out_dim, merge=2):
            super().__init__()
            self.hidden_size = context_dim * merge * merge
            self.ln_q = FakeRMSNorm(context_dim)
            self.mlp = torch.nn.Sequential(
                torch.nn.Linear(self.hidden_size, self.hidden_size),
                torch.nn.GELU(),
                torch.nn.Linear(self.hidden_size, out_dim),
            )

        def forward(self, x):
            return self.mlp(self.ln_q(x).reshape(-1, self.hidden_size))

    class FakeVisual(torch.nn.Module):
        def __init__(self, expected):
            super().__init__()
            self.expected = expected
            self.layout = native.vision_layout(expected)
            patch_in = 3 * expected.temporal_patch_size * expected.patch_size ** 2
            self.patch_proj = torch.nn.Linear(patch_in, expected.vision_hidden)
            self.blocks = torch.nn.ModuleList(
                [FakeVisionBlock(expected) for _ in range(expected.vision_blocks)])
            self.merger = FakeMerger(expected.vision_hidden, expected.language_hidden,
                                     expected.spatial_merge_size)
            self.window_index = torch.as_tensor(self.layout['window_index'], dtype=torch.long)
            self.cu = {
                'window': torch.as_tensor(self.layout['cu_window_seqlens'], dtype=torch.int32),
                'full': torch.as_tensor(self.layout['cu_seqlens'], dtype=torch.int32),
            }
            self.cos = torch.as_tensor(self.layout['vision_cos'])
            self.sin = torch.as_tensor(self.layout['vision_sin'])

        def forward(self, pixel_values, grid_thw=None):
            hidden = self.patch_proj(pixel_values.float())
            unit = self.expected.spatial_merge_size ** 2
            groups = self.expected.vision_patches // unit
            hidden = hidden.reshape(groups, unit, -1)[self.window_index].reshape(
                self.expected.vision_patches, -1)
            for block_index, block in enumerate(self.blocks):
                kind = self.layout['block_kinds'][block_index]
                hidden = block(hidden, cu_seqlens=self.cu[kind],
                               position_embeddings=(self.cos, self.sin))
            merged = self.merger(hidden)
            return merged[torch.argsort(self.window_index)]

    class FakeLanguageAttention(torch.nn.Module):
        def __init__(self, expected):
            super().__init__()
            hidden = expected.language_hidden
            self.expected = expected
            self.head_dim = expected.language_head_dim
            self.q_proj = torch.nn.Linear(hidden, expected.language_heads * self.head_dim, bias=True)
            self.k_proj = torch.nn.Linear(hidden, expected.kv_heads * self.head_dim, bias=True)
            self.v_proj = torch.nn.Linear(hidden, expected.kv_heads * self.head_dim, bias=True)
            self.o_proj = torch.nn.Linear(hidden, hidden, bias=False)
            self.last = None

        def forward(self, hidden_states, position_embeddings=None, **kwargs):
            self.q_proj(hidden_states)
            k = self.k_proj(hidden_states)
            v = self.v_proj(hidden_states)
            self.last = {'x': hidden_states.detach().clone(), 'y': k.detach().clone()}
            expanded = v.repeat_interleave(
                self.expected.language_heads // self.expected.kv_heads, dim=-1)
            return self.o_proj(expanded)

    class FakeDecoderLayer(torch.nn.Module):
        def __init__(self, expected):
            super().__init__()
            hidden = expected.language_hidden
            self.input_layernorm = FakeRMSNorm(hidden)
            self.post_attention_layernorm = FakeRMSNorm(hidden)
            self.self_attn = FakeLanguageAttention(expected)
            self.mlp = FakeMLP(hidden, expected.language_intermediate, bias=False)
            self.prefill_debug = None

        def forward(self, hidden_states, attention_mask=None, position_ids=None,
                    position_embeddings=None, **kwargs):
            residual = hidden_states
            normed = self.input_layernorm(hidden_states)
            attn_out = self.self_attn(normed, position_embeddings=position_embeddings)
            if hidden_states.ndim == 3 and int(hidden_states.shape[1]) > 1:
                self.prefill_debug = {
                    'x': normed.detach().clone(),
                    'y': self.self_attn.last['y'].detach().clone(),
                }
            h = residual + attn_out
            residual = h
            h = self.post_attention_layernorm(h)
            h = self.mlp(h)
            return (residual + h,)

    class FakeLanguage(torch.nn.Module):
        def __init__(self, expected):
            super().__init__()
            self.expected = expected
            self.embed_tokens = torch.nn.Embedding(expected.vocab_size, expected.language_hidden)
            self.layers = torch.nn.ModuleList(
                [FakeDecoderLayer(expected) for _ in range(expected.language_layers)])
            self.norm = FakeRMSNorm(expected.language_hidden)
            self.rotary_emb = FakeRotary(expected.language_head_dim)

        def forward(self, inputs_embeds, position_ids, attention_mask=None, **kwargs):
            cos, sin = self.rotary_emb(inputs_embeds, position_ids)
            hidden = inputs_embeds
            for layer in self.layers:
                hidden = layer(hidden, attention_mask=attention_mask,
                               position_ids=position_ids,
                               position_embeddings=(cos, sin))[0]
            return self.norm(hidden)

    def fake_config(expected):
        vision = types.SimpleNamespace(
            depth=expected.vision_blocks,
            hidden_size=expected.vision_hidden,
            num_heads=expected.vision_heads,
            intermediate_size=expected.vision_intermediate,
            out_hidden_size=expected.language_hidden,
            fullatt_block_indexes=list(expected.fullatt_blocks),
            window_size=expected.window_size,
            spatial_merge_size=expected.spatial_merge_size,
            patch_size=expected.patch_size,
            temporal_patch_size=expected.temporal_patch_size,
            in_channels=3,
        )
        return types.SimpleNamespace(
            vision_config=vision,
            hidden_size=expected.language_hidden,
            num_hidden_layers=expected.language_layers,
            num_attention_heads=expected.language_heads,
            num_key_value_heads=expected.kv_heads,
            intermediate_size=expected.language_intermediate,
            vocab_size=expected.vocab_size,
            image_token_id=expected.image_token_id,
            vision_start_token_id=expected.vision_start_token_id,
            vision_end_token_id=expected.vision_end_token_id,
            rope_scaling={'mrope_section': list(expected.mrope_section)},
            eos_token_id=[63, 62],
            pad_token_id=0,
            _attn_implementation='sdpa',
        )

    class FakeForConditionalGeneration(torch.nn.Module):
        def __init__(self, expected, break_greedy=False):
            super().__init__()
            self.expected = expected
            self.config = fake_config(expected)
            self.visual = FakeVisual(expected)
            self.model = FakeLanguage(expected)
            self.lm_head = torch.nn.Linear(expected.language_hidden, expected.vocab_size, bias=False)
            self.generation_config = types.SimpleNamespace(eos_token_id=[63, 62], pad_token_id=0)
            self.break_greedy = break_greedy
            self.tail = [5, 9, 63, 7, 8, 10, 11, 12]
            self.prefill_history = []
            self.debug_history = []
            self.generated_history = []
            self.decode_calls = 0
            self.generated_ids = []
            self._init_weights()

        def _init_weights(self):
            generator = torch.Generator().manual_seed(7)
            with torch.no_grad():
                for name, parameter in self.named_parameters():
                    if 'norm' in name or 'layernorm' in name:
                        parameter.fill_(1.0)
                    elif 'bias' in name:
                        parameter.zero_()
                    elif 'embed_tokens' in name or 'lm_head' in name:
                        parameter.normal_(0.0, 0.05, generator=generator)
                    else:
                        parameter.normal_(0.0, 0.1, generator=generator)

        def _positions(self, input_ids, image_positions, grid):
            expected = self.expected
            t, grid_h, grid_w = [int(value) for value in grid[0].tolist()]
            if t != 1:
                raise RuntimeError('still image only')
            positions = tiny_mrope_positions(input_ids[0].tolist(), image_positions.tolist(),
                                             merge=expected.spatial_merge_size,
                                             grid_h=grid_h, grid_w=grid_w)
            return torch.from_numpy(positions).unsqueeze(1)

        def get_rope_index(self, input_ids, image_grid_thw=None, video_grid_thw=None,
                           second_per_grid_ts=None, attention_mask=None):
            image_positions = torch.where(input_ids[0] == self.expected.image_token_id)[0]
            positions = self._positions(input_ids, image_positions, image_grid_thw)
            delta = positions.max() + 1 - input_ids.shape[1]
            return positions, delta.reshape(1, 1)

        def generate(self, input_ids, attention_mask=None, pixel_values=None,
                     image_grid_thw=None, use_cache=None, do_sample=None, num_beams=None,
                     max_new_tokens=4, min_new_tokens=None, eos_token_id=None, pad_token_id=None,
                     repetition_penalty=None, output_logits=None, return_dict_in_generate=None,
                     **kwargs):
            steps = int(max_new_tokens)
            device = input_ids.device
            image_positions = torch.where(input_ids[0] == self.expected.image_token_id)[0]
            image_embeds = self.visual(pixel_values, image_grid_thw)
            embeds = self.model.embed_tokens(input_ids).clone()
            embeds[0, image_positions] = image_embeds.to(embeds.dtype)
            positions = self._positions(input_ids, image_positions, image_grid_thw).to(device)
            with torch.no_grad():
                hidden = self.model(embeds, positions, attention_mask=attention_mask)
                first_logits = self.lm_head(hidden)[:, -1, :].float()
                step_logits = [first_logits]
                generated = [int(first_logits[0].argmax().item())]
                max_position = int(positions.max().item())
                for step in range(1, steps):
                    previous = torch.tensor([[generated[-1]]], dtype=torch.long, device=device)
                    decode_position = torch.full(
                        (3, 1, 1), max_position + step, dtype=torch.long, device=device)
                    self.decode_calls += 1
                    step_hidden = self.model(self.model.embed_tokens(previous), decode_position)
                    raw = self.lm_head(step_hidden)[:, -1, :].float()
                    target = self.tail[(step - 1) % len(self.tail)]
                    biased = raw.clone()
                    biased[0, target] = biased[0, target] + 100.0
                    chosen = int(biased.argmax().item())
                    if chosen != target:
                        raise AssertionError('mock logits did not select the target token')
                    generated.append(chosen)
                    step_logits.append(biased)
                sequences = torch.cat(
                    [input_ids, torch.tensor([generated], dtype=torch.long, device=device)], dim=1)
                self.prefill_history.append(first_logits[0].detach().clone())
                self.debug_history.append(
                    {index: layer.prefill_debug for index, layer in enumerate(self.model.layers)})
                self.generated_history.append(list(generated))
                self.generated_ids = list(generated)
            if self.break_greedy:
                sequences = sequences.clone()
                sequences[0, -1] = (sequences[0, -1] + 1) % self.expected.vocab_size
            return types.SimpleNamespace(logits=tuple(step_logits), sequences=sequences)

    class FakeTokenizer:
        pad_token_id = 0
        eos_token_id = 63

        def decode(self, ids, skip_special_tokens=False, clean_up_tokenization_spaces=False):
            return ' '.join(str(int(value)) for value in ids)

    class FakeProcessor:
        def __init__(self, expected, corrupt_pixels=False):
            self.expected = expected
            self.tokenizer = FakeTokenizer()
            self.corrupt_pixels = corrupt_pixels
            self.prompt = '<|fake|>' + native.PUBLIC_PROMPT

        def apply_chat_template(self, conversation, tokenize=False, add_generation_prompt=True):
            self.last_conversation = conversation
            return self.prompt

        def __call__(self, text=None, images=None, return_tensors='pt'):
            ids = list(TINY_IDS)
            token_ids = torch.tensor([ids], dtype=torch.long)
            rgb = np.asarray(images[0], dtype=np.uint8)
            pixel = patches(rgb, native.SIDE).reshape(256, 3, 14, 14)
            pixel_values = np.repeat(pixel[:, :, None, :, :], 2, axis=2).reshape(256, -1)
            if self.corrupt_pixels:
                pixel_values = pixel_values[::-1].copy()
            return {
                'input_ids': token_ids,
                'attention_mask': torch.ones_like(token_ids),
                'pixel_values': torch.from_numpy(pixel_values.astype(np.float32)),
                'image_grid_thw': torch.tensor([[1, 16, 16]], dtype=torch.long),
            }


def mock_loader(model, processor):
    def loader(checkpoint):
        return model, processor
    return loader


# ---------------------------------------------------------------------------
# End-to-end runner tests with the mock model
# ---------------------------------------------------------------------------

@unittest.skipUnless(HAS_TORCH, 'torch is required for the mock model')
class MockRunTests(unittest.TestCase):
    def _run(self, root, *, images=('random_rgb', 'geometry'), max_new_tokens=4,
             calibrate_on=True, replay_layers='0,1',
             replay_positions='first_image,last_image,last_prompt',
             break_greedy=False, corrupt_pixels=False, revision='test-revision'):
        root = Path(root)
        checkpoint = root / 'ckpt'
        checkpoint.mkdir(parents=True)
        (checkpoint / 'config.json').write_text('{"mock": true}', encoding='utf-8')
        out = root / 'oracle'
        model = FakeForConditionalGeneration(TINY, break_greedy=break_greedy)
        processor = FakeProcessor(TINY, corrupt_pixels=corrupt_pixels)
        options = native.Options(
            images=tuple(images), max_new_tokens=max_new_tokens, calibrate=calibrate_on,
            replay_layers=replay_layers, replay_positions=replay_positions, revision=revision)
        manifest = native.run(checkpoint, out, options, loader=mock_loader(model, processor),
                              expected=TINY)
        return model, processor, out, manifest

    def test_full_oracle_with_calibration(self):
        with tempfile.TemporaryDirectory() as root:
            model, processor, out, manifest = self._run(root)
            self.assertEqual(manifest['schema'], native.ORACLE_SCHEMA)
            self.assertTrue(manifest['private'])
            self.assertEqual(manifest['stage'], 'plaintext_native_only')
            self.assertFalse(manifest['ckks'])
            self.assertFalse(manifest['gpu_runtime'])
            self.assertEqual(manifest['model']['revision'], 'test-revision')
            self.assertIsNone(manifest['model']['pinned_metadata_matches'])
            self.assertFalse(manifest['model']['checkpoint_path_recorded'])
            self.assertIn('config.json', manifest['model']['metadata_files'])
            self.assertTrue(manifest['prompt']['public'])
            self.assertEqual(manifest['prompt']['rendered'], processor.prompt)
            self.assertEqual(manifest['prompt']['rendered_sha256'],
                             hashlib.sha256(processor.prompt.encode('utf-8')).hexdigest())
            self.assertEqual(manifest['prompt']['text'], native.PUBLIC_PROMPT)
            self.assertEqual(manifest['image_generation']['code_sha256'],
                             native.image_generation_code_sha256())
            self.assertEqual([item['name'] for item in manifest['image_generation']['specs']],
                             ['random_rgb', 'geometry'])
            self.assertEqual(manifest['generation']['do_sample'], False)
            self.assertEqual(manifest['generation']['max_new_tokens'], 4)
            self.assertEqual(manifest['generation']['repetition_penalty'], 1.0)
            self.assertIsNone(manifest['generation']['eos_token_id_override'])
            self.assertTrue(manifest['generation']['fixed_rounds'])
            self.assertEqual(manifest['generation']['eos_token_ids_configured'], [63, 62])
            structure = manifest['structure']
            self.assertEqual(structure['image_positions'], list(range(5, 69)))
            self.assertEqual(structure['input_length'], len(TINY_IDS))
            self.assertEqual(structure['mrope_position_ids'],
                             tiny_mrope_positions(np.asarray(TINY_IDS), np.asarray(range(5, 69))).tolist())
            self.assertEqual(structure['vision_tokens'], 64)
            self.assertEqual(len(structure['window_index']), 64)
            self.assertEqual(structure['full_attention_blocks'], [1])
            self.assertEqual(manifest['layout_checks']['window_index_matches_model'], None)
            self.assertEqual(manifest['replay']['default_k0'],
                             {'name': 'L0@first_image', 'layer': 0, 'position': 5, 'token_id': 7})
            self.assertEqual([point['name'] for point in manifest['replay']['points']],
                             ['L0@first_image', 'L0@last_image', 'L0@last_prompt',
                              'L1@first_image', 'L1@last_image', 'L1@last_prompt'])
            self.assertEqual(manifest['calibration']['enabled'], True)
            self.assertEqual(manifest['files'], native.verify_output_manifest(out)['files'])
            for name in ('images.npz', 'structure.npz', 'replay.npz', 'k0.npz', 'native.npz',
                         'calibration.npz', 'calibration.json', 'random_rgb/native.npz',
                         'geometry/native.npz', 'manifest.json', 'manifest.sha256'):
                self.assertTrue((out / name).is_file(), name)
            self.assertEqual(native.hash_file(out / 'manifest.json'),
                             (out / 'manifest.sha256').read_text(encoding='utf-8').split()[0])

            # Images: exact fixed inputs, compressed npz.
            with np.load(out / 'images.npz', allow_pickle=False) as data:
                self.assertEqual(data['names'].tolist(), ['random_rgb', 'geometry'])
                np.testing.assert_array_equal(data['random_rgb'], native.make_image('random_rgb'))
                np.testing.assert_array_equal(data['geometry'], native.make_image('geometry'))
                self.assertEqual(data['random_rgb'].dtype, np.uint8)

            # Structure: window/full indexes, vision RoPE and mRoPE positions.
            with np.load(out / 'structure.npz', allow_pickle=False) as data:
                layout = native.vision_layout(TINY)
                np.testing.assert_array_equal(data['window_index'], layout['window_index'])
                np.testing.assert_array_equal(data['cu_window_seqlens'], layout['cu_window_seqlens'])
                np.testing.assert_array_equal(data['cu_seqlens'], layout['cu_seqlens'])
                np.testing.assert_array_equal(data['vision_pos_ids'], layout['vision_pos_ids'])
                np.testing.assert_array_equal(data['vision_patch_order'], layout['vision_patch_order'])
                np.testing.assert_allclose(data['vision_cos'], layout['vision_cos'], atol=1e-6)
                self.assertEqual(data['block_kinds'].tolist(), ['window', 'full'])
                self.assertEqual(data['mrope_position_ids'].shape, (3, len(TINY_IDS)))
                self.assertEqual(data['mrope_cos'].shape, (3, len(TINY_IDS), TINY.language_head_dim))
                self.assertEqual(int(data['rope_delta']), int(data['mrope_position_ids'].max()) + 1 - len(TINY_IDS))
                np.testing.assert_array_equal(data['input_ids'], np.asarray(TINY_IDS))

            # Replay vectors must equal the prefill k_proj input/output, not decode.
            with np.load(out / 'replay.npz', allow_pickle=False) as data:
                x = data['x']
                y = data['y']
                self.assertEqual(x.shape, (2, 6, TINY.language_hidden))
                self.assertEqual(y.shape, (2, 6, TINY.kv_dim))
                self.assertEqual(data['layers'].tolist(), [0, 0, 0, 1, 1, 1])
                self.assertEqual(data['positions'].tolist(), [5, 68, 73, 5, 68, 73])
                self.assertEqual(data['token_ids'][0].tolist(), [7, 7, 11, 7, 7, 11])
                for image_index, name in enumerate(('random_rgb', 'geometry')):
                    debug = model.debug_history[image_index]
                    for point_index, (layer, position) in enumerate(
                            [(0, 5), (0, 68), (0, 73), (1, 5), (1, 68), (1, 73)]):
                        np.testing.assert_allclose(
                            x[image_index, point_index], debug[layer]['x'][0, position].numpy(),
                            atol=1e-6)
                        np.testing.assert_allclose(
                            y[image_index, point_index], debug[layer]['y'][0, position].numpy(),
                            atol=1e-6)
            self.assertGreater(model.decode_calls, 0)
            with np.load(out / 'k0.npz', allow_pickle=False) as data:
                self.assertEqual(data['x'].shape, (TINY.language_hidden,))
                self.assertEqual(data['y'].shape, (TINY.kv_dim,))
                self.assertEqual(int(data['layer']), 0)
                self.assertEqual(int(data['position']), 5)
                np.testing.assert_array_equal(data['x'], x[0, 0])
                np.testing.assert_array_equal(data['y'], y[0, 0])
            self.assertEqual((out / 'native.npz').read_bytes(),
                             (out / 'random_rgb' / 'native.npz').read_bytes())

            # Per-image native outputs: logits, ids, EOS bookkeeping and top-5.
            for image_index, name in enumerate(('random_rgb', 'geometry')):
                with np.load(out / name / 'native.npz', allow_pickle=False) as data:
                    ids = data['generated_ids']
                    self.assertEqual(data['input_ids'].tolist(), TINY_IDS)
                    self.assertEqual(data['first_logits'].shape, (TINY.vocab_size,))
                    self.assertEqual(ids.shape, (4,))
                    np.testing.assert_allclose(data['first_logits'],
                                               model.prefill_history[image_index].numpy(), atol=1e-6)
                    self.assertEqual(int(np.argmax(data['first_logits'])), int(ids[0]))
                    self.assertEqual(ids.tolist(), model.generated_history[image_index])
                    self.assertEqual(data['step_top5_ids'].shape, (4, 5))
                    self.assertEqual(data['step_logit_margins'].shape, (4,))
                    self.assertGreaterEqual(float(data['step_logit_margins'].min()), 0.0)
                    eos = np.flatnonzero(np.isin(ids, data['eos_token_ids']))
                    np.testing.assert_array_equal(data['eos_positions'], eos)
                    expected_prefix = ids[:int(eos[0])] if eos.size else ids
                    np.testing.assert_array_equal(data['truncated_ids'], expected_prefix)
                    self.assertEqual(int(data['first_top1_id']), int(ids[0]))
                    decoded = ' '.join(str(int(value)) for value in ids.tolist())
                    self.assertEqual(str(data['generated_text']), decoded)
                    first_logits_sha = native.array_sha256(data['first_logits'])
                summary = manifest['per_image'][name]
                self.assertEqual(summary['generated_ids'], ids.tolist())
                self.assertEqual(summary['eos_positions'], eos.tolist())
                self.assertEqual(summary['first_logits_sha256'], first_logits_sha)
                self.assertIn('generate_s', summary['timing'])
                self.assertGreater(summary['timing']['generate_s'], 0.0)
                self.assertIsNone(summary['memory'])
            self.assertEqual(manifest['memory']['cuda_memory'], None)
            self.assertEqual(manifest['environment']['offline_mock_loader'], True)

            # Calibration summary: compact per-layer/head quantiles, no raw tokens.
            with np.load(out / 'calibration.npz', allow_pickle=False) as data:
                q = len(calibrate.QUANTILES)
                self.assertEqual(data['vision_norm_var'].shape, (2, 2, 2, q))
                self.assertEqual(data['lang_norm_var'].shape, (2, 2, 2, q))
                self.assertEqual(data['vision_mlp_gate'].shape, (2, 2, q))
                self.assertEqual(data['lang_mlp_gate'].shape, (2, 2, q))
                self.assertEqual(data['vision_attn_score'].shape, (2, 2, 2, q))
                self.assertEqual(data['lang_attn_score'].shape, (2, 2, 4, q))
                self.assertEqual(data['lang_attn_denom'].shape, (2, 2, 4, q))
                self.assertEqual(data['vision_attn_valid_pairs'].tolist(),
                                 [[16384, 65536], [16384, 65536]])
                self.assertEqual(data['image_names'].tolist(), ['random_rgb', 'geometry'])
                self.assertEqual(data['image_roles'].tolist(), ['calibration', 'holdout'])
                np.testing.assert_allclose(data['quantiles'], calibrate.QUANTILES, atol=1e-7)
                for key in ('vision_norm_var', 'lang_attn_score', 'vision_mlp_gate'):
                    self.assertTrue(np.isfinite(data[key]).all(), key)
            meta = json.loads((out / 'calibration.json').read_text(encoding='utf-8'))
            self.assertEqual(meta['schema'], calibrate.CALIB_SCHEMA)
            self.assertEqual(meta['images']['calibration'], ['random_rgb'])
            self.assertEqual(meta['images']['holdout'], ['geometry'])
            self.assertIn('prefill only', meta['sampling']['steps'])
            self.assertIn('language_swiglu', meta['sampling'])
            self.assertEqual(meta['structure']['window_index'], layout['window_index'].tolist())
            self.assertNotIn('warning', meta)

            # Fit runs independently on the collected summaries and writes a
            # sibling directory, keeping the oracle manifest valid.
            fit_dir = out.parent / (out.name + '-fit')
            fit = calibrate.run_fit(out, fit_dir, tolerance=5e-2, max_degree=32, margin=0.5,
                                    max_levels=10000, strict_structure=False)
            self.assertEqual(fit['schema'], calibrate.FIT_SCHEMA)
            self.assertTrue((fit_dir / 'calibration_fit.json').is_file())
            self.assertTrue((fit_dir / 'calibration_fit.npz').is_file())
            self.assertEqual(fit['checks']['level_budget_ok'], True)
            self.assertEqual(fit['level_budget']['assumed_max_levels'], 10000)
            self.assertEqual(len(fit['level_budget']['vision_blocks']), 2)
            self.assertEqual(len(fit['level_budget']['decoder_layers']), 2)
            self.assertEqual(fit['fit_npz']['sha256'],
                             native.hash_file(fit_dir / 'calibration_fit.npz'))
            with np.load(fit_dir / 'calibration_fit.npz', allow_pickle=False) as data:
                self.assertIn('lang_attn_score__degree', data.files)
                self.assertEqual(data['lang_attn_score__degree'].shape, (2, 4))
                self.assertEqual(data['vision_norm_var__interval_low'].shape, (2, 2))
            for name in ('vision_norm_var', 'lang_attn_score', 'lang_attn_denom',
                         'lang_mlp_gate', 'vision_mlp_up'):
                self.assertIn(name, fit['operations'])
                self.assertIn('worst_errors', fit['operations'][name])
            # The oracle directory and manifest are unchanged by the fit run.
            self.assertEqual(manifest['files'], native.verify_output_manifest(out)['files'])
            # Writing fit artifacts back into a manifest-bearing oracle is refused.
            with self.assertRaises(ValueError):
                calibrate.run_fit(out, out, tolerance=5e-2, max_degree=32, margin=0.5,
                                  max_levels=10000, strict_structure=False)

    def test_subset_without_calibration_eight_steps(self):
        with tempfile.TemporaryDirectory() as root:
            model, processor, out, manifest = self._run(
                root, images=('random_rgb',), max_new_tokens=8, calibrate_on=False,
                replay_layers='0', replay_positions='first_image')
            self.assertFalse(manifest['calibration']['enabled'])
            self.assertEqual(manifest['calibration']['files'], [])
            self.assertFalse((out / 'calibration.npz').exists())
            self.assertEqual([point['name'] for point in manifest['replay']['points']],
                             ['L0@first_image'])
            with np.load(out / 'replay.npz', allow_pickle=False) as data:
                self.assertEqual(data['x'].shape, (1, 1, TINY.language_hidden))
                self.assertEqual(data['y'].shape, (1, 1, TINY.kv_dim))
            with np.load(out / 'random_rgb' / 'native.npz', allow_pickle=False) as data:
                ids = data['generated_ids']
                self.assertEqual(ids.shape, (8,))
                self.assertEqual(ids.tolist(), model.generated_history[0])
                self.assertEqual(manifest['per_image']['random_rgb']['generated_ids'], ids.tolist())
                self.assertIn(63, ids.tolist())
                self.assertEqual(data['step_top5_ids'].shape, (8, 5))
            self.assertIn('L0@first_image', manifest['replay']['points'][0]['name'])
            self.assertEqual(manifest['replay']['points'][0]['layer'], 0)
            self.assertEqual(manifest['structure']['image_positions'], list(range(5, 69)))
            self.assertEqual(set(manifest['files']), {
                'images.npz', 'structure.npz', 'replay.npz', 'k0.npz', 'native.npz',
                'random_rgb/native.npz'})
            self.assertEqual(len(manifest['files']), 6)

    def test_invalid_requests_before_loading(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            checkpoint = root / 'ckpt'
            checkpoint.mkdir()
            loader = mock_loader(object(), object())

            def fail_loader(_):
                raise AssertionError('loader must not be called')

            out = root / 'oracle'
            with self.assertRaises(ValueError):
                native.run(checkpoint, out, native.Options(max_new_tokens=9),
                           loader=fail_loader, expected=TINY)
            with self.assertRaises(ValueError):
                native.run(checkpoint, out, native.Options(max_new_tokens=0),
                           loader=fail_loader, expected=TINY)
            with self.assertRaises(ValueError):
                native.run(checkpoint, out, native.Options(images=('geometry', 'geometry')),
                           loader=fail_loader, expected=TINY)
            self.assertFalse(out.exists())
            with self.assertRaises(ValueError):
                native.run(checkpoint, REPO_ROOT / 'not-allowed', native.Options(),
                           loader=fail_loader, expected=TINY)

    def test_mock_greedy_mismatch_and_pixel_order_raise(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            with self.assertRaises(RuntimeError):
                self._run(root / 'greedy', break_greedy=True)
            self.assertFalse((root / 'greedy' / 'oracle' / 'manifest.json').exists())
            with self.assertRaises(ValueError):
                self._run(root / 'pixels', corrupt_pixels=True)
            self.assertFalse((root / 'pixels' / 'oracle').exists())

    def test_model_config_mismatch_is_rejected(self):
        model = FakeForConditionalGeneration(TINY)
        with self.assertRaises(ValueError):
            native.check_model_config(model, native.LINGSHU)
        self.assertEqual(native.check_model_config(model, TINY)['language_layers'],
                         TINY.language_layers)

    def test_existing_output_directory_is_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            checkpoint = root / 'ckpt'
            checkpoint.mkdir()
            out = root / 'oracle'
            out.mkdir()
            with self.assertRaises(FileExistsError):
                native.run(checkpoint, out, native.Options(), loader=mock_loader(object(), object()),
                           expected=TINY)


# ---------------------------------------------------------------------------
# Calibration fitting tests
# ---------------------------------------------------------------------------

def _q(samples):
    return np.quantile(samples, calibrate.QUANTILES).astype(np.float32)


def build_calibration_fixture(root, holdout_scale=1.0,
                              calibration_images=('random_rgb', 'color_blocks'),
                              holdout_images=('geometry', 'gradient')):
    """Write a tiny synthetic calibration pair for calibrate.run_fit tests."""
    root = Path(root)
    layout = native.vision_layout(TINY)
    ids = np.asarray(TINY_IDS, dtype=np.int64)
    image_positions = np.flatnonzero(ids == TINY.image_token_id)
    mrope = tiny_mrope_positions(ids, image_positions)
    structure = {
        'side': 224, 'image_grid_thw': [[1, 16, 16]],
        'vision_patches': 256, 'vision_tokens': 64,
        'vision_blocks': TINY.vision_blocks, 'vision_heads': TINY.vision_heads,
        'vision_head_dim': TINY.vision_head_dim, 'vision_hidden': TINY.vision_hidden,
        'full_attention_blocks': list(TINY.fullatt_blocks),
        'window_size': 112, 'spatial_merge_size': 2, 'patch_size': 14,
        'window_index': layout['window_index'].tolist(),
        'cu_window_seqlens': layout['cu_window_seqlens'].tolist(),
        'cu_seqlens': layout['cu_seqlens'].tolist(),
        'language_layers': TINY.language_layers, 'language_heads': TINY.language_heads,
        'kv_heads': TINY.kv_heads, 'language_head_dim': TINY.language_head_dim,
        'language_hidden': TINY.language_hidden, 'vocab_size': TINY.vocab_size,
        'mrope_section': list(TINY.mrope_section),
        'input_length': len(TINY_IDS),
        'image_positions': image_positions.tolist(),
        'mrope_position_ids': mrope.tolist(),
        'rope_delta': int(mrope.max()) + 1 - len(TINY_IDS),
    }
    order = list(calibration_images) + list(holdout_images)
    n_images = len(order)
    rng = np.random.default_rng(2026)
    count = len(calibrate.QUANTILES)

    def draw(shape, sampler):
        values = np.empty((n_images,) + shape + (count,), dtype=np.float32)
        for image in range(n_images):
            scale = 1.0 if image < len(calibration_images) else holdout_scale
            for index in np.ndindex(shape):
                values[(image,) + index] = _q(sampler(rng) * scale)
        return values

    arrays = {
        'vision_norm_var': draw((2, 2), lambda r: np.abs(r.normal(1.0, 0.2, 512)) + 0.1),
        'vision_merger_norm_var': draw((), lambda r: np.abs(r.normal(1.0, 0.2, 512)) + 0.1),
        'lang_norm_var': draw((2, 2), lambda r: np.abs(r.normal(1.0, 0.2, 512)) + 0.1),
        'lang_final_norm_var': draw((), lambda r: np.abs(r.normal(1.0, 0.2, 512)) + 0.1),
        'vision_mlp_gate': draw((2,), lambda r: r.normal(0.0, 1.2, 512)),
        'vision_mlp_up': draw((2,), lambda r: r.normal(0.0, 1.0, 512)),
        'lang_mlp_gate': draw((2,), lambda r: r.normal(0.0, 1.2, 512)),
        'lang_mlp_up': draw((2,), lambda r: r.normal(0.0, 1.0, 512)),
        'vision_merger_gelu': draw((), lambda r: r.normal(0.0, 1.0, 512)),
        'vision_attn_score': draw((2, 2), lambda r: r.normal(0.0, 0.6, 512)),
        'vision_attn_denom': draw((2, 2), lambda r: 1.0 + r.uniform(0.0, 2.0, 512)),
        'vision_attn_row_sum': draw((2, 2), lambda r: r.normal(0.0, 2.0, 512)),
        'lang_attn_score': draw((2, 4), lambda r: r.normal(0.0, 0.6, 512)),
        'lang_attn_denom': draw((2, 4), lambda r: 1.0 + r.uniform(0.0, 2.0, 512)),
        'lang_attn_row_sum': draw((2, 4), lambda r: r.normal(0.0, 2.0, 512)),
        'quantiles': calibrate.QUANTILES.astype(np.float64),
    }
    meta = {
        'schema': calibrate.CALIB_SCHEMA,
        'private': True,
        'images': {'order': order, 'calibration': list(calibration_images),
                   'holdout': list(holdout_images)},
        'structure': structure,
        'sampling': {'steps': 'prefill only'},
    }
    np.savez_compressed(root / 'calibration.npz', **arrays)
    (root / 'calibration.json').write_text(json.dumps(meta), encoding='utf-8')
    return arrays, meta


class CalibrateTests(unittest.TestCase):
    def test_fit_helpers(self):
        self.assertEqual(calibrate.even_rows(10, 4), [0, 3, 6, 9])
        self.assertEqual(calibrate.even_rows(3, 8), [0, 1, 2])
        with self.assertRaises(ValueError):
            calibrate.even_rows(0, 4)
        self.assertEqual(calibrate.quantile_index(0.001), 1)
        self.assertEqual(calibrate.quantile_index(0.999), len(calibrate.QUANTILES) - 2)
        with self.assertRaises(ValueError):
            calibrate.quantile_index(0.1234)
        weights = calibrate.quantile_weights()
        self.assertAlmostEqual(float(weights.sum()), 1.0, places=12)
        self.assertEqual(calibrate.depth_estimate(0), 0)
        self.assertEqual(calibrate.depth_estimate(1), 0)
        self.assertEqual(calibrate.depth_estimate(2), 1)
        self.assertEqual(calibrate.depth_estimate(5), 3)
        self.assertIsNone(calibrate.depth_estimate(None))
        # Narrow domains fit with small degrees and tiny error.
        degree, error, _ = calibrate.fit_polynomial('exp', -1.0, 0.0, tolerance=1e-3, max_degree=16)
        self.assertIsNotNone(degree)
        self.assertLessEqual(error, 1e-3)
        degree, error, _ = calibrate.fit_polynomial('silu', -2.0, 2.0, tolerance=1e-3, max_degree=16)
        self.assertIsNotNone(degree)
        self.assertLessEqual(error, 1e-3)
        # A hopeless budget reports unfit with the best error.
        degree, error, _ = calibrate.fit_polynomial('exp', -30.0, 0.0, tolerance=1e-6, max_degree=2)
        self.assertIsNone(degree)
        self.assertGreater(error, 1e-6)
        with self.assertRaises(ValueError):
            calibrate.fit_polynomial('exp', 1.0, 1.0, tolerance=1e-3, max_degree=4)

    def test_interval_and_holdout_checks(self):
        base = np.quantile(np.linspace(0, 1, 1001), calibrate.QUANTILES)
        calib = np.stack([base, base])[:, None, :]
        raw_low, raw_high, low, high, observed_min, observed_max = calibrate.fit_interval(
            calib, tail=0.001, margin=0.1)
        self.assertAlmostEqual(float(raw_low[0]), 0.001, places=4)
        self.assertAlmostEqual(float(raw_high[0]), 0.999, places=3)
        self.assertLess(float(low[0]), float(raw_low[0]))
        self.assertGreater(float(high[0]), float(raw_high[0]))
        self.assertAlmostEqual(float(observed_max[0]), 1.0, places=3)
        inside = np.repeat(calib[:1], 2, axis=0)
        check = calibrate.check_holdout(inside, low, high)
        self.assertFalse(bool(check['out_of_range'][0]))
        self.assertEqual(float(check['fraction_max'][0]), 0.0)
        outside = inside.copy()
        outside[:, :, 0] = -10.0
        outside[:, :, -1] = 20.0
        check = calibrate.check_holdout(outside, low, high)
        self.assertTrue(bool(check['out_of_range'][0]))
        self.assertGreater(float(check['fraction_max'][0]), 0.0)

    def test_fit_operation_and_holdout_error(self):
        rng = np.random.default_rng(11)
        calib = np.stack([[_q(rng.normal(0, 1.0, 512)) for _ in range(2)],
                          [_q(rng.normal(0, 1.0, 512)) for _ in range(2)]])  # (2 images, 2, Q)
        holdout = np.stack([[_q(rng.normal(0, 1.0, 512)) for _ in range(2)],
                            [_q(rng.normal(0, 1.0, 512)) for _ in range(2)]])
        result = calibrate.fit_operation('vision_mlp_gate', calib, holdout,
                                         tail=0.001, margin=0.5, tolerance=1e-2, max_degree=32)
        self.assertEqual(result['shape'], [2])
        self.assertTrue(bool(result['fitted'].all()))
        self.assertTrue(np.isfinite(result['error']).all())
        self.assertLessEqual(float(result['error'].max()), 1e-2)
        self.assertTrue(np.isfinite(result['holdout_error']).all())
        self.assertLessEqual(float(result['holdout_error'].max()), 1e-2)
        self.assertFalse(bool(result['holdout_out_of_range'].any()))
        bad = holdout.copy()
        bad[:, :, 0] = -100.0
        bad[:, :, -1] = 100.0
        result_bad = calibrate.fit_operation('vision_mlp_gate', calib, bad,
                                             tail=0.001, margin=0.5, tolerance=1e-2, max_degree=32)
        self.assertTrue(bool(result_bad['holdout_out_of_range'].all()))
        # Exp attention interval: polynomial domain is [-width, 0].
        calib_score = np.stack([[_q(rng.normal(0, 1.0, 512))] for _ in range(2)])
        hold_score = np.stack([[_q(rng.normal(0, 1.0, 512))] for _ in range(2)])
        exp_result = calibrate.fit_operation('vision_attn_score', calib_score, hold_score,
                                             tail=0.001, margin=0.25, tolerance=1e-2, max_degree=32)
        width = exp_result['interval_high'] - exp_result['interval_low']
        np.testing.assert_allclose(exp_result['poly_low'], -width)
        np.testing.assert_allclose(exp_result['poly_high'], 0.0)
        self.assertTrue(bool(exp_result['fitted'].all()))
        self.assertTrue(np.isnan(exp_result['holdout_error']).all())
        # Positive-domain reciprocal never gets a domain endpoint at zero.
        denom = np.stack([[_q(1.0 + rng.uniform(0, 2, 512))] for _ in range(2)])
        denom_hold = np.stack([[_q(1.0 + rng.uniform(0, 2, 512))] for _ in range(2)])
        recip = calibrate.fit_operation('vision_attn_denom', denom, denom_hold,
                                        tail=0.001, margin=0.5, tolerance=1e-2, max_degree=40)
        self.assertTrue(bool((recip['poly_low'] > 0).all()))
        self.assertTrue(bool(recip['fitted'].all()))

    def test_run_fit_fixture(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            build_calibration_fixture(root)
            fit_dir = root / 'fit'
            payload = calibrate.run_fit(root, fit_dir, tolerance=1e-2, max_degree=32,
                                        margin=0.25, max_levels=1000, strict_structure=False)
            self.assertEqual(payload['schema'], calibrate.FIT_SCHEMA)
            self.assertEqual(payload['checks'], {
                'out_of_range_ok': True, 'error_ok': True, 'holdout_error_ok': True,
                'level_budget_ok': True, 'all_ok': True})
            self.assertEqual(payload['holdout']['out_of_range_count'], 0)
            budget = payload['level_budget']
            self.assertEqual(len(budget['vision_blocks']), TINY.vision_blocks)
            self.assertEqual(len(budget['decoder_layers']), TINY.language_layers)
            self.assertEqual(budget['within_budget'], True)
            self.assertIsNotNone(budget['total'])
            self.assertTrue((fit_dir / 'calibration_fit.json').is_file())
            with np.load(fit_dir / 'calibration_fit.npz', allow_pickle=False) as data:
                self.assertEqual(data['lang_attn_score__degree'].shape, (2, 4))
                self.assertEqual(data['lang_attn_score__poly_low'].shape, (2, 4))
                self.assertEqual(data['vision_norm_var__holdout_out_of_range'].shape, (2, 2))
                self.assertTrue(np.isfinite(data['vision_mlp_gate__error']).all())
            json_payload = json.loads((fit_dir / 'calibration_fit.json').read_text(encoding='utf-8'))
            self.assertEqual(json_payload['checks']['all_ok'], True)
            self.assertIn('worst_errors', json_payload['operations']['lang_attn_score'])
            self.assertFalse(json_payload['structure_check']['strict_lingshu'])
            # Strict Lingshu structure validation must reject the tiny fixture.
            with self.assertRaises(ValueError):
                calibrate.run_fit(root, fit_dir, tolerance=1e-2, max_degree=32,
                                  margin=0.25, max_levels=1000, strict_structure=True)

    def test_default_fit_output_is_a_sibling_directory(self):
        with tempfile.TemporaryDirectory() as parent:
            parent = Path(parent)
            oracle = parent / 'oracle'
            oracle.mkdir()
            build_calibration_fixture(oracle)
            payload = calibrate.run_fit(oracle, tolerance=1e-2, max_degree=32,
                                        margin=0.25, max_levels=1000, strict_structure=False)
            self.assertTrue((parent / 'oracle-fit' / 'calibration_fit.json').is_file())
            self.assertTrue((parent / 'oracle-fit' / 'calibration_fit.npz').is_file())
            self.assertFalse((oracle / 'calibration_fit.json').exists())
            self.assertEqual(payload['source']['calibration_json_sha256'],
                             native.hash_file(oracle / 'calibration.json'))

    def test_run_fit_flags_out_of_range_error_and_budget(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            build_calibration_fixture(root, holdout_scale=4.0)
            payload = calibrate.run_fit(root, root / 'fit', tolerance=1e-2, max_degree=32,
                                        margin=0.25, max_levels=0, strict_structure=False)
            self.assertFalse(payload['checks']['out_of_range_ok'])
            self.assertGreater(payload['holdout']['out_of_range_count'], 0)
            self.assertFalse(payload['checks']['all_ok'])
            self.assertIsNone(payload['level_budget']['within_budget'])
            entry = payload['holdout']['out_of_range_entries_capped_at_50'][0]
            self.assertIn('op', entry)
            self.assertIn('interval', entry)
            self.assertIn('holdout', entry)
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            build_calibration_fixture(root)
            payload = calibrate.run_fit(root, root / 'fit', tolerance=1e-2, max_degree=32,
                                        margin=0.25, max_levels=1, strict_structure=False)
            self.assertFalse(payload['checks']['level_budget_ok'])
            self.assertFalse(payload['checks']['all_ok'])
            self.assertEqual(payload['level_budget']['within_budget'], False)
            self.assertGreater(payload['level_budget']['total'], 1)
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            build_calibration_fixture(root)
            payload = calibrate.run_fit(root, root / 'fit', tolerance=1e-9, max_degree=2,
                                        margin=0.25, max_levels=1000, strict_structure=False)
            self.assertFalse(payload['checks']['error_ok'])
            self.assertFalse(payload['checks']['all_ok'])
            unfit = {name: item['unfit_count'] for name, item in payload['operations'].items()}
            self.assertGreater(unfit['vision_norm_var'], 0)
            self.assertGreater(unfit['lang_attn_score'], 0)

    def test_structure_validation_and_cli(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            arrays, meta = build_calibration_fixture(root)
            self.assertEqual(calibrate.validate_structure(meta, strict=False)['strict_lingshu'], False)
            with self.assertRaises(ValueError):
                calibrate.validate_structure(meta, strict=True)
            bad = json.loads(json.dumps(meta))
            bad['structure']['window_index'] = bad['structure']['window_index'][:-1]
            with self.assertRaises(ValueError):
                calibrate.validate_structure(bad, strict=False)
            bad = json.loads(json.dumps(meta))
            bad['images']['holdout'] = []
            with self.assertRaises(ValueError):
                calibrate.validate_structure(bad, strict=False)
            bad = json.loads(json.dumps(meta))
            bad['images']['holdout'] = ['random_rgb']
            bad['images']['calibration'] = ['random_rgb']
            with self.assertRaises(ValueError):
                calibrate.validate_structure(bad, strict=False)
            bad = json.loads(json.dumps(meta))
            bad['structure']['cu_window_seqlens'] = [0, 64, 256]
            with self.assertRaises(ValueError):
                calibrate.validate_structure(bad, strict=False)
            # Missing calibration files are reported clearly.
            with tempfile.TemporaryDirectory() as empty:
                with self.assertRaises(FileNotFoundError):
                    calibrate.run_fit(empty)
            # CLI writes fit artifacts and prints a compact summary.
            with tempfile.TemporaryDirectory() as out_root:
                out_root = Path(out_root)
                build_calibration_fixture(out_root)
                real_validate = calibrate.validate_structure

                def lenient(meta, strict=True):
                    return real_validate(meta, strict=False)

                with mock.patch.object(calibrate, 'validate_structure', lenient), \
                        mock.patch('sys.stdout') as stdout:
                    payload = calibrate.main([
                        '--oracle', str(out_root), '--out', str(out_root / 'fit'),
                        '--tolerance', '0.01', '--max-degree', '32', '--margin', '0.25',
                        '--max-levels', '1000',
                    ])
                printed = json.loads(''.join(call.args[0] for call in stdout.write.call_args_list))
                self.assertEqual(printed['stage'], 'calibration_fit_plaintext_only')
                self.assertEqual(payload['checks']['all_ok'], True)
                self.assertTrue((out_root / 'fit' / 'calibration_fit.json').is_file())
                with self.assertRaises(SystemExit):
                    calibrate.main(['--oracle', str(out_root),
                                    '--out', str(REPO_ROOT / 'not-allowed')])


if __name__ == '__main__':
    unittest.main()
