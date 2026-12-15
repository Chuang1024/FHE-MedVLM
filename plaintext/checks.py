"""Offline tests. No images or pretrained checkpoints required."""
import unittest

import numpy as np
import torch

from .bridge import mix
from .calibrate import classify, probe
from .generation import evaluate, parse, sentence
from .heads import Evidence, masked_bce
from .isic import targets
from .lingshu import compare, split_inputs


class PlaintextTest(unittest.TestCase):
    def test_generation(self):
        s = sentence([True, False, True])
        self.assertEqual(parse(s), ("大", "低", "右"))
        self.assertIsNone(parse("无法判断"))
        result = evaluate([(s, s, "大，低，右"), (s, s, "大，低，左")])
        self.assertEqual(result["generated_exact"], 0)
        self.assertEqual(result["generated_values"], 1)

    def test_targets(self):
        x = np.zeros((224, 224, 3), dtype=np.uint8)
        m = np.zeros((224, 224), dtype=np.uint8)
        x[:56, -56:] = 200
        m[:56, -56:] = 255
        attrs, cells = targets(x, m)
        np.testing.assert_array_equal(attrs, [0, 1, 1])
        np.testing.assert_array_equal(cells, np.eye(16)[3])
        with self.assertRaises(ValueError):
            targets(x, m * 0)

    def test_missing_labels(self):
        model = Evidence(8, ("tone", "width", "count", "quality"))
        grid, logits = model(torch.randn(2, 17, 8))
        self.assertEqual(grid.shape, (2, 16))
        self.assertEqual(logits.shape, (2, 4))
        labels = torch.ones_like(logits)
        labels[:, 1] = torch.nan
        masked_bce(logits, labels).backward()
        self.assertEqual(model.heads["width"].bias.grad.item(), 0)
        self.assertLess(model.heads["tone"].bias.grad.item(), 0)

    def test_evidence(self):
        codes = torch.eye(2)
        actual = mix(torch.tensor([[0., 0.5, 1.]]), codes)
        torch.testing.assert_close(actual, torch.tensor([[[1., 0.], [.5, .5], [0., 1.]]]))
        y = torch.tensor([False, True, False])
        x = torch.tensor([[1., 2.], [0., 1.], [1., 2.]])
        torch.testing.assert_close(classify(x, probe(x, y)), y)

    def test_qwen_vl_split(self):
        from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration
        cfg = Qwen2_5_VLConfig(
            image_token_id=61, video_token_id=60, vision_start_token_id=62, vision_end_token_id=63,
            vision_config=dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=2,
                               patch_size=2, temporal_patch_size=2, window_size=8,
                               out_hidden_size=32, spatial_merge_size=2, fullatt_block_indexes=[0]),
            text_config=dict(vocab_size=64, hidden_size=32, intermediate_size=64,
                             num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
                             bos_token_id=1, eos_token_id=2,
                             rope_parameters=dict(rope_type="default", rope_theta=10000.,
                                                  mrope_section=[2, 3, 3])))
        torch.manual_seed(123)
        model = Qwen2_5_VLForConditionalGeneration(cfg).eval()
        ids = torch.tensor([[1, 62] + [61] * 24 + [63, 9, 10]])
        grid = torch.tensor([[1, 8, 12]])
        n, orig, full, pooled = compare(model, ids, grid, torch.randn(96, 24))
        self.assertEqual(n, 24)
        torch.testing.assert_close(orig, full, rtol=0, atol=1e-6)
        self.assertTrue(torch.isfinite(pooled).all())
        packed = split_inputs(model, ids, grid, torch.ones(24, 32), 4)
        self.assertEqual(packed["mm_token_type_ids"].sum().item(), 16)
        self.assertEqual(packed["image_grid_thw"].tolist(), [[1, 8, 8]])
        with self.assertRaises(ValueError):
            split_inputs(model, ids, grid, torch.ones(23, 32))


if __name__ == "__main__":
    unittest.main()
