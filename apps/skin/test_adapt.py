"""CPU-only wiring checks. All pixels and parameters are synthetic."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from . import adapt
from experiments.perseus_vit_gpt2 import client, weights as W


class TestSkin(unittest.TestCase):
    def test_crop(self):
        class Tokens:
            @staticmethod
            def encode(text, **kwargs):
                return [500] * len(text.split())

        with tempfile.TemporaryDirectory() as temp:
            d = Path(temp)
            Image.new("RGB", (224, 224), (90, 150, 17)).save(d / "crop.png")
            csv = d / "pairs.csv"
            csv.write_text("png,caption\ncrop.png,synthetic square\n")
            [(img, ids)] = list(adapt.read_pairs(csv, Tokens))
            self.assertEqual(ids, [500, 500])
            rows = W.image_rows(img)
            self.assertEqual(rows.shape, (197, 768))
            self.assertEqual(client.pad_image_rows(rows).shape, (256, 768))
            for bad in ("../crop.png,test", "crop.png," + "long " * 16, "crop.png,"):
                csv.write_text("png,caption\n" + bad)
                with self.assertRaises(ValueError):
                    list(adapt.read_pairs(csv, Tokens))

    def test_train_export(self):
        # Smaller widths for CI. Use the same named blocks, 12 layers and vocabulary.
        import torch
        from safetensors.torch import save_file
        from transformers import GPT2Config, ViTConfig, VisionEncoderDecoderConfig, VisionEncoderDecoderModel
        torch.manual_seed(3)
        enc = ViTConfig(hidden_size=48, intermediate_size=192, num_attention_heads=3, num_hidden_layers=1)
        dec = GPT2Config(n_layer=12, n_head=3, n_embd=48, is_decoder=True, add_cross_attention=True)
        conf = VisionEncoderDecoderConfig.from_encoder_decoder_configs(enc, dec)
        conf.tie_word_embeddings = False
        model = VisionEncoderDecoderModel(conf)
        params = adapt.select_layers(model)
        self.assertEqual(len(params), 96)
        self.assertFalse(any(p.requires_grad for p in model.encoder.parameters()))
        self.assertFalse(model.decoder.lm_head.weight.requires_grad)
        key = "decoder.transformer.h.0.crossattention.c_attn.weight"
        before = params[key].detach().clone()
        optimizer = torch.optim.AdamW(params.values(), lr=2e-5)
        loss = adapt.step(model, optimizer, torch.randn(1, 3, 224, 224), [35, 55])
        self.assertTrue(np.isfinite(loss))
        self.assertFalse(torch.equal(before, params[key]))
        with tempfile.TemporaryDirectory() as temp:
            d = Path(temp)
            conf.to_json_file(d / "config.json", use_diff=False)
            save_file({k: torch.zeros_like(v) for k, v in params.items()}, d / "model.safetensors")
            dest = d / "new"
            adapt.export(d, dest, params)
            store = W.VitGpt2Store("decoder", str(dest))
            for i in range(12):
                arr = store.tensor(f"transformer.h.{i}.xattn.kv.weight")
                expected = params[f"decoder.transformer.h.{i}.crossattention.c_attn.weight"]
                np.testing.assert_array_equal(arr, expected.detach().numpy().T)
            self.assertFalse(json.loads((dest / "skin.json").read_text())["ckks_verified"])


if __name__ == "__main__":
    unittest.main()
