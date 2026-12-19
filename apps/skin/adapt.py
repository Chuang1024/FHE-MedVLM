"""Local, supervised adaptation of the original ViT-GPT2 cross-attention weights.

Requires a local converted baseline and manually reviewed training pairs. This is
an offline training tool, never a fallback for encrypted client inference.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path

from experiments.perseus_vit_gpt2 import weights as W


def read_pairs(manifest, tokenizer):
    from PIL import Image

    root = manifest.resolve().parent
    with manifest.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ["png", "caption"]:
            raise ValueError("CSV header must be png,caption")
        for i, row in enumerate(reader, 2):
            if None in row or not row["png"] or not (row["caption"] or "").strip():
                raise ValueError(f"Missing values or extra fields on line {i}")
            image = (root / row["png"]).resolve()
            if not image.is_relative_to(root) or image.suffix.lower() != ".png":
                raise ValueError(f"Expected a local PNG below the CSV directory on line {i}")
            with Image.open(image, formats=["PNG"]) as im:
                if im.size != (W.IMG, W.IMG) or im.getexif() or getattr(im, "is_animated", False):
                    raise ValueError(f"Expected a single 224px crop without EXIF on line {i}")
                im.load()
            ids = tokenizer.encode(row["caption"].strip(), add_special_tokens=False)
            if not ids or len(ids) >= W.MAX_NEW or any(not 0 <= t < W.EOS for t in ids):
                raise ValueError(f"Expected 1–15 ordinary GPT-2 tokens on line {i}. Reserve one for EOS.")
            yield image, ids


def check_config(config):
    for section, required in {
        "encoder": dict(model_type="vit", hidden_size=768, patch_size=16, image_size=224,
                        num_attention_heads=12, num_hidden_layers=12, num_channels=3,
                        intermediate_size=3072, hidden_act="gelu", layer_norm_eps=W.ENC_LN_EPS),
        "decoder": dict(model_type="gpt2", n_layer=12, n_head=12, n_embd=768, vocab_size=W.VOCAB,
                        activation_function="gelu_new", layer_norm_epsilon=W.DEC_LN_EPS,
                        add_cross_attention=True, is_decoder=True),
    }.items():
        for key, value in required.items():
            if config[section].get(key) != value:
                raise ValueError(f"Incompatible baseline: {section}.{key} != {value}")
    if config.get("decoder_start_token_id") != W.BOS:
        raise ValueError("Unexpected start token")


def select_layers(model):
    # Freeze both backbones. Only K/V, Q, output and their cross-attention LN change.
    model.requires_grad_(False).eval()
    selected = {}
    for i, block in enumerate(model.decoder.transformer.h):
        for group in ("crossattention", "ln_cross_attn"):
            for name, p in getattr(block, group).named_parameters():
                selected[f"decoder.transformer.h.{i}.{group}.{name}"] = p.requires_grad_(True)
    if len(selected) != W.N_LAYERS * 8:
        raise ValueError("Unexpected GPT-2 cross-attention parameter layout")
    return selected


def step(model, optimizer, pixels, ids):
    import torch
    optimizer.zero_grad(set_to_none=True)
    start = torch.tensor([[W.BOS, *ids]], device=pixels.device)
    target = torch.tensor([*ids, W.EOS], device=pixels.device)
    logits = model(pixel_values=pixels, decoder_input_ids=start, use_cache=False).logits[0]
    loss = torch.nn.functional.cross_entropy(logits, target)
    if not torch.isfinite(loss):
        raise ArithmeticError("Non-finite training loss")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    return loss.item()


def export(base, dest, updates):
    from safetensors.torch import load_file, save_file

    # Preserve legacy encoder keys and tied vocabulary for the existing Perseus store.
    # Recent transformers versions would rename the ViT layers on save_pretrained.
    weights = load_file(str(base / "model.safetensors"))
    for key, p in updates.items():
        if weights[key].shape != p.shape:
            raise ValueError(f"Layout changed for {key}")
        weights[key] = p.detach().cpu().to(weights[key].dtype).contiguous()
    dest.mkdir(parents=True, exist_ok=False)
    for name in ("config.json", "preprocessor_config.json", "merges.txt", "vocab.json",
                 "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        if (base / name).is_file():
            shutil.copyfile(base / name, dest / name)
    checkpoint = dest / "model.safetensors"
    save_file(weights, str(checkpoint), metadata={"format": "pt"})
    with checkpoint.open("rb") as f:
        fingerprint = hashlib.file_digest(f, "sha256").hexdigest()
    (dest / "skin.json").write_text(json.dumps({
        "weights_sha256": fingerprint, "updated_tensors": len(updates),
        "max_new_tokens": W.MAX_NEW, "ckks_calibrated": False, "ckks_verified": False,
    }, indent=2), encoding="utf8")


def main():
    import torch
    from safetensors import safe_open
    from transformers import AutoTokenizer, VisionEncoderDecoderModel

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="Omit for input checks only")
    parser.add_argument("--epochs", type=int, default=1)
    args = parser.parse_args()
    base = args.base.resolve()
    check_config(json.loads((base / "config.json").read_text(encoding="utf8")))
    with safe_open(base / "model.safetensors", framework="pt") as weights:
        if "encoder.encoder.layer.0.attention.attention.query.weight" not in weights.keys():
            parser.error("Expected the original Perseus-compatible tensor names")
    tok = AutoTokenizer.from_pretrained(str(base), local_files_only=True)
    if len(tok) != W.VOCAB or tok.eos_token_id != W.EOS:
        parser.error("Incompatible tokenizer")
    pairs = list(read_pairs(args.pairs, tok))
    if not pairs or args.epochs < 1:
        parser.error("Need training examples and positive epochs")
    print(f"{len(pairs)} validated training pairs")
    if not args.output:
        return
    if args.output.exists():
        parser.error("Choose a new output directory")
    torch.manual_seed(17)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, info = VisionEncoderDecoderModel.from_pretrained(
        str(base), local_files_only=True, use_safetensors=True, output_loading_info=True)
    if info.get("missing_keys") or info.get("mismatched_keys"):
        raise ValueError("Incomplete baseline checkpoint")
    model = model.float().to(device)
    params = select_layers(model)
    optimizer = torch.optim.AdamW(params.values(), lr=2e-5)
    for epoch in range(args.epochs):
        loss = 0.0
        for j in torch.randperm(len(pairs)).tolist():
            image, ids = pairs[j]
            pixels = torch.as_tensor(W.preprocess_image(image)[None], dtype=torch.float32, device=device)
            loss += step(model, optimizer, pixels, ids)
        print(f"Epoch {epoch+1}, mean loss {loss/len(pairs):.5f}")
    export(base, args.output, params)
    print("New weights require independent calibration and CKKS verification.")


if __name__ == "__main__":
    main()
