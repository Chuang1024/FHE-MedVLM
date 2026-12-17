"""Make a private plaintext oracle from a local Lingshu-32B checkpoint on one GPU."""
import argparse
import json
from pathlib import Path

import numpy as np

from .projection import make_rgb, patches
from .weights import SPECS, read_weights


def run(checkpoint, out):
    import torch
    import transformers
    from PIL import Image
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    if transformers.__version__ != '4.51.3':
        raise RuntimeError('use the separate Transformers 4.51.3 reference environment')
    if not torch.cuda.is_available():
        raise RuntimeError('native reference needs CUDA')
    if out.resolve().is_relative_to(Path(__file__).resolve().parents[1]):
        raise ValueError('use a fresh private directory outside the checkout')
    for spec in SPECS.values():
        read_weights(str(checkpoint), spec)
    side = 224
    rgb = make_rgb(side, None)
    processor = AutoProcessor.from_pretrained(
        checkpoint, local_files_only=True, use_fast=False, min_pixels=side**2, max_pixels=side**2)
    conversation = [{'role': 'user', 'content': [
        {'type': 'image'}, {'type': 'text', 'text': 'Describe the visible colors briefly.'}]}]
    prompt = processor.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True)
    batch = processor(text=[prompt], images=[Image.fromarray(rgb)], return_tensors='pt')
    if batch['image_grid_thw'].tolist() != [[1, 16, 16]]:
        raise ValueError('unexpected image grid')
    pixels = batch['pixel_values'].float().cpu().numpy().reshape(256, 3, 2, 14, 14)
    oracle = patches(rgb, side).reshape(256, 3, 14, 14)
    for t in (0, 1):
        np.testing.assert_allclose(pixels[:, :, t], oracle, atol=2e-6, rtol=2e-6)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        checkpoint, torch_dtype=torch.bfloat16, device_map={'': 0},
        local_files_only=True, attn_implementation='sdpa').eval()
    positions = torch.where(batch.input_ids[0] == model.config.image_token_id)[0]
    if positions.numel() != 64 or len(model.visual.blocks) != 32 or len(model.model.layers) != 64:
        raise ValueError('unexpected Lingshu-32B structure')
    pos = int(positions[0])
    record = {}

    def capture(_module, inputs, output):
        if not record:
            record['x'] = inputs[0][0, pos].detach().float().cpu().numpy().copy()
            record['y'] = output[0, pos].detach().float().cpu().numpy().copy()

    hook = model.model.layers[0].self_attn.k_proj.register_forward_hook(capture)
    try:
        with torch.inference_mode():
            result = model.generate(**batch.to('cuda:0'), use_cache=True, do_sample=False,
                                    num_beams=1, max_new_tokens=4, output_logits=True,
                                    return_dict_in_generate=True)
    finally:
        hook.remove()
    logits = result.logits[0][0].float().cpu().numpy()
    if (record['x'].shape != (5120,) or record['y'].shape != (1024,) or
            logits.shape != (152064,) or not np.isfinite(logits).all()):
        raise ValueError('invalid oracle')
    ids = result.sequences[0, batch.input_ids.shape[1]:].cpu().numpy()
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    np.savez(out / 'k0.npz', **record)
    np.savez(out / 'native.npz', rgb=rgb, input_ids=batch.input_ids.cpu().numpy(),
             first_logits=logits, generated_ids=ids)
    print(json.dumps(dict(stage='plaintext_native_only', visual_tokens=64,
                          input_length=batch.input_ids.shape[1], generated=len(ids),
                          first_image_position=pos, peak_allocated=torch.cuda.max_memory_allocated())))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    run(args.checkpoint, args.out)
