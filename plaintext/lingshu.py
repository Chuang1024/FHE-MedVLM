"""Split a local Qwen2.5-VL checkpoint after its trained visual merger."""
import argparse
from pathlib import Path

from PIL import Image
import torch
from torch.nn import functional as F


def split_inputs(model, ids, grid, features, side=None):
    """One unpadded still image. Rebuild image placeholders and spatial positions together."""
    from transformers.modeling_outputs import BaseModelOutputWithPooling
    if ids.ndim != 2 or ids.size(0) != 1 or grid.shape != (1, 3):
        raise ValueError("expected one prompt and image")
    t, h, w = grid[0].tolist()
    merge = model.config.vision_config.spatial_merge_size
    if t != 1 or h % merge or w % merge:
        raise ValueError("invalid still image grid")
    h, w = h // merge, w // merge
    token = model.config.image_token_id
    positions = torch.where(ids[0] == token)[0]
    if (len(positions) != h * w or int(positions[-1] - positions[0] + 1) != h * w
            or features.shape != (h * w, model.config.text_config.hidden_size)):
        raise ValueError("image span and merger output disagree")
    if side is not None:
        if not 0 < side <= min(h, w):
            raise ValueError("pooling cannot enlarge an image axis")
        spatial = features.T.reshape(1, -1, h, w)
        features = F.adaptive_avg_pool2d(spatial, side).flatten(2)[0].T.contiguous()
        i = int(positions[0])
        ids = torch.cat([ids[:, :i], ids.new_full((1, side**2), token), ids[:, i+h*w:]], dim=1)
        grid = grid.new_tensor([[1, side * merge, side * merge]])
    image = BaseModelOutputWithPooling(pooler_output=(features,))
    return dict(input_ids=ids, attention_mask=torch.ones_like(ids), image_grid_thw=grid,
                mm_token_type_ids=(ids == token).int(), mm_encoder_outputs={"image": image})


@torch.inference_mode()
def compare(model, ids, grid, pixels):
    common = dict(input_ids=ids, attention_mask=torch.ones_like(ids), image_grid_thw=grid,
                  mm_token_type_ids=(ids == model.config.image_token_id).int())

    def score(**kwargs):
        return model(**kwargs, use_cache=False, logits_to_keep=1).logits[0, -1].float()

    native = score(**common, pixel_values=pixels)
    features, = model.get_image_features(pixels, grid, return_dict=True).pooler_output
    split = score(**split_inputs(model, ids, grid, features))
    compressed = score(**split_inputs(model, ids, grid, features, 4))
    return len(features), native, split, compressed


def main(args):
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    processor = AutoProcessor.from_pretrained(args.checkpoint, local_files_only=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.checkpoint, local_files_only=True, dtype="auto").to(args.device).eval()
    messages = [{"role": "user", "content": [{"type": "image"},
                 {"type": "text", "text": args.question}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    with Image.open(args.image) as image:
        x = processor(text=[text], images=[image.convert("RGB")], return_tensors="pt").to(args.device)
    n, original, split, pooled = compare(model, x.input_ids, x.image_grid_thw, x.pixel_values)
    print("Original token count", n)
    print("Split max logit error", (original - split).abs().max().item())
    print("16-token max logit change", (original - pooled).abs().max().item())
    print("Top token unchanged after pooling", bool(original.argmax() == pooled.argmax()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("image", type=Path)
    parser.add_argument("--question", default="描述图中目标的相对大小和明暗。")
    parser.add_argument("--device", default="cuda")
    main(parser.parse_args())
