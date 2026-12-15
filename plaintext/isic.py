"""Cache image-only ViT features and separate mask-derived research targets."""
import argparse
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

VIT = "google/vit-base-patch16-224"
REVISION = "3f49326eb077187dfe1c2a2bb15fbd74e6ab91e3"
TASKS = ("area", "luma", "side")


def pixels(image):
    return np.asarray(image.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR))


def targets(rgb, mask):
    """Three binary proxies and a soft foreground map. No physical units."""
    fg = mask > 127
    if fg.shape != rgb.shape[:2] or not fg.any():
        raise ValueError("invalid foreground mask")
    y = rgb[fg] @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    right = (np.nonzero(fg)[1].mean() + 0.5) >= fg.shape[1] / 2
    labels = [fg.mean() >= 0.20, y.mean() >= 128, right]
    cells = fg.reshape(4, 56, 4, 56).mean((1, 3)).reshape(16)
    return np.array(labels, dtype=np.float32), cells.astype(np.float32)


def load_vit(device):
    from transformers import ViTModel
    model = ViTModel.from_pretrained(VIT, revision=REVISION, local_files_only=True,
                                     add_pooling_layer=False)
    return model.eval().to(device).requires_grad_(False)


@torch.no_grad()
def encode(model, images):
    x = torch.as_tensor(np.stack(images), device=model.device, dtype=torch.float32)
    x = x.permute(0, 3, 1, 2) / 127.5 - 1
    hidden = model(x, output_hidden_states=True).hidden_states
    # Use spatial features before the final ViT blocks mix in more global context.
    patches = hidden[8][:, 1:].transpose(1, 2).reshape(len(x), -1, 14, 14)
    patches = F.interpolate(patches, size=(28, 28), mode="nearest")
    grid = F.avg_pool2d(patches, 7).flatten(2).transpose(1, 2)
    return torch.cat((grid, hidden[-1][:, :1]), dim=1).float().cpu()


def samples(root, split):
    stem = f"ISBI2016_ISIC_Part1_{split}"
    with ZipFile(root / f"{stem}_Data.zip") as images, ZipFile(
            root / f"{stem}_GroundTruth.zip") as masks:
        names = sorted(n for n in images.namelist() if n.endswith(".jpg"))
        for name in names:
            key = Path(name).stem
            with Image.open(BytesIO(images.read(name))) as im:
                rgb = pixels(im)
                size = im.size
            mask = f"{stem}_GroundTruth/{key}_Segmentation.png"
            with Image.open(BytesIO(masks.read(mask))) as im:
                if im.size != size:
                    raise ValueError(f"mismatched mask for {key}")
                m = np.asarray(im.convert("L").resize((224, 224), Image.Resampling.NEAREST))
            yield key, rgb, *targets(rgb, m)


def cache(model, root, split, batch):
    ids, images, labels, cells, features = [], [], [], [], []
    for key, image, label, grid in samples(root, split):
        ids.append(key)
        images.append(image)
        labels.append(label)
        cells.append(grid)
        if len(images) == batch:
            features.append(encode(model, images))
            images.clear()
            if len(ids) % (8 * batch) == 0:
                print(split, len(ids), flush=True)
    if images:
        features.append(encode(model, images))
    if len(ids) != {"Training": 900, "Test": 379}[split] or len(set(ids)) != len(ids):
        raise ValueError("unexpected ISIC 2016 split")
    data = dict(ids=ids, x=torch.cat(features), y=torch.tensor(np.stack(labels)),
                cells=torch.tensor(np.stack(cells)), tasks=TASKS, vit=REVISION)
    torch.save(data, root / f"{split}.pt")
    print(split, data["x"].shape, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--split", choices=["Training", "Test"], nargs="+",
                        default=["Training", "Test"])
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    vit = load_vit(args.device)
    for part in args.split:
        cache(vit, args.root, part, args.batch)
