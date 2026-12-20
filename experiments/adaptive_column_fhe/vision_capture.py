"""Capture real Lingshu-32B vision-block-0 activations with the official HF tower.

The official checkpoint is read from an immutable HF revision through pure
byte-range reads (``route_a`` helpers / ``manifest.json`` written by
``tools/fetch_tensors.py``).  Only the `visual.*` tensors needed for the
requested depth are loaded; the 64-layer language model is never constructed.

Outputs (private, outside Git):
  * ``block0.npz``: synthetic images, official processor ``pixel_values`` and
    the block-0 tensors in window order: block input, norm1/norm2 inputs and
    outputs, qkv output, attention-output projection, gate/up/down MLP outputs,
    block output.
  * ``manifest.json``: input/weight hashes, prompt, image generator, versions.

The synthetic image families come from ``route_a.native`` (public, fixed
seeds); the split is 16 calibration / 4 validation / 4 held-out test images.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from route_a import native as image_lib  # noqa: E402

QUESTION = "Describe the visible colors briefly."
SIDE = 224
EPS = 1e-6
FULLATT = (7, 15, 23, 31)
BLOCK0_WEIGHTS = [
    "visual.patch_embed.proj.weight",
    "visual.blocks.0.norm1.weight", "visual.blocks.0.norm2.weight",
    "visual.blocks.0.attn.qkv.weight", "visual.blocks.0.attn.qkv.bias",
    "visual.blocks.0.attn.proj.weight", "visual.blocks.0.attn.proj.bias",
    "visual.blocks.0.mlp.gate_proj.weight", "visual.blocks.0.mlp.gate_proj.bias",
    "visual.blocks.0.mlp.up_proj.weight", "visual.blocks.0.mlp.up_proj.bias",
    "visual.blocks.0.mlp.down_proj.weight", "visual.blocks.0.mlp.down_proj.bias",
]

# name -> (role, generator, seed)
IMAGE_SPECS = [
    ("color_blocks_100", "calibration", "color_blocks", 100),
    ("color_blocks_101", "calibration", "color_blocks", 101),
    ("color_blocks_102", "calibration", "color_blocks", 102),
    ("checkerboard_110", "calibration", "checkerboard", 110),
    ("checkerboard_111", "calibration", "checkerboard", 111),
    ("checkerboard_112", "calibration", "checkerboard", 112),
    ("gradient_120", "calibration", "gradient", 120),
    ("gradient_121", "calibration", "gradient", 121),
    ("gradient_122", "calibration", "gradient", 122),
    ("geometry_130", "calibration", "geometry", 130),
    ("geometry_131", "calibration", "geometry", 131),
    ("geometry_132", "calibration", "geometry", 132),
    ("random_rgb_140", "calibration", "random_rgb", 140),
    ("random_rgb_141", "calibration", "random_rgb", 141),
    ("random_rgb_142", "calibration", "random_rgb", 142),
    ("color_blocks_103", "calibration", "color_blocks", 103),
    ("color_blocks_200", "validation", "color_blocks", 200),
    ("checkerboard_201", "validation", "checkerboard", 201),
    ("gradient_202", "validation", "gradient", 202),
    ("random_rgb_203", "validation", "random_rgb", 203),
    ("geometry_300", "test", "geometry", 300),
    ("random_rgb_301", "test", "random_rgb", 301),
    ("gradient_302", "test", "gradient", 302),
    ("color_blocks_303", "test", "color_blocks", 303),
]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def array_sha256(a: np.ndarray) -> str:
    return sha256_bytes(np.ascontiguousarray(a).tobytes())


IMAGE_SPECS_HOLDOUT2 = [
    ("geometry_400", "test", "geometry", 400),
    ("random_rgb_401", "test", "random_rgb", 401),
    ("gradient_402", "test", "gradient", 402),
    ("checkerboard_403", "test", "checkerboard", 403),
]


def make_images(set_name: str = "main"):
    specs = IMAGE_SPECS if set_name == "main" else IMAGE_SPECS_HOLDOUT2
    images = {}
    for name, role, family, seed in specs:
        rgb = image_lib.GENERATORS[family](seed)
        if rgb.shape != (SIDE, SIDE, 3) or rgb.dtype != np.uint8:
            raise RuntimeError(f"bad image {name}")
        images[name] = (role, family, seed, rgb)
    return images


def read_bf16(path: Path, shape) -> np.ndarray:
    """Raw BF16 tensor -> float64 (exact widening through float32)."""
    raw = np.fromfile(path, dtype="<u2")
    want = int(np.prod(shape))
    if raw.size != want:
        raise ValueError(f"{path}: {raw.size} values, expected {want}")
    f32 = (raw.astype(np.uint32) << 16).view("<f4")
    return f32.reshape(shape).astype(np.float64)


class LocalVisionWeights:
    """`get(name)` over raw BF16 files + manifest, in float64."""

    def __init__(self, root: Path, names=None):
        self.root = Path(root)
        self.manifest = json.loads((self.root / "manifest.json").read_text())
        self.shapes = {k: tuple(v["shape"]) for k, v in self.manifest["tensors"].items()}
        self.names = list(names) if names is not None else list(self.shapes)
        self._cache = {}

    def get(self, name: str) -> np.ndarray:
        if name not in self._cache:
            t = self.manifest["tensors"][name]
            self._cache[name] = read_bf16(self.root / t["path"], t["shape"])
        return self._cache[name]

    def __getitem__(self, name: str) -> np.ndarray:
        return self.get(name)


def torch_bf16(path: Path, shape):
    import torch
    raw = np.fromfile(path, dtype=np.uint16)
    if raw.size != int(np.prod(shape)):
        raise ValueError(f"bad BF16 tensor size at {path}")
    t = torch.from_numpy(raw.view(np.int16).copy()).view(torch.bfloat16).reshape(shape)
    return t


def load_vision_tower(weights_dir: Path, layers: int):
    """Official HF 4.51.3 vision tower with only the requested blocks loaded."""
    import torch
    import transformers
    from transformers import Qwen2_5_VLConfig
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
        Qwen2_5_VisionTransformerPretrainedModel,
    )
    if transformers.__version__ != "4.51.3":
        raise RuntimeError("use the separate Transformers 4.51.3 reference environment")
    meta_dir = Path(weights_dir) / "meta"
    manifest = json.loads((Path(weights_dir) / "manifest.json").read_text())
    cfg = Qwen2_5_VLConfig.from_pretrained(str(meta_dir))
    vcfg = cfg.vision_config
    vcfg._attn_implementation = "sdpa"
    vision = Qwen2_5_VisionTransformerPretrainedModel._from_config(vcfg)
    names = [n for n in manifest["tensors"] if n.startswith("visual.")]
    if layers == 1:
        names = [n for n in names if n in BLOCK0_WEIGHTS]
    state = {}
    for name in names:
        t = manifest["tensors"][name]
        state[name[len("visual."):]] = torch_bf16(Path(weights_dir) / t["path"], t["shape"])
    missing, unexpected = vision.load_state_dict(state, strict=False)
    if unexpected:
        raise RuntimeError(f"unexpected vision keys: {unexpected[:5]}")
    required = [n[len("visual."):] for n in names]
    still = [k for k in required if k in missing]
    if still:
        raise RuntimeError(f"vision weights missing: {still[:5]}")
    if layers == 1:
        vision.blocks = torch.nn.ModuleList([vision.blocks[0]])
    elif layers != 32:
        if not (1 < layers < 32):
            raise ValueError("layers must be in 1..32")
        vision.blocks = torch.nn.ModuleList(list(vision.blocks[:layers]))
    vision = vision.to(device=os.environ.get("VISION_CAPTURE_DEVICE", "cuda"), dtype=torch.bfloat16).eval()
    return vision, cfg, list(names)


def build_prompt(processor):
    conv = [{"role": "user", "content": [
        {"type": "image"}, {"type": "text", "text": QUESTION}]}]
    return processor.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)


def capture_taps(vision, layers: int):
    """Register hooks for block 0 (and the merged vision output when layers=32)."""
    caps = {}
    handles = []
    block = vision.blocks[0]

    def keep(name):
        def hook(module, args, kwargs, output):
            out = output[0] if isinstance(output, (tuple, list)) else output
            caps[name] = out.detach().float().cpu().numpy()
        return hook

    def keep_pre(name):
        def hook(module, args, kwargs):
            x = args[0] if args else kwargs.get("hidden_states")
            caps[name] = x.detach().float().cpu().numpy()
        return hook

    def keep_norm(name):
        def hook(module, inputs, output):
            caps[name + "_in"] = inputs[0].detach().float().cpu().numpy()
            caps[name + "_out"] = output.detach().float().cpu().numpy()
        return hook

    handles.append(block.register_forward_pre_hook(keep_pre("block_in"), with_kwargs=True))
    handles.append(block.register_forward_hook(keep("block_out"), with_kwargs=True))
    handles.append(block.norm1.register_forward_hook(keep_norm("norm1")))
    handles.append(block.attn.qkv.register_forward_hook(keep("qkv_out"), with_kwargs=True))
    handles.append(block.attn.proj.register_forward_hook(keep("attn_proj_out"), with_kwargs=True))
    handles.append(block.norm2.register_forward_hook(keep_norm("norm2")))
    handles.append(block.mlp.gate_proj.register_forward_hook(keep("gate_out"), with_kwargs=True))
    handles.append(block.mlp.up_proj.register_forward_hook(keep("up_out"), with_kwargs=True))
    handles.append(block.mlp.down_proj.register_forward_hook(keep("down_out"), with_kwargs=True))
    if layers == 32:
        def vision_out(module, args, kwargs, output):
            caps["vision_out"] = output.detach().float().cpu().numpy()
        handles.append(vision.register_forward_hook(vision_out, with_kwargs=True))
    return caps, handles


def numpy_block0_reference(rgb, weights: LocalVisionWeights):
    """Pure-NumPy block-0 reference from the same official preprocessing."""
    from route_a.projection import patches
    from route_a.qwen25vl import vision_ref
    from route_a.qwen25vl.positions import vision_rope_angles, window_plan
    from route_a.qwen25vl.spec import load_spec

    spec = load_spec()
    v = spec.vision
    plan = window_plan((1, v.scan[0], v.scan[1]), v.merge, v.patch, v.window)
    patch_rows = patches(rgb, SIDE)
    w_patch = vision_ref.vision_patch_matrix(weights["visual.patch_embed.proj.weight"])
    emb = patch_rows @ w_patch.T
    x = emb[plan.patch_order]
    cos, sin = vision_rope_angles(plan.coords, head_dim=v.head_dim, theta=v.rope_theta)
    taps = {}
    x = x + vision_ref._attn(
        vision_ref.rms_norm(x, weights["visual.blocks.0.norm1.weight"]),
        weights, 0, cos, sin, full=False, window=plan.patches_per_window, taps=taps)
    x_after_attn = x
    taps["block_in"] = emb[plan.patch_order]
    taps["norm1_in"] = emb[plan.patch_order]
    taps["norm2_in"] = x_after_attn
    mlp = vision_ref._mlp(
        vision_ref.rms_norm(x_after_attn, weights["visual.blocks.0.norm2.weight"]), weights, 0)
    taps["down_out"] = mlp
    taps["block_out"] = x_after_attn + mlp
    return taps, patch_rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--weights", required=True, help="dir with meta/ and tensors/ from fetch_tensors.py")
    ap.add_argument("--out", required=True, help="fresh private output directory")
    ap.add_argument("--layers", type=int, default=1, choices=[1, 32])
    ap.add_argument("--set", default="main", choices=["main", "holdout2"],
                    help="main 16/4/4 split, or the fresh 4-image holdout2")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--numpy-check", action="store_true", help="compare block 0 with route_a.qwen25vl.vision_ref")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)

    import torch
    from PIL import Image
    from transformers import AutoProcessor

    out = Path(a.out)
    if out.exists():
        raise FileExistsError(f"out dir already exists: {out}")
    out.mkdir(parents=True)
    weights_dir = Path(a.weights)
    meta_dir = weights_dir / "meta"
    manifest = json.loads((weights_dir / "manifest.json").read_text())
    os.environ.setdefault("LINGSHU_CONFIG", str(meta_dir / "config.json"))

    t0 = time.time()
    processor = AutoProcessor.from_pretrained(
        str(meta_dir), local_files_only=True, use_fast=False,
        min_pixels=SIDE * SIDE, max_pixels=SIDE * SIDE)
    prompt = build_prompt(processor)
    vision, cfg, used_names = load_vision_tower(weights_dir, a.layers)
    caps, handles = capture_taps(vision, a.layers)
    images = make_images(a.set)
    if a.limit:
        images = dict(list(images.items())[:a.limit])

    rows = {}
    image_meta = []
    pixel_values_list = []
    rgb_list = []
    for name, (role, family, seed, rgb) in images.items():
        caps.clear()
        batch = processor(text=[prompt], images=[Image.fromarray(rgb)], return_tensors="pt")
        pv = batch["pixel_values"].to(device=a.device, dtype=torch.bfloat16)
        grid = batch["image_grid_thw"].to(device=a.device)
        if tuple(grid[0].tolist()) != (1, 16, 16):
            raise RuntimeError(f"unexpected grid {grid.tolist()}")
        with torch.no_grad():
            vision(pv, grid_thw=grid)
        torch.cuda.synchronize()
        for k, v in caps.items():
            rows.setdefault(k, []).append(v.astype(np.float32))
        pixel_values_list.append(batch["pixel_values"].numpy().astype(np.float32))
        rgb_list.append(rgb)
        image_meta.append({
            "name": name, "role": role, "family": family, "seed": seed,
            "rgb_sha256": array_sha256(rgb), "pixel_values_sha256":
                array_sha256(batch["pixel_values"].numpy()),
        })
        print(f"[capture] {name} {role} {family} seed={seed} taps={sorted(caps)}", flush=True)

    for h in handles:
        h.remove()

    arrays = {k: np.stack(v) for k, v in rows.items()}
    arrays["pixel_values"] = np.stack(pixel_values_list)
    arrays["rgb"] = np.stack(rgb_list)
    names = list(images)
    arrays["image_names"] = np.array(names)
    arrays["image_roles"] = np.array([images[n][0] for n in names])
    np.savez_compressed(out / "block0.npz", **arrays)

    # Optional independent pure-NumPy check of block 0 for the first image.
    check = None
    if a.numpy_check and a.layers == 1:
        wts = LocalVisionWeights(weights_dir, used_names)
        ref, patch_rows = numpy_block0_reference(images[names[0]][3], wts)
        check = {}
        for k in ("block_in", "norm2_in", "down_out", "block_out"):
            got = arrays[k][0]
            diff = got - ref[k]
            check[k] = {
                "max_abs": float(np.max(np.abs(diff))),
                "rel_l2": float(np.linalg.norm(diff) / max(np.linalg.norm(ref[k]), 1e-30)),
                "ref_absmax": float(np.max(np.abs(ref[k]))),
            }
        print("[numpy-check]", json.dumps(check), flush=True)

    manifest_out = {
        "schema": "adaptive_column_fhe.vision_capture.v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": "lingshu-medical-mllm/Lingshu-32B",
        "revision": manifest.get("revision"),
        "source": manifest.get("source"),
        "prompt": prompt,
        "question": QUESTION,
        "side": SIDE,
        "grid_thw": [[1, 16, 16]],
        "layers": a.layers,
        "image_set": a.set,
        "full_attention_blocks": list(FULLATT),
        "eps": EPS,
        "split": {role: [m["name"] for m in image_meta if m["role"] == role]
                  for role in ("calibration", "validation", "test")},
        "images": image_meta,
        "weights": {
            "sha256": {n: manifest["tensors"][n]["sha256"] for n in used_names},
            "shapes": {n: manifest["tensors"][n]["shape"] for n in used_names},
            "metadata_sha256": manifest.get("metadata", {}),
        },
        "arrays": {k: {"shape": list(v.shape), "dtype": str(v.dtype)} for k, v in arrays.items()},
        "numpy_check": check,
        "environment": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "transformers": __import__("transformers").__version__,
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        "elapsed_s": time.time() - t0,
    }
    (out / "manifest.json").write_text(json.dumps(manifest_out, indent=1))
    print(f"[capture] wrote {out} in {time.time()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
