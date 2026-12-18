"""Native plaintext reference and per-layer calibration for Lingshu-32B (Route A).

The oracle is private: it is written outside the checkout, never committed, and
kept separate from the CKKS runs.  It provides the plaintext side of the
comparison required by DSH.md sections 2 and 4:

* fixed, public, synthetic 224x224 images (six seeds, four image families) and a
  fixed public question; no patient data and no prompt derived from labels;
* native greedy generation (``do_sample=False``, no repetition penalty, no EOS
  early stop) with the original image, input ids, first-step full-vocabulary
  logits, generated ids and per-step top-5 logits;
* the K-projection input (after ``input_layernorm``) and output at the first
  image position of layer 0, plus optional replay points at other layers and
  positions for operator-level comparisons with ciphertext;
* optional per-layer calibration summaries (``--calibrate``): RMSNorm input
  variance/mean, SwiGLU gate/up amplitudes, attention score ranges/row sums per
  layer and per head, softmax denominators, and the window/full-attention block
  indices plus mRoPE positions.  Only compact quantile summaries are stored, not
  per-token activation tensors.  ``route_a.calibrate`` fits and validates the
  nonlinearity intervals;
* an immutable manifest with file SHA-256 values, versions, pinned checkpoint
  metadata hashes, prompt, seeds and image-generator code hash.

Server commands (run only after the checkpoint and the Transformers 4.51.3
reference environment are ready; see the workspace note
``work/route_a/notes/native.md``, which is kept outside this checkout)::

    "$REF_PY" -m route_a.native --checkpoint "$CKPT" --out "$RUN/oracle"
    "$REF_PY" -m route_a.native --checkpoint "$CKPT" --out "$RUN/oracle-calib" --calibrate
    "$REF_PY" -m route_a.calibrate --oracle "$RUN/oracle-calib" \\
        --out "$RUN/oracle-calib-fit"
    "$P" -m route_a.demo --backend perseus --store "$STORE_DIR" \\
        --stage k0 --native "$RUN/oracle/k0.npz" --channels 1024 --mode bf16

Only the plaintext oracle is produced here; no ciphertext or key is involved.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import calibrate
from .projection import patches
from .weights import SPECS, read_weights

# ---------------------------------------------------------------------------
# Fixed model structure, public prompt and pinned checkpoint revision
# ---------------------------------------------------------------------------

SIDE = 224
IMAGE_GRID = [[1, 16, 16]]
VISION_PATCHES = 256
VISION_TOKENS = 64
FULL_ATTENTION_BLOCKS = (7, 15, 23, 31)

PINNED_REVISION = '36b98277cacb60db86f34b75ce0540b1ea35183c'
# SHA-256 of the Lingshu-32B metadata files at PINNED_REVISION.  Observed
# hashes are recorded in the manifest; a mismatch warns when the pinned
# revision is claimed, and the pinned patch/K tensor hashes are always checked
# before the real model is loaded.
PINNED_METADATA = {
    'config.json': '57495afda8338a0c258253984ff33c1634bcf6ac5709b0922763dc3968d5dc1e',
    'generation_config.json': '11c32bf551cf5cceeca5d418bf0d946cbe18820a45c5a6691b248431e899257f',
    'preprocessor_config.json': '549c158011407dfb750d9ec578047cf76f5bfe365cd0aa069a50137d3f98d9dd',
    'tokenizer_config.json': '1c0e2bd505ba5f4617c8ba29c191a4cd41b49ddf5507485ea33c843dd3934ac5',
    'model.safetensors.index.json': 'c4702e2a8542d14a511a510c8972b8696accafcbdb534af79cd93c373ef4a678',
}
METADATA_FILES = tuple(PINNED_METADATA)

PUBLIC_PROMPT = 'Describe the visible colors and shapes briefly.'
ADD_GENERATION_PROMPT = True
MAX_NEW_TOKENS_LIMIT = 8
DEFAULT_MAX_NEW_TOKENS = 4
DEFAULT_REPLAY_LAYERS = '0,1,7,15,31,63'
DEFAULT_REPLAY_POSITIONS = 'first_image,last_image'
POSITION_SELECTORS = ('first_image', 'last_image', 'first_text', 'last_prompt')

ORACLE_SCHEMA = 'route_a.native.oracle.v1'
CALIBRATION_SCHEMA = calibrate.CALIB_SCHEMA
DEFAULT_BATCH_KEYS = ('input_ids', 'attention_mask', 'pixel_values', 'image_grid_thw')


def build_conversation():
    """Public, fixed conversation; no private data or label-derived prompt."""
    return [{'role': 'user', 'content': [
        {'type': 'image'}, {'type': 'text', 'text': PUBLIC_PROMPT}]}]


# ---------------------------------------------------------------------------
# Deterministic synthetic image families
# ---------------------------------------------------------------------------

def _palette():
    return np.array([
        [220, 40, 40], [40, 120, 220], [40, 180, 80], [240, 200, 40],
        [240, 140, 30], [150, 60, 200], [40, 200, 200], [245, 245, 245],
        [30, 30, 30], [160, 110, 70], [240, 120, 180], [110, 110, 240],
        [170, 220, 60], [200, 200, 120], [90, 160, 130], [250, 160, 100],
    ], dtype=np.uint8)


def _gen_random_rgb(seed):
    return np.random.default_rng(seed).integers(0, 256, (SIDE, SIDE, 3), dtype=np.uint8)


def _gen_color_blocks(seed):
    palette = _palette()
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(palette))[:16]
    blocks = palette[order].reshape(4, 4, 3)
    return np.repeat(np.repeat(blocks, 56, axis=0), 56, axis=1)


def _gen_checkerboard(seed):
    palette = _palette()
    rng = np.random.default_rng(seed)
    colors = palette[rng.choice(len(palette), size=2, replace=False)]
    y, x = np.mgrid[0:8, 0:8]
    pattern = ((y + x) % 2).astype(bool)
    cells = np.where(pattern[..., None], colors[0], colors[1])
    return np.repeat(np.repeat(cells, 28, axis=0), 28, axis=1)


def _gen_geometry(seed):
    rng = np.random.default_rng(seed)
    img = np.empty((SIDE, SIDE, 3), dtype=np.uint8)
    img[:] = (245, 245, 240)
    y, x = np.mgrid[0:SIDE, 0:SIDE]
    # Fixed palette and shape family; the seed only shifts the shapes by a few
    # pixels, so the image remains a recognisable solid-geometry test card.
    x0 = 150 + int(rng.integers(-4, 5))
    y0 = 25 + int(rng.integers(-4, 5))
    img[(x >= x0) & (x < x0 + 52) & (y >= y0) & (y < y0 + 58)] = (240, 200, 40)
    apex_x = 110 + int(rng.integers(-5, 6))
    apex_y = 34 + int(rng.integers(-4, 5))
    base_y = 96 + int(rng.integers(-4, 5))
    half = 50 + int(rng.integers(-5, 6))
    width_y = half * (y - apex_y) / max(base_y - apex_y, 1)
    img[(y >= apex_y) & (y <= base_y) & (np.abs(x - apex_x) <= width_y)] = (40, 170, 80)
    x0 = 134 + int(rng.integers(-4, 5))
    y0 = 130 + int(rng.integers(-4, 5))
    img[(x >= x0) & (x < x0 + 54) & (y >= y0) & (y < y0 + 54)] = (40, 110, 220)
    cx = 64 + int(rng.integers(-4, 5))
    cy = 162 + int(rng.integers(-4, 5))
    img[(x - cx) ** 2 + (y - cy) ** 2 <= 34 ** 2] = (220, 50, 50)
    return img


def _gen_gradient(seed):
    rng = np.random.default_rng(seed)
    y = np.linspace(0.0, 1.0, SIDE, dtype=np.float64)[:, None]
    x = np.linspace(0.0, 1.0, SIDE, dtype=np.float64)[None, :]
    channels = np.stack([
        np.broadcast_to(x, (SIDE, SIDE)),
        np.broadcast_to(y, (SIDE, SIDE)),
        1.0 - (x + y) / 2.0,
    ], axis=-1)
    if int(rng.integers(0, 2)):
        channels = channels[:, ::-1]
    if int(rng.integers(0, 2)):
        channels = channels[::-1]
    channels = channels[..., rng.permutation(3)]
    return np.rint(np.clip(channels, 0.0, 1.0) * 255.0).astype(np.uint8)


GENERATORS = {
    'random_rgb': _gen_random_rgb,
    'color_blocks': _gen_color_blocks,
    'checkerboard': _gen_checkerboard,
    'geometry': _gen_geometry,
    'gradient': _gen_gradient,
}


@dataclass(frozen=True)
class ImageSpec:
    name: str
    seed: int
    role: str  # 'calibration' or 'holdout'
    generator: str
    rule: str


IMAGE_SPECS = (
    ImageSpec('random_rgb', 321, 'calibration', 'random_rgb',
              'uniform random RGB uint8 pixels from numpy default_rng(321)'),
    ImageSpec('color_blocks', 322, 'calibration', 'color_blocks',
              '4x4 grid of 56x56 px blocks; the 16 fixed palette colours permuted by default_rng(322)'),
    ImageSpec('checkerboard', 323, 'calibration', 'checkerboard',
              '8x8 checkerboard of 28x28 px cells; two palette colours chosen by default_rng(323)'),
    ImageSpec('geometry', 324, 'holdout', 'geometry',
              'fixed circle/triangle/square/rectangle on a light background; default_rng(324) shifts each shape by a few px'),
    ImageSpec('gradient', 325, 'holdout', 'gradient',
              'diagonal RGB ramp; default_rng(325) flips axes and permutes channels'),
    ImageSpec('random_rgb_b', 326, 'holdout', 'random_rgb',
              'uniform random RGB uint8 pixels from numpy default_rng(326)'),
)
SPEC_BY_NAME = {spec.name: spec for spec in IMAGE_SPECS}
IMAGE_NAMES = tuple(spec.name for spec in IMAGE_SPECS)
IMAGE_GENERATOR_CODE = ('_palette', '_gen_random_rgb', '_gen_color_blocks',
                        '_gen_checkerboard', '_gen_geometry', '_gen_gradient', 'make_image')


def make_image(name):
    """Regenerate one fixed synthetic image from its name/seed."""
    if name not in SPEC_BY_NAME:
        raise ValueError(f'unknown image {name!r}; choose from {IMAGE_NAMES}')
    spec = SPEC_BY_NAME[name]
    rgb = GENERATORS[spec.generator](spec.seed)
    if rgb.shape != (SIDE, SIDE, 3) or rgb.dtype != np.uint8:
        raise RuntimeError(f'generator {spec.generator!r} produced unexpected data')
    return rgb


def build_images(names=None):
    """Build the requested images in canonical order, keyed by name."""
    if names is None:
        names = IMAGE_NAMES
    names = tuple(names)
    if not names:
        raise ValueError('at least one image is required')
    if len(set(names)) != len(names):
        raise ValueError('duplicate image names')
    result = {}
    for name in names:
        result[name] = make_image(name)
    return result


def parse_image_names(text):
    """Parse ``--images``: ``all`` or a comma-separated subset of fixed names."""
    if text is None:
        return IMAGE_NAMES
    text = text.strip()
    if text.lower() in ('all', ''):
        return IMAGE_NAMES
    names = []
    for part in text.split(','):
        part = part.strip()
        if not part:
            continue
        if part not in SPEC_BY_NAME:
            raise ValueError(f'unknown image {part!r}; choose from {IMAGE_NAMES}')
        if part not in names:
            names.append(part)
    if not names:
        raise ValueError('no images selected')
    return tuple(names)


def image_generation_code_sha256():
    """SHA-256 of the image generator source code, frozen in the manifest."""
    pieces = []
    for name in IMAGE_GENERATOR_CODE:
        obj = globals().get(name)
        if obj is None:
            raise RuntimeError(f'missing image generator {name}')
        source = inspect.getsource(obj).replace('\r\n', '\n')
        pieces.append(f'# --- {name} ---\n{source}')
    return hashlib.sha256('\n'.join(pieces).encode('utf-8')).hexdigest()


def image_specs_manifest(images):
    """Public image metadata plus per-image content hashes, in run order."""
    entries = []
    for name, rgb in images.items():
        spec = SPEC_BY_NAME[name]
        entries.append({
            'name': spec.name,
            'seed': spec.seed,
            'role': spec.role,
            'generator': spec.generator,
            'rule': spec.rule,
            'shape': list(rgb.shape),
            'dtype': str(rgb.dtype),
            'sha256': array_sha256(rgb),
        })
    return entries


# ---------------------------------------------------------------------------
# Expected model structure, input checks and the vision layout
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Expected:
    """Exact structure expected from the native reference.  Tests may override."""
    side: int = SIDE
    vision_patches: int = VISION_PATCHES
    vision_tokens: int = VISION_TOKENS
    vision_blocks: int = 32
    vision_heads: int = 16
    vision_hidden: int = 1280
    vision_intermediate: int = 3456
    fullatt_blocks: tuple = FULL_ATTENTION_BLOCKS
    window_size: int = 112
    spatial_merge_size: int = 2
    patch_size: int = 14
    temporal_patch_size: int = 2
    language_layers: int = 64
    language_heads: int = 40
    kv_heads: int = 8
    language_hidden: int = 5120
    language_intermediate: int = 27648
    vocab_size: int = 152064
    image_token_id: int = 151655
    vision_start_token_id: int = 151652
    vision_end_token_id: int = 151653
    mrope_section: tuple = (16, 24, 24)

    @property
    def vision_head_dim(self):
        return self.vision_hidden // self.vision_heads

    @property
    def language_head_dim(self):
        return self.language_hidden // self.language_heads

    @property
    def kv_dim(self):
        return self.kv_heads * self.language_head_dim

    @property
    def stack_side(self):
        return self.side // self.patch_size


LINGSHU = Expected()


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def check_model_config(model, expected):
    """Assert Lingshu-32B dimensions and module wiring on the loaded model."""
    config = model.config
    vision = config.vision_config
    checks = [
        (int(vision.depth), expected.vision_blocks, 'vision depth'),
        (int(vision.hidden_size), expected.vision_hidden, 'vision hidden_size'),
        (int(vision.num_heads), expected.vision_heads, 'vision num_heads'),
        (int(vision.intermediate_size), expected.vision_intermediate, 'vision intermediate_size'),
        (int(vision.out_hidden_size), expected.language_hidden, 'vision out_hidden_size'),
        (list(vision.fullatt_block_indexes), list(expected.fullatt_blocks), 'fullatt_block_indexes'),
        (int(vision.window_size), expected.window_size, 'vision window_size'),
        (int(vision.spatial_merge_size), expected.spatial_merge_size, 'spatial_merge_size'),
        (int(vision.patch_size), expected.patch_size, 'patch_size'),
        (int(vision.temporal_patch_size), expected.temporal_patch_size, 'temporal_patch_size'),
        (int(config.hidden_size), expected.language_hidden, 'language hidden_size'),
        (int(config.num_hidden_layers), expected.language_layers, 'language layers'),
        (int(config.num_attention_heads), expected.language_heads, 'language heads'),
        (int(config.num_key_value_heads), expected.kv_heads, 'language kv heads'),
        (int(config.intermediate_size), expected.language_intermediate, 'language intermediate_size'),
        (int(config.vocab_size), expected.vocab_size, 'vocab_size'),
        (int(config.image_token_id), expected.image_token_id, 'image_token_id'),
        (int(config.vision_start_token_id), expected.vision_start_token_id, 'vision_start_token_id'),
        (int(config.vision_end_token_id), expected.vision_end_token_id, 'vision_end_token_id'),
        (list(config.rope_scaling['mrope_section']), list(expected.mrope_section), 'mrope_section'),
        (int(len(model.visual.blocks)), expected.vision_blocks, 'loaded vision blocks'),
        (int(len(model.model.layers)), expected.language_layers, 'loaded language layers'),
    ]
    for actual, wanted, label in checks:
        if actual != wanted:
            raise ValueError(f'structure mismatch for {label}: {actual!r} != {wanted!r}')
    if getattr(config, '_attn_implementation', None) not in (None, 'sdpa'):
        raise ValueError(f"expected sdpa attention, got {config._attn_implementation!r}")
    head_dim = expected.vision_head_dim
    _require(model.visual.blocks[0].attn.qkv.out_features == 3 * expected.vision_hidden,
             'vision qkv output width mismatch')
    _require(model.visual.blocks[0].attn.qkv.in_features == expected.vision_hidden,
             'vision qkv input width mismatch')
    _require(model.visual.merger.ln_q.weight.shape == (expected.vision_hidden,),
             'merger norm width mismatch')
    _require(model.model.layers[0].self_attn.q_proj.out_features ==
             expected.language_heads * expected.language_head_dim,
             'language q_proj width mismatch')
    _require(model.model.layers[0].self_attn.k_proj.out_features == expected.kv_dim,
             'language k_proj width mismatch')
    _require(model.model.layers[0].mlp.gate_proj.out_features == expected.language_intermediate,
             'language gate_proj width mismatch')
    _require(model.model.layers[0].input_layernorm.weight.shape == (expected.language_hidden,),
             'language input norm width mismatch')
    _require(model.visual.blocks[0].mlp.gate_proj.out_features == expected.vision_intermediate,
             'vision gate_proj width mismatch')
    return {
        'vision_head_dim': expected.vision_head_dim,
        'language_head_dim': expected.language_head_dim,
        'vision_blocks': expected.vision_blocks,
        'language_layers': expected.language_layers,
        'attn_implementation': getattr(config, '_attn_implementation', 'sdpa'),
    }


def validate_pixel_values(pixel_values, rgb, expected):
    """Verify the processor patch order and normalization against projection.patches."""
    import torch
    if hasattr(pixel_values, 'detach'):
        pv = pixel_values.detach().float().cpu().numpy()
    else:
        pv = np.asarray(pixel_values, dtype=np.float32)
    elements = 3 * expected.temporal_patch_size * expected.patch_size * expected.patch_size
    if pv.shape != (expected.vision_patches, elements):
        raise ValueError(f'pixel_values shape {pv.shape} != {(expected.vision_patches, elements)}')
    got = pv.reshape(expected.vision_patches, 3, expected.temporal_patch_size,
                     expected.patch_size, expected.patch_size)
    oracle = patches(rgb, expected.side).reshape(expected.vision_patches, 3,
                                                expected.patch_size, expected.patch_size)
    max_abs = 0.0
    for frame in range(expected.temporal_patch_size):
        max_abs = max(max_abs, float(np.max(np.abs(got[:, :, frame] - oracle))))
    if not math.isfinite(max_abs) or max_abs > 1e-5:
        raise ValueError('processor pixel order/normalization does not match projection.patches: '
                         f'max_abs={max_abs:.3g}')
    return max_abs


def check_inputs(batch_cpu, rgb, expected):
    """Assert the frozen processor output: one image, 64 contiguous image tokens."""
    import torch
    ids = batch_cpu['input_ids'].to(torch.int64)
    mask = batch_cpu['attention_mask']
    grid = batch_cpu['image_grid_thw']
    if ids.ndim != 2 or ids.shape[0] != 1:
        raise ValueError('expected exactly one unpadded prompt')
    length = int(ids.shape[1])
    if mask.shape != ids.shape or not bool((mask == 1).all()):
        raise ValueError('expected a single unpadded attention mask')
    grid_list = [[int(value) for value in row] for row in grid.tolist()]
    if grid_list != IMAGE_GRID:
        raise ValueError(f'unexpected image grid {grid_list}')
    positions = np.flatnonzero(ids[0].numpy() == expected.image_token_id)
    if len(positions) != expected.vision_tokens:
        raise ValueError(f'expected {expected.vision_tokens} image tokens, found {len(positions)}')
    if positions.tolist() != list(range(int(positions[0]), int(positions[0]) + expected.vision_tokens)):
        raise ValueError('image tokens are not one contiguous span')
    first, last = int(positions[0]), int(positions[-1])
    if first < 1 or last + 1 >= length:
        raise ValueError('image span is missing the vision start/end tokens')
    if int(ids[0, first - 1]) != expected.vision_start_token_id:
        raise ValueError('token before the image span is not vision_start')
    if int(ids[0, last + 1]) != expected.vision_end_token_id:
        raise ValueError('token after the image span is not vision_end')
    pixel_diff = validate_pixel_values(batch_cpu['pixel_values'], rgb, expected)
    return {
        'input_length': length,
        'image_positions': positions.tolist(),
        'first_image_position': first,
        'last_image_position': last,
        'pixel_max_abs_diff': pixel_diff,
        'input_ids': ids[0].numpy().astype(np.int64),
    }


def _unique_consecutive(values):
    result = []
    for value in values:
        if not result or result[-1] != value:
            result.append(int(value))
    return result


def vision_layout(expected):
    """Reproduce the 4.51.3 vision merger-window permutation and 2-D RoPE layout.

    Returns ``window_index`` over the 64 merged groups, the patch-unit window
    boundaries, the reordered 2-D positions/cos/sin entering the vision blocks,
    and the original patch index for every reordered token.  The runner
    cross-checks this against the loaded model's own methods when available.
    """
    patch = expected.patch_size
    merge = expected.spatial_merge_size
    grid_h = grid_w = expected.side // patch
    if grid_h * grid_w != expected.vision_patches:
        raise ValueError('side/patch_size do not match vision_patches')
    seq = grid_h * grid_w
    group = merge * merge
    groups = seq // group
    hpos = np.arange(grid_h)[:, None].repeat(grid_w, axis=1)
    hpos = hpos.reshape(grid_h // merge, merge, grid_w // merge, merge).transpose(0, 2, 1, 3).reshape(-1)
    wpos = np.arange(grid_w)[None, :].repeat(grid_h, axis=0)
    wpos = wpos.reshape(grid_h // merge, merge, grid_w // merge, merge).transpose(0, 2, 1, 3).reshape(-1)
    pos_ids = np.stack([hpos, wpos], axis=-1).astype(np.int32)

    # get_window_index from transformers 4.51.3 (one still image).
    window = expected.window_size // merge // patch
    llm_h, llm_w = grid_h // merge, grid_w // merge
    index = np.arange(llm_h * llm_w).reshape(1, llm_h, llm_w)
    pad_h = window - llm_h % window
    pad_w = window - llm_w % window
    num_wh = (llm_h + pad_h) // window
    num_ww = (llm_w + pad_w) // window
    padded = np.pad(index, ((0, 0), (0, pad_h), (0, pad_w)), mode='constant',
                    constant_values=-100)
    padded = padded.reshape(1, num_wh, window, num_ww, window).transpose(
        0, 1, 3, 2, 4).reshape(1, num_wh * num_ww, window, window)
    seqlens = (padded != -100).sum(axis=(2, 3)).reshape(-1)
    flat = padded.reshape(-1)
    window_index = flat[flat != -100].astype(np.int32)
    cu_window = [0]
    for count in seqlens:
        cu_window.append(cu_window[-1] + int(count) * group)
    cu_window = np.asarray(_unique_consecutive(cu_window), dtype=np.int32)
    cu_full = np.asarray([0, seq], dtype=np.int32)
    if window_index.shape != (groups,) or sorted(window_index.tolist()) != list(range(groups)):
        raise RuntimeError('internal vision window_index construction failed')

    # 2-D vision RoPE, theta=10000, then the same group reordering as the model.
    head_dim = expected.vision_head_dim
    rot_dim = head_dim // 2
    inv_freq = 1.0 / (10000.0 ** (np.arange(0, rot_dim, 2, dtype=np.float64) / rot_dim))
    max_grid = max(grid_h, grid_w)
    freqs = np.outer(np.arange(max_grid, dtype=np.float64), inv_freq)
    rotary_merge = freqs[pos_ids].reshape(seq, -1)
    if rotary_merge.shape != (seq, rot_dim):
        raise RuntimeError('internal vision rotary construction failed')
    pos_groups = pos_ids.reshape(groups, group, 2)[window_index].reshape(seq, 2)
    rotary = rotary_merge.reshape(groups, group, rot_dim)[window_index].reshape(seq, rot_dim)
    patch_order = np.arange(seq, dtype=np.int32).reshape(groups, group)[window_index].reshape(seq)
    emb = np.concatenate([rotary, rotary], axis=-1)
    block_kinds = ['full' if index in expected.fullatt_blocks else 'window'
                   for index in range(expected.vision_blocks)]
    return {
        'window_index': window_index,
        'cu_window_seqlens': cu_window,
        'cu_seqlens': cu_full,
        'vision_pos_ids': pos_groups.astype(np.int32),
        'vision_patch_order': patch_order,
        'vision_rotary': rotary.astype(np.float32),
        'vision_cos': np.cos(emb).astype(np.float32),
        'vision_sin': np.sin(emb).astype(np.float32),
        'rotary_merge': rotary_merge,
        'block_kinds': block_kinds,
        'full_attention_blocks': list(expected.fullatt_blocks),
    }


def crosscheck_vision_layout(model, layout, expected, grid_cpu):
    """Compare the local layout with the model's own methods when present."""
    import torch
    checks = {'window_index_matches_model': None, 'rotary_max_abs_diff': None}
    visual = model.visual
    device = next(model.parameters()).device
    grid = grid_cpu.to(device)
    if hasattr(visual, 'get_window_index'):
        window_index, cu_raw = visual.get_window_index(grid)
        window_index = window_index.detach().cpu().numpy().astype(np.int64)
        cu = _unique_consecutive([int(value) for value in cu_raw])
        if window_index.tolist() != layout['window_index'].tolist():
            raise RuntimeError('vision window_index disagrees with model.get_window_index')
        if cu != layout['cu_window_seqlens'].tolist():
            raise RuntimeError('vision cu_window_seqlens disagrees with model.get_window_index')
        checks['window_index_matches_model'] = True
    if hasattr(visual, 'rot_pos_emb'):
        rotary = visual.rot_pos_emb(grid).detach().cpu().numpy().astype(np.float64)
        if rotary.shape != layout['rotary_merge'].shape:
            raise RuntimeError('vision rot_pos_emb shape mismatch')
        diff = float(np.max(np.abs(rotary - layout['rotary_merge'])))
        checks['rotary_max_abs_diff'] = diff
        if diff > 1e-4:
            raise RuntimeError(f'vision rot_pos_emb disagrees with local layout: max_abs={diff:.3g}')
    return checks


def resolve_replay_points(layers_text, positions_text, input_ids, language_layers,
                          image_token_id):
    """Resolve ``--replay-layers``/``--replay-positions`` into concrete points.

    Point 0 is always layer 0 at the first image position, matching the
    ``k0.npz`` consumed by the existing encrypted K demo.
    """
    ids = np.asarray(input_ids, dtype=np.int64)
    if ids.ndim != 1:
        raise ValueError('input_ids must be one-dimensional')
    length = int(ids.shape[0])
    image_positions = np.flatnonzero(ids == image_token_id)
    if image_positions.size == 0:
        raise ValueError('no image tokens in input_ids')
    first_image, last_image = int(image_positions[0]), int(image_positions[-1])
    if last_image + 1 >= length:
        raise ValueError('vision_end position is outside the prompt')

    def parse_layers(text):
        text = '' if text is None else text.strip()
        if text.lower() in ('', 'none'):
            return []
        layers = []
        for part in text.split(','):
            part = part.strip()
            if not part:
                continue
            try:
                layer = int(part)
            except ValueError:
                raise ValueError(f'invalid replay layer {part!r}') from None
            if not 0 <= layer < language_layers:
                raise ValueError(f'replay layer {layer} outside [0, {language_layers})')
            if layer not in layers:
                layers.append(layer)
        return layers

    def parse_positions(text):
        text = '' if text is None else text.strip()
        if text.lower() in ('', 'none'):
            return []
        resolved = []
        for part in text.split(','):
            part = part.strip()
            if not part:
                continue
            if part in POSITION_SELECTORS:
                if part == 'first_image':
                    position = first_image
                elif part == 'last_image':
                    position = last_image
                elif part == 'first_text':
                    position = last_image + 1
                else:  # last_prompt
                    position = length - 1
            else:
                try:
                    position = int(part)
                except ValueError:
                    raise ValueError(f'invalid replay position {part!r}') from None
                if not 0 <= position < length:
                    raise ValueError(f'replay position {position} outside [0, {length})')
            if all(position != existing for existing, _ in resolved):
                resolved.append((position, part))
        return resolved

    layers = parse_layers(layers_text)
    selectors = parse_positions(positions_text)
    if not layers:
        layers = [0]
    if not selectors:
        selectors = [(first_image, 'first_image')]
    points = []
    seen = set()
    for layer in layers:
        for position, selector in selectors:
            key = (layer, position)
            if key in seen:
                continue
            seen.add(key)
            points.append({
                'name': f'L{layer}@{selector}',
                'layer': int(layer),
                'position': int(position),
                'position_selector': selector,
                'token_id': int(ids[position]),
            })
    default = (0, first_image)
    if default not in seen:
        points.insert(0, {
            'name': 'L0@first_image',
            'layer': 0,
            'position': first_image,
            'position_selector': 'first_image',
            'token_id': int(ids[first_image]),
        })
        seen.add(default)
    if (points[0]['layer'], points[0]['position']) != default:
        raise RuntimeError('internal error: default K0 replay point is not first')
    return points


# ---------------------------------------------------------------------------
# Small helpers: hashing, JSON, checkpoint metadata, eos, environment
# ---------------------------------------------------------------------------

def array_sha256(array):
    array = np.ascontiguousarray(array)
    return hashlib.sha256(array.tobytes()).hexdigest()


def hash_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def hash_metadata_files(checkpoint):
    """SHA-256 of the checkpoint metadata files that are present."""
    result = {}
    root = Path(checkpoint)
    for name in METADATA_FILES:
        path = root / name
        if path.is_file():
            result[name] = {'sha256': hash_file(path), 'bytes': path.stat().st_size}
    return result


def pinned_metadata_status(metadata, revision):
    """Compare observed metadata with the pinned revision when it is claimed."""
    if revision != PINNED_REVISION:
        return None
    if not all(name in metadata for name in METADATA_FILES):
        return False
    return all(metadata[name]['sha256'] == PINNED_METADATA[name] for name in METADATA_FILES)


def verify_pinned_tensors(checkpoint):
    """Verify the two pinned BF16 tensors used by the existing encrypted demos."""
    verified = {}
    for stage, spec in SPECS.items():
        data = read_weights(str(checkpoint), spec)
        verified[stage] = {
            'tensor': spec.name,
            'sha256': hashlib.sha256(data).hexdigest(),
            'bytes': len(data),
            'shape': list(spec.shape),
        }
    return verified


def _json_default(value):
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return value.name
    raise TypeError(f'cannot serialize {type(value)!r}')


def _write_json(payload, path):
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=_json_default) + '\n',
                    encoding='utf-8')


def _eos_token_ids(model):
    generation = getattr(model, 'generation_config', None)
    value = getattr(generation, 'eos_token_id', None) if generation is not None else None
    if value is None:
        value = getattr(model.config, 'eos_token_id', None)
    if value is None:
        return []
    if isinstance(value, (int, np.integer)):
        return [int(value)]
    return [int(item) for item in value]


def _tokenizer_decode(processor, ids, skip_special_tokens=False):
    tokenizer = getattr(processor, 'tokenizer', None)
    if tokenizer is None or not hasattr(tokenizer, 'decode'):
        return None
    try:
        return tokenizer.decode([int(item) for item in ids],
                                skip_special_tokens=skip_special_tokens,
                                clean_up_tokenization_spaces=False)
    except TypeError:
        return tokenizer.decode([int(item) for item in ids])


def environment_info(offline):
    """Record torch/transformers/CUDA/GPU facts without requiring a GPU offline."""
    info = {
        'offline_mock_loader': bool(offline),
        'device': 'cpu' if offline else 'cuda:0',
        'python': sys.version.split()[0],
        'platform': sys.platform,
        'torch': None,
        'torch_cuda': None,
        'transformers': None,
        'gpu': None,
    }
    try:
        import torch
        info['torch'] = torch.__version__
        info['torch_cuda'] = torch.version.cuda
        if not offline and torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            info['gpu'] = {
                'name': props.name,
                'total_memory_bytes': int(props.total_memory),
                'major': int(props.major),
                'minor': int(props.minor),
                'multi_processor_count': int(props.multi_processor_count),
            }
    except Exception as error:  # pragma: no cover - environment dependent
        info['torch_error'] = str(error)
    try:
        import transformers
        info['transformers'] = transformers.__version__
    except Exception as error:  # pragma: no cover - environment dependent
        info['transformers_error'] = str(error)
    return info


def host_rss_peak_bytes():
    """Linux peak RSS if available; None elsewhere."""
    if not sys.platform.startswith('linux'):
        return None
    try:
        import resource
        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
    except Exception:  # pragma: no cover - platform dependent
        return None


# ---------------------------------------------------------------------------
# Tensor statistics helpers (torch imported lazily so the module imports offline)
# ---------------------------------------------------------------------------

def _quantile_tensor(values):
    import torch
    values = values.detach().reshape(-1).float()
    if values.numel() == 0:
        raise ValueError('empty statistic')
    if not bool(torch.isfinite(values).all()):
        raise FloatingPointError('non-finite calibration statistic')
    grid = torch.as_tensor(calibrate.QUANTILES, dtype=torch.float32, device=values.device)
    return torch.quantile(values, grid).detach().cpu().numpy().astype(np.float32)


def _norm_pair(hidden):
    """Per-token variance and mean of an RMSNorm input (all tokens)."""
    x = hidden.detach().float()
    if x.ndim == 3:
        if x.shape[0] != 1:
            raise ValueError('expected batch size 1')
        x = x[0]
    if x.ndim != 2:
        raise ValueError(f'unexpected RMSNorm input shape {tuple(hidden.shape)}')
    variance = x.pow(2).mean(dim=-1)
    mean = x.mean(dim=-1)
    return _quantile_tensor(variance), _quantile_tensor(mean)


def _sample_rows_tensor(x, rows):
    """Long index tensor for deterministic row sampling."""
    import torch
    return torch.as_tensor(rows, dtype=torch.long, device=x.device)


def _mlp_quantiles(output, rows):
    """Quantiles over sampled rows and absmax over the full projection output."""
    x = output.detach().float()
    if x.ndim == 3:
        if x.shape[0] != 1:
            raise ValueError('expected batch size 1')
        index = _sample_rows_tensor(x[0], rows)
        sample = x[0][index]
    elif x.ndim == 2:
        index = _sample_rows_tensor(x, rows)
        sample = x[index]
    else:
        raise ValueError(f'unexpected MLP output shape {tuple(output.shape)}')
    sample = sample.reshape(-1)
    absmax = float(x.abs().max().item())
    return _quantile_tensor(sample), absmax, sample


def _rotate_half(x):
    import torch
    first = x[..., : x.shape[-1] // 2]
    second = x[..., x.shape[-1] // 2:]
    return torch.cat((-second, first), dim=-1)


def _apply_rotary_pos_emb_vision(q, k, cos, sin):
    """Exact copy of transformers 4.51.3 apply_rotary_pos_emb_vision."""
    import torch
    original_q, original_k = q.dtype, k.dtype
    q, k = q.float(), k.float()
    cos, sin = cos.unsqueeze(-2).float(), sin.unsqueeze(-2).float()
    q_embed = (q * cos) + (_rotate_half(q) * sin)
    k_embed = (k * cos) + (_rotate_half(k) * sin)
    return q_embed.to(original_q), k_embed.to(original_k)


def _apply_multimodal_rotary_pos_emb(q, k, cos, sin, mrope_section, unsqueeze_dim=1):
    """Exact copy of transformers 4.51.3 apply_multimodal_rotary_pos_emb."""
    import torch
    sections = list(mrope_section) * 2
    cos = torch.cat([m[i % 3] for i, m in enumerate(cos.split(sections, dim=-1))],
                    dim=-1).unsqueeze(unsqueeze_dim)
    sin = torch.cat([m[i % 3] for i, m in enumerate(sin.split(sections, dim=-1))],
                    dim=-1).unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (_rotate_half(q) * sin)
    k_embed = (k * cos) + (_rotate_half(k) * sin)
    return q_embed, k_embed


def _block_mask(seq_length, cu_seqlens):
    """Boolean (seq, seq) block-diagonal attention mask from cu_seqlens."""
    import torch
    bounds = [int(value) for value in cu_seqlens]
    if len(bounds) < 2 or bounds[0] != 0 or bounds[-1] != seq_length:
        raise ValueError(f'invalid cu_seqlens {bounds} for length {seq_length}')
    mask = torch.zeros((seq_length, seq_length), dtype=torch.bool)
    for start, end in zip(bounds, bounds[1:]):
        if end <= start:
            raise ValueError('empty attention window')
        mask[start:end, start:end] = True
    return mask


def _attention_summary(scores, mask):
    """Compact per-head summary of pre-softmax scores and softmax denominators.

    ``scores`` is float32 ``(heads, rows, keys)``; ``mask`` is bool
    ``(rows, keys)``.  All valid pairs and all rows are used (no sampling).
    """
    import torch
    if scores.ndim != 3 or mask.shape != scores.shape[1:]:
        raise ValueError('score/mask shape mismatch')
    if not bool(mask.any(dim=-1).all()):
        raise ValueError('every query row needs at least one valid key')
    device = scores.device
    grid = torch.as_tensor(calibrate.QUANTILES, dtype=torch.float32, device=device)

    def row_quantiles(values):
        # torch.quantile puts the q axis first; return (heads, quantiles).
        return torch.quantile(values, grid, dim=1).transpose(0, 1)

    valid = scores[:, mask]  # (heads, n_valid)
    if valid.numel() == 0:
        raise ValueError('no valid attention pairs')
    score_q = row_quantiles(valid)
    masked_full = mask.unsqueeze(0)
    row_max = scores.masked_fill(~masked_full, torch.finfo(torch.float32).min).amax(dim=-1)
    row_min = scores.masked_fill(~masked_full, torch.finfo(torch.float32).max).amin(dim=-1)
    row_range = row_max - row_min
    row_sum = scores.masked_fill(~masked_full, 0.0).sum(dim=-1)
    shifted = (scores - row_max.unsqueeze(-1)).masked_fill(~masked_full, 0.0)
    denom = torch.exp(shifted).masked_fill(~masked_full, 0.0).sum(dim=-1)
    return {
        'score_q': score_q.detach().cpu().numpy().astype(np.float32),
        'row_sum_q': row_quantiles(row_sum).detach().cpu().numpy().astype(np.float32),
        'row_max_q': row_quantiles(row_max).detach().cpu().numpy().astype(np.float32),
        'row_min_q': row_quantiles(row_min).detach().cpu().numpy().astype(np.float32),
        'row_range_q': row_quantiles(row_range).detach().cpu().numpy().astype(np.float32),
        'denom_q': row_quantiles(denom).detach().cpu().numpy().astype(np.float32),
        'absmax': valid.abs().amax(dim=1).detach().cpu().numpy().astype(np.float32),
        'rows': int(scores.shape[1]),
        'valid_pairs': int(valid.shape[1]),
    }


def _language_attention_summary(q_pre, k_pre, position_embeddings, expected):
    """Recompute causal pre-softmax scores from the captured bf16 q/k projections."""
    import torch
    if q_pre.ndim != 3 or k_pre.ndim != 3:
        raise ValueError('expected (1, seq, width) q/k projections')
    batch, length, _ = q_pre.shape
    if batch != 1:
        raise ValueError('expected batch size 1')
    heads, kv_heads, head_dim = expected.language_heads, expected.kv_heads, expected.language_head_dim
    q = q_pre.reshape(batch, length, heads, head_dim).transpose(1, 2)
    k = k_pre.reshape(batch, length, kv_heads, head_dim).transpose(1, 2)
    cos, sin = position_embeddings
    q, k = _apply_multimodal_rotary_pos_emb(q, k, cos, sin, expected.mrope_section)
    k = k.repeat_interleave(heads // kv_heads, dim=1)
    scores = (q[0].float() @ k[0].float().transpose(-1, -2)) / math.sqrt(head_dim)
    mask = torch.tril(torch.ones((length, length), dtype=torch.bool, device=scores.device))
    return _attention_summary(scores, mask)


def _vision_attention_summary(qkv, cos, sin, cu_seqlens, expected):
    """Recompute window/full pre-softmax scores from the captured vision qkv output."""
    import torch
    seq = int(qkv.shape[0])
    heads, head_dim = expected.vision_heads, expected.vision_head_dim
    if qkv.shape != (seq, 3 * expected.vision_hidden):
        raise ValueError(f'unexpected vision qkv shape {tuple(qkv.shape)}')
    blocks = qkv.reshape(seq, 3, heads, head_dim)
    q, k = blocks[:, 0], blocks[:, 1]
    if cos.shape != (seq, head_dim) or sin.shape != (seq, head_dim):
        raise ValueError('vision position embedding shape mismatch')
    q, k = _apply_rotary_pos_emb_vision(q, k, cos, sin)
    qf = q.transpose(0, 1).float()
    kf = k.transpose(0, 1).float()
    scores = (qf @ kf.transpose(-1, -2)) / math.sqrt(head_dim)
    mask = _block_mask(seq, cu_seqlens).to(scores.device)
    return _attention_summary(scores, mask)


# ---------------------------------------------------------------------------
# Hook recorder
# ---------------------------------------------------------------------------

class Recorder:
    """Per-image capture state filled by hooks registered once on the model."""

    def __init__(self, expected, replay_points, calibration):
        self.expected = expected
        self.replay_points = list(replay_points)
        self.calibration = bool(calibration)
        self.replay_positions_by_layer = {}
        for point in self.replay_points:
            bucket = self.replay_positions_by_layer.setdefault(point['layer'], [])
            if point['position'] not in bucket:
                bucket.append(point['position'])
        self.reset('')

    def reset(self, image_name):
        self.image = image_name
        self.prefill_layers = set()
        self.replay = {}
        self.vision_blocks = {}
        self.vision_norm = {}
        self.vision_mlp = {}
        self.vision_attn = {}
        self.vision_merger_norm = None
        self.vision_gelu = None
        self.lang_norm = {}
        self.lang_final_norm = None
        self.lang_mlp = {}
        self.lang_attn = {}
        self.lang_pe = {}
        self.lang_q = {}
        self.lang_positions = None
        self.lang_cos = None
        self.lang_sin = None


def attach_hooks(model, recorder):
    """Register vision/decoder hooks.  Returns handles for deterministic cleanup."""
    import torch
    import torch.nn.functional as F

    expected = recorder.expected
    calibrate_on = recorder.calibration
    handles = []

    # --- Vision tower -------------------------------------------------------
    for block_index, block in enumerate(model.visual.blocks):
        def vision_block_pre(module, args, kwargs, block_index=block_index):
            cu = kwargs.get('cu_seqlens')
            if cu is None and len(args) > 1:
                cu = args[1]
            pe = kwargs.get('position_embeddings')
            if pe is None and len(args) > 3:
                pe = args[3]
            recorder.vision_blocks[block_index] = {
                'cu_seqlens': cu.detach().cpu() if hasattr(cu, 'detach') else cu,
                'cos': pe[0].detach() if pe is not None else None,
                'sin': pe[1].detach() if pe is not None else None,
            }
        handles.append(block.register_forward_pre_hook(vision_block_pre, with_kwargs=True))

        if calibrate_on:
            for norm_index, norm_name in enumerate(('norm1', 'norm2')):
                def vision_norm_hook(module, inputs, output, block_index=block_index,
                                     norm_index=norm_index):
                    recorder.vision_norm[(block_index, norm_index)] = _norm_pair(inputs[0])
                handles.append(getattr(block, norm_name).register_forward_hook(vision_norm_hook))

            def vision_qkv_hook(module, inputs, output, block_index=block_index):
                meta = recorder.vision_blocks.get(block_index)
                if meta is None or meta.get('cos') is None or meta.get('cu_seqlens') is None:
                    raise RuntimeError('vision block pre-hook did not capture position/mask data')
                recorder.vision_attn[block_index] = _vision_attention_summary(
                    output.detach(), meta['cos'], meta['sin'], meta['cu_seqlens'], expected)
            handles.append(block.attn.qkv.register_forward_hook(vision_qkv_hook))

            for part, projection in (('gate', block.mlp.gate_proj), ('up', block.mlp.up_proj)):
                def vision_mlp_hook(module, inputs, output, block_index=block_index, part=part):
                    state = recorder.vision_mlp.setdefault(block_index, {})
                    rows = list(range(expected.vision_patches))
                    quantiles, absmax, sample = _mlp_quantiles(output, rows)
                    if part == 'gate':
                        state['gate_q'] = quantiles
                        state['gate_absmax'] = absmax
                        state['gate_sample'] = sample
                    else:
                        state['up_q'] = quantiles
                        state['up_absmax'] = absmax
                        gate_sample = state.pop('gate_sample')
                        product = F.silu(gate_sample) * sample
                        state['silu_mul_q'] = _quantile_tensor(product)
                        state['sample_rows'] = rows
                handles.append(projection.register_forward_hook(vision_mlp_hook))

    if calibrate_on:
        def merger_norm_hook(module, inputs, output):
            recorder.vision_merger_norm = _norm_pair(inputs[0])
        handles.append(model.visual.merger.ln_q.register_forward_hook(merger_norm_hook))

        def merger_gelu_hook(module, inputs, output):
            recorder.vision_gelu = _quantile_tensor(output.detach())
        handles.append(model.visual.merger.mlp[0].register_forward_hook(merger_gelu_hook))

    # --- Decoder mRoPE positions (always; cheap and needed for structure) ----
    def rotary_hook(module, args, kwargs):
        hidden = args[0] if args else kwargs.get('x')
        positions = args[1] if len(args) > 1 else kwargs.get('position_ids')
        if positions is not None and positions.ndim >= 2 and int(positions.shape[-1]) > 1:
            positions_np = positions.detach().to('cpu').numpy().astype(np.int64)
            if positions_np.ndim == 3 and positions_np.shape[1] == 1:
                positions_np = positions_np[:, 0, :]
            if recorder.lang_positions is None:
                recorder.lang_positions = positions_np
    handles.append(model.model.rotary_emb.register_forward_pre_hook(rotary_hook, with_kwargs=True))

    def rotary_out_hook(module, inputs, output):
        if not isinstance(output, (tuple, list)) or len(output) != 2:
            return
        cos, sin = output
        positions = inputs[1] if len(inputs) > 1 else None
        if positions is None or int(positions.shape[-1]) <= 1 or recorder.lang_cos is not None:
            return
        cos_np = cos.detach().to('cpu').float().numpy()
        sin_np = sin.detach().to('cpu').float().numpy()
        if cos_np.ndim == 4 and cos_np.shape[1] == 1:
            cos_np = cos_np[:, 0]
            sin_np = sin_np[:, 0]
        recorder.lang_cos = cos_np.astype(np.float32)
        recorder.lang_sin = sin_np.astype(np.float32)
    handles.append(model.model.rotary_emb.register_forward_hook(rotary_out_hook))

    # --- Decoder calibration hooks -----------------------------------------
    if calibrate_on:
        for layer_index, layer in enumerate(model.model.layers):
            def lang_attn_pre(module, args, kwargs, layer_index=layer_index):
                hidden = kwargs.get('hidden_states', args[0] if args else None)
                if hidden is not None and hidden.ndim == 3 and int(hidden.shape[1]) > 1:
                    pe = kwargs.get('position_embeddings')
                    if pe is None:
                        raise RuntimeError('self_attn did not receive position_embeddings')
                    recorder.lang_pe[layer_index] = pe
            handles.append(layer.self_attn.register_forward_pre_hook(lang_attn_pre, with_kwargs=True))

            def lang_q_hook(module, inputs, output, layer_index=layer_index):
                if output.ndim == 3 and int(output.shape[1]) > 1:
                    recorder.lang_q[layer_index] = output.detach()
            handles.append(layer.self_attn.q_proj.register_forward_hook(lang_q_hook))

            for norm_index, norm_name in enumerate(('input_layernorm', 'post_attention_layernorm')):
                def lang_norm_hook(module, inputs, output, layer_index=layer_index,
                                   norm_index=norm_index):
                    hidden = inputs[0]
                    if hidden.ndim == 3 and int(hidden.shape[1]) <= 1:
                        return
                    recorder.lang_norm[(layer_index, norm_index)] = _norm_pair(hidden)
                handles.append(getattr(layer, norm_name).register_forward_hook(lang_norm_hook))

            for part, projection in (('gate', layer.mlp.gate_proj), ('up', layer.mlp.up_proj)):
                def lang_mlp_hook(module, inputs, output, layer_index=layer_index, part=part):
                    if output.ndim != 3 or int(output.shape[1]) <= 1:
                        return
                    state = recorder.lang_mlp.setdefault(layer_index, {})
                    rows = calibrate.even_rows(int(output.shape[1]),
                                               calibrate.LANG_MLP_SAMPLE_ROWS)
                    quantiles, absmax, sample = _mlp_quantiles(output, rows)
                    if part == 'gate':
                        state['gate_q'] = quantiles
                        state['gate_absmax'] = absmax
                        state['gate_sample'] = sample
                    else:
                        state['up_q'] = quantiles
                        state['up_absmax'] = absmax
                        gate_sample = state.pop('gate_sample')
                        product = F.silu(gate_sample) * sample
                        state['silu_mul_q'] = _quantile_tensor(product)
                        state['sample_rows'] = rows
                handles.append(projection.register_forward_hook(lang_mlp_hook))

        def final_norm_hook(module, inputs, output):
            hidden = inputs[0]
            if hidden.ndim == 3 and int(hidden.shape[1]) <= 1:
                return
            recorder.lang_final_norm = _norm_pair(hidden)
        handles.append(model.model.norm.register_forward_hook(final_norm_hook))

    # --- Decoder k_proj: replay capture for the requested layers, plus
    #     attention calibration for every layer when enabled.  Decode steps
    #     (sequence length 1) are always skipped. ----------------------------
    replay_layers = set(recorder.replay_positions_by_layer)
    k_layers = set(range(expected.language_layers)) if calibrate_on else replay_layers
    for layer_index in sorted(k_layers):
        def lang_k_hook(module, inputs, output, layer_index=layer_index):
            hidden = inputs[0]
            if hidden.ndim != 3 or int(hidden.shape[1]) <= 1:
                return
            if layer_index not in recorder.prefill_layers:
                recorder.prefill_layers.add(layer_index)
                if layer_index in replay_layers:
                    for position in recorder.replay_positions_by_layer[layer_index]:
                        recorder.replay[(layer_index, position)] = (
                            hidden[0, position].detach().float().cpu().numpy().astype(np.float32),
                            output[0, position].detach().float().cpu().numpy().astype(np.float32),
                        )
            if calibrate_on:
                q = recorder.lang_q.pop(layer_index, None)
                pe = recorder.lang_pe.pop(layer_index, None)
                if q is None or pe is None:
                    raise RuntimeError(f'attention inputs for layer {layer_index} were not captured')
                recorder.lang_attn[layer_index] = _language_attention_summary(q, output, pe, expected)
        handles.append(model.model.layers[layer_index].self_attn.k_proj.register_forward_hook(lang_k_hook))

    return handles


# ---------------------------------------------------------------------------
# Per-image finalisation: replay, calibration summaries, mRoPE, vision checks
# ---------------------------------------------------------------------------

def _mrope_check(model, recorder, batch_cpu, expected):
    """Validate the captured mRoPE positions against the model and rope deltas."""
    ids = batch_cpu['input_ids']
    grid = batch_cpu['image_grid_thw']
    mask = batch_cpu['attention_mask']
    length = int(ids.shape[1])
    captured = recorder.lang_positions
    check = 'captured only'
    if hasattr(model, 'get_rope_index'):
        positions, deltas = model.get_rope_index(ids, grid, None, None, mask)
        positions = positions.detach().cpu().numpy().astype(np.int64)
        if positions.ndim == 3 and positions.shape[1] == 1:
            positions = positions[:, 0, :]
        if captured is not None and not np.array_equal(positions, captured):
            raise RuntimeError('captured mRoPE position_ids disagree with model.get_rope_index')
        if captured is None:
            captured = positions
            check = 'from get_rope_index'
        else:
            check = 'captured equals get_rope_index'
        deltas_np = deltas.detach().cpu().numpy().reshape(-1)
        expected_delta = int(captured.max()) + 1 - length
        if deltas_np.size != 1 or int(deltas_np[0]) != expected_delta:
            raise RuntimeError(f'mRoPE rope_delta mismatch: {deltas_np.tolist()} != {expected_delta}')
    if captured is None:
        raise RuntimeError('mRoPE position_ids were not captured')
    if captured.shape != (3, length):
        raise RuntimeError(f'mRoPE position_ids shape {captured.shape} != {(3, length)}')
    rope_delta = int(captured.max()) + 1 - length
    cos, sin = recorder.lang_cos, recorder.lang_sin
    if cos is None or sin is None:
        raise RuntimeError('mRoPE cos/sin were not captured')
    wanted = (3, length, expected.language_head_dim)
    if cos.shape != wanted or sin.shape != wanted:
        raise RuntimeError(f'mRoPE cos/sin shape {cos.shape}/{sin.shape} != {wanted}')
    if not (np.isfinite(cos).all() and np.isfinite(sin).all()):
        raise FloatingPointError('non-finite mRoPE cos/sin')
    return {
        'positions': captured,
        'cos': cos,
        'sin': sin,
        'rope_delta': rope_delta,
        'check': check,
    }


def _vision_block_check(recorder, layout, expected):
    """Check each vision block's mask and 2-D RoPE inputs against the layout."""
    checked = 0
    cos_diff = 0.0
    sin_diff = 0.0
    for block_index in range(expected.vision_blocks):
        meta = recorder.vision_blocks.get(block_index)
        if meta is None or meta.get('cu_seqlens') is None:
            raise RuntimeError(f'vision block {block_index} did not expose cu_seqlens')
        observed = [int(value) for value in meta['cu_seqlens'].tolist()]
        wanted = (layout['cu_seqlens'] if layout['block_kinds'][block_index] == 'full'
                  else layout['cu_window_seqlens']).tolist()
        if observed != [int(value) for value in wanted]:
            raise RuntimeError(f'vision block {block_index} cu_seqlens {observed} != {wanted}')
        if meta.get('cos') is not None:
            cos = meta['cos'].detach().float().cpu().numpy()
            sin = meta['sin'].detach().float().cpu().numpy()
            cos_diff = max(cos_diff, float(np.max(np.abs(cos - layout['vision_cos']))))
            sin_diff = max(sin_diff, float(np.max(np.abs(sin - layout['vision_sin']))))
        checked += 1
    if cos_diff > 1e-3 or sin_diff > 1e-3:
        raise RuntimeError(f'vision RoPE cos/sin disagree with the local layout: '
                           f'cos={cos_diff:.3g}, sin={sin_diff:.3g}')
    return {'blocks_checked': checked, 'cos_max_abs_diff': cos_diff,
            'sin_max_abs_diff': sin_diff}


def _replay_arrays(recorder, expected):
    points = recorder.replay_points
    x = np.empty((len(points), expected.language_hidden), dtype=np.float32)
    y = np.empty((len(points), expected.kv_dim), dtype=np.float32)
    token_ids = np.empty(len(points), dtype=np.int64)
    for index, point in enumerate(points):
        key = (point['layer'], point['position'])
        if key not in recorder.replay:
            raise RuntimeError(f'replay point {point["name"]} was not captured during prefill')
        x[index], y[index] = recorder.replay[key]
        token_ids[index] = point['token_id']
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise FloatingPointError('non-finite replay vector')
    if x.shape[1] != expected.language_hidden or y.shape[1] != expected.kv_dim:
        raise RuntimeError('replay vector dimensions do not match the model structure')
    return x, y, token_ids


def _stack_attention(items, layers, heads):
    if set(items) != set(range(layers)):
        missing = sorted(set(range(layers)) - set(items))
        raise RuntimeError(f'attention calibration missing for layers {missing}')
    keys = ('score_q', 'row_sum_q', 'row_max_q', 'row_min_q', 'row_range_q', 'denom_q')
    out = {}
    for key in keys:
        out[key] = np.stack([
            np.stack([np.asarray(items[layer][key][head], dtype=np.float32)
                      for head in range(heads)])
            for layer in range(layers)
        ])
    out['absmax'] = np.stack([
        np.asarray(items[layer]['absmax'], dtype=np.float32) for layer in range(layers)
    ])
    out['rows'] = np.asarray([items[layer]['rows'] for layer in range(layers)], dtype=np.int32)
    out['valid_pairs'] = np.asarray([items[layer]['valid_pairs'] for layer in range(layers)],
                                    dtype=np.int64)
    return out


def collect_calibration(recorder, expected, lang_sample_rows):
    """Turn per-image hook state into compact calibration summary arrays."""
    nb, nl = expected.vision_blocks, expected.language_layers
    vh, lh = expected.vision_heads, expected.language_heads
    qcount = len(calibrate.QUANTILES)

    def norm_stack(store, layers):
        if set(store) != {(layer, index) for layer in range(layers) for index in range(2)}:
            raise RuntimeError('RMSNorm calibration hooks missed a layer or norm')
        var = np.stack([np.stack([store[(layer, index)][0] for index in range(2)])
                        for layer in range(layers)]).astype(np.float32)
        mean = np.stack([np.stack([store[(layer, index)][1] for index in range(2)])
                         for layer in range(layers)]).astype(np.float32)
        return var, mean

    out = {}
    out['vision_norm_var'], out['vision_norm_mean'] = norm_stack(recorder.vision_norm, nb)
    out['lang_norm_var'], out['lang_norm_mean'] = norm_stack(recorder.lang_norm, nl)
    if recorder.vision_merger_norm is None:
        raise RuntimeError('merger RMSNorm hook did not fire')
    out['vision_merger_norm_var'] = np.asarray(recorder.vision_merger_norm[0], dtype=np.float32)
    out['vision_merger_norm_mean'] = np.asarray(recorder.vision_merger_norm[1], dtype=np.float32)
    if recorder.lang_final_norm is None:
        raise RuntimeError('final RMSNorm hook did not fire')
    out['lang_final_norm_var'] = np.asarray(recorder.lang_final_norm[0], dtype=np.float32)
    out['lang_final_norm_mean'] = np.asarray(recorder.lang_final_norm[1], dtype=np.float32)
    if recorder.vision_gelu is None:
        raise RuntimeError('merger GELU hook did not fire')
    out['vision_merger_gelu'] = np.asarray(recorder.vision_gelu, dtype=np.float32)

    def mlp_stack(store, layers, name):
        if set(store) != set(range(layers)):
            raise RuntimeError(f'{name} SwiGLU calibration missed a layer')
        out[f'{name}_mlp_gate'] = np.stack([store[i]['gate_q'] for i in range(layers)]).astype(np.float32)
        out[f'{name}_mlp_up'] = np.stack([store[i]['up_q'] for i in range(layers)]).astype(np.float32)
        out[f'{name}_mlp_silu_mul'] = np.stack([store[i]['silu_mul_q'] for i in range(layers)]).astype(np.float32)
        out[f'{name}_mlp_gate_absmax'] = np.asarray(
            [store[i]['gate_absmax'] for i in range(layers)], dtype=np.float32)
        out[f'{name}_mlp_up_absmax'] = np.asarray(
            [store[i]['up_absmax'] for i in range(layers)], dtype=np.float32)

    mlp_stack(recorder.vision_mlp, nb, 'vision')
    mlp_stack(recorder.lang_mlp, nl, 'lang')

    vision_attn = _stack_attention(recorder.vision_attn, nb, vh)
    lang_attn = _stack_attention(recorder.lang_attn, nl, lh)
    for prefix, data in (('vision', vision_attn), ('lang', lang_attn)):
        out[f'{prefix}_attn_score'] = data['score_q']
        out[f'{prefix}_attn_row_sum'] = data['row_sum_q']
        out[f'{prefix}_attn_row_max'] = data['row_max_q']
        out[f'{prefix}_attn_row_min'] = data['row_min_q']
        out[f'{prefix}_attn_row_range'] = data['row_range_q']
        out[f'{prefix}_attn_denom'] = data['denom_q']
        out[f'{prefix}_attn_absmax'] = data['absmax']
        out[f'{prefix}_attn_rows'] = data['rows']
        out[f'{prefix}_attn_valid_pairs'] = data['valid_pairs']
    for key, value in out.items():
        if key in ('lang_mlp_sample_rows', 'vision_attn_rows', 'lang_attn_rows',
                   'vision_attn_valid_pairs', 'lang_attn_valid_pairs',
                   'vision_mlp_gate_absmax', 'vision_mlp_up_absmax',
                   'lang_mlp_gate_absmax', 'lang_mlp_up_absmax',
                   'vision_attn_absmax', 'lang_attn_absmax'):
            continue
        if value.shape[-1] != qcount:
            raise RuntimeError(f'calibration quantile width mismatch for {key}')
    out['lang_mlp_sample_rows'] = np.asarray(lang_sample_rows, dtype=np.int32)
    return out


# ---------------------------------------------------------------------------
# Processor, generation, capture finalisation and output files
# ---------------------------------------------------------------------------

def _to_device(batch, device):
    import torch
    if hasattr(batch, 'to'):
        return batch.to(device)
    return {key: (value.to(device) if hasattr(value, 'to') else value)
            for key, value in batch.items()}


def _batch_cpu(batch):
    return {key: (value.detach().cpu() if hasattr(value, 'detach') else value)
            for key, value in batch.items()}


def _pad_token_id(processor, model):
    tokenizer = getattr(processor, 'tokenizer', None)
    for source in (tokenizer, model.config, getattr(model, 'generation_config', None)):
        value = getattr(source, 'pad_token_id', None) if source is not None else None
        if value is not None:
            return int(value)
    return 0


def preprocess_image(processor, rendered_prompt, rgb, expected):
    """Run the pinned processor on one fixed image and validate its output."""
    from PIL import Image
    batch = processor(text=[rendered_prompt], images=[Image.fromarray(rgb)], return_tensors='pt')
    cpu = _batch_cpu(batch)
    for key in DEFAULT_BATCH_KEYS:
        if key not in cpu:
            raise ValueError(f'processor output is missing {key!r}')
    info = check_inputs(cpu, rgb, expected)
    return batch, cpu, info


def generate_one(model, processor, batch, cpu_batch, info, recorder, layout, options,
                 offline, device):
    """Run fixed-round native greedy generation and finalise all capture points."""
    import torch
    expected = recorder.expected
    steps = int(options.max_new_tokens)
    length = int(info['input_length'])
    pad_id = _pad_token_id(processor, model)
    if not offline:
        torch.cuda.reset_peak_memory_stats()
    inputs = _to_device(batch, device)
    start = time.perf_counter()
    with torch.inference_mode():
        result = model.generate(
            **inputs,
            use_cache=True,
            do_sample=False,
            num_beams=1,
            max_new_tokens=steps,
            min_new_tokens=0,
            # EOS is disabled so fixed rounds always produce `steps` ids; the
            # client truncates at the first EOS when comparing to ciphertext.
            eos_token_id=None,
            pad_token_id=pad_id,
            repetition_penalty=1.0,
            # Unused under greedy decoding; set explicitly to 1.0 so the
            # official generation_config's 1e-6 temperature does not trigger
            # a do_sample=False warning in Transformers 4.51.3.
            temperature=1.0,
            output_logits=True,
            return_dict_in_generate=True,
        )
    generate_s = time.perf_counter() - start
    if getattr(result, 'logits', None) is None:
        raise RuntimeError('model.generate returned no logits')
    logits_list = list(result.logits)
    if len(logits_list) != steps:
        raise RuntimeError(f'expected {steps} generation steps, got {len(logits_list)}')
    step_logits = np.stack([
        tensor.detach().float().cpu().numpy().reshape(-1) for tensor in logits_list
    ])
    if step_logits.shape != (steps, expected.vocab_size):
        raise RuntimeError(f'unexpected step logits shape {step_logits.shape}')
    if not np.isfinite(step_logits).all():
        raise FloatingPointError('non-finite logits from native generation')
    sequences = result.sequences.detach().cpu().numpy().astype(np.int64)
    if sequences.shape != (1, length + steps):
        raise RuntimeError(f'unexpected generated sequence shape {sequences.shape}')
    if not np.array_equal(sequences[0, :length], cpu_batch['input_ids'][0].numpy()):
        raise RuntimeError('generated sequence does not start with the prompt input ids')
    generated_ids = sequences[0, length:]
    greedy = step_logits.argmax(axis=1)
    if not np.array_equal(greedy, generated_ids):
        raise RuntimeError('generated ids are not raw greedy argmax; check generation processors')

    top5_ids = np.empty((steps, 5), dtype=np.int64)
    top5_logits = np.empty((steps, 5), dtype=np.float32)
    for step in range(steps):
        row = step_logits[step]
        candidate = np.argpartition(-row, 4)[:5]
        candidate = candidate[np.argsort(-row[candidate], kind='stable')]
        top5_ids[step] = candidate
        top5_logits[step] = row[candidate]
    margins = top5_logits[:, 0] - top5_logits[:, 1]

    eos_ids = _eos_token_ids(model)
    eos_positions = (np.flatnonzero(np.isin(generated_ids, eos_ids))
                     if eos_ids else np.empty(0, dtype=np.int64))
    truncated_ids = (generated_ids[:int(eos_positions[0])] if eos_positions.size
                     else generated_ids.copy())
    generated_text = _tokenizer_decode(processor, generated_ids, skip_special_tokens=False)
    generated_text_clean = _tokenizer_decode(processor, generated_ids, skip_special_tokens=True)
    truncated_text = _tokenizer_decode(processor, truncated_ids, skip_special_tokens=False)
    truncated_text_clean = _tokenizer_decode(processor, truncated_ids, skip_special_tokens=True)

    record = {
        'input_ids': cpu_batch['input_ids'][0].numpy().astype(np.int64),
        'first_logits': step_logits[0].astype(np.float32),
        'generated_ids': generated_ids.astype(np.int64),
        'step_top5_ids': top5_ids,
        'step_top5_logits': top5_logits,
        'step_logit_margins': margins.astype(np.float32),
        'eos_token_ids': np.asarray(eos_ids, dtype=np.int64),
        'eos_positions': eos_positions.astype(np.int64),
        'truncated_ids': truncated_ids.astype(np.int64),
        'generated_text': np.asarray(generated_text if generated_text is not None else ''),
        'generated_text_clean': np.asarray(
            generated_text_clean if generated_text_clean is not None else ''),
        'truncated_text': np.asarray(truncated_text if truncated_text is not None else ''),
        'truncated_text_clean': np.asarray(
            truncated_text_clean if truncated_text_clean is not None else ''),
        'first_top1_id': np.asarray(top5_ids[0, 0], dtype=np.int64),
        'first_margin': np.asarray(margins[0], dtype=np.float32),
    }

    memory = None
    if not offline:
        memory = {
            'peak_allocated_bytes': int(torch.cuda.max_memory_allocated()),
            'peak_reserved_bytes': int(torch.cuda.max_memory_reserved()),
        }

    replay_x, replay_y, replay_token_ids = _replay_arrays(recorder, expected)
    mrope = _mrope_check(model, recorder, cpu_batch, expected)
    vision_checked = _vision_block_check(recorder, layout, expected)
    calibration = None
    if recorder.calibration:
        lang_sample_rows = recorder.lang_mlp.get(0, {}).get('sample_rows')
        if not lang_sample_rows:
            raise RuntimeError('language SwiGLU calibration hooks did not fire')
        calibration = collect_calibration(recorder, expected, lang_sample_rows)
    return {
        'record': record,
        'replay_x': replay_x,
        'replay_y': replay_y,
        'replay_token_ids': replay_token_ids,
        'mrope': mrope,
        'vision_blocks_checked': vision_checked,
        'calibration': calibration,
        'generate_s': generate_s,
        'memory': memory,
        'pad_token_id': pad_id,
        'eos_ids': eos_ids,
        'generated_text': generated_text,
        'generated_text_clean': generated_text_clean,
        'truncated_text': truncated_text,
        'truncated_text_clean': truncated_text_clean,
        'eos_positions': eos_positions,
        'truncated_ids': truncated_ids,
    }


def default_loader(checkpoint):
    """Load the official Lingshu-32B checkpoint in the pinned 4.51.3 environment."""
    import torch
    import transformers
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    if transformers.__version__ != '4.51.3':
        raise RuntimeError('use the separate Transformers 4.51.3 reference environment')
    if not torch.cuda.is_available():
        raise RuntimeError('native reference needs CUDA')
    checkpoint = Path(checkpoint)
    if not checkpoint.is_dir():
        raise FileNotFoundError('checkpoint directory not found')
    processor = AutoProcessor.from_pretrained(
        str(checkpoint), local_files_only=True, use_fast=False,
        min_pixels=SIDE ** 2, max_pixels=SIDE ** 2)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        str(checkpoint), torch_dtype=torch.bfloat16, device_map={'': 0},
        local_files_only=True, attn_implementation='sdpa').eval()
    return model, processor


def validate_output_dir(out, checkpoint=None, repo_root=None):
    """The oracle directory must be fresh and outside Git and the checkpoint."""
    out_path = Path(out).resolve()
    repo = Path(repo_root if repo_root is not None else Path(__file__).resolve().parents[1]).resolve()
    if out_path.is_relative_to(repo):
        raise ValueError('use a fresh private output directory outside the checkout')
    if checkpoint is not None:
        checkpoint_path = Path(checkpoint).resolve()
        if out_path.is_relative_to(checkpoint_path):
            raise ValueError('output directory must be outside the checkpoint')
    if out_path.exists():
        raise FileExistsError('output directory already exists; use a fresh path')
    return out_path


def structure_payload(expected, info, layout, mrope):
    """Structure metadata shared by the manifest and calibration.json."""
    return {
        'side': expected.side,
        'image_grid_thw': IMAGE_GRID,
        'input_length': int(info['input_length']),
        'image_positions': [int(value) for value in info['image_positions']],
        'first_image_position': int(info['first_image_position']),
        'last_image_position': int(info['last_image_position']),
        'vision_patches': expected.vision_patches,
        'vision_tokens': expected.vision_tokens,
        'vision_blocks': expected.vision_blocks,
        'vision_heads': expected.vision_heads,
        'vision_head_dim': expected.vision_head_dim,
        'vision_hidden': expected.vision_hidden,
        'vision_intermediate': expected.vision_intermediate,
        'full_attention_blocks': list(expected.fullatt_blocks),
        'block_kinds': list(layout['block_kinds']),
        'window_size': expected.window_size,
        'spatial_merge_size': expected.spatial_merge_size,
        'patch_size': expected.patch_size,
        'temporal_patch_size': expected.temporal_patch_size,
        'window_index': layout['window_index'].tolist(),
        'cu_window_seqlens': layout['cu_window_seqlens'].tolist(),
        'cu_seqlens': layout['cu_seqlens'].tolist(),
        'language_layers': expected.language_layers,
        'language_heads': expected.language_heads,
        'kv_heads': expected.kv_heads,
        'language_head_dim': expected.language_head_dim,
        'language_hidden': expected.language_hidden,
        'language_intermediate': expected.language_intermediate,
        'vocab_size': expected.vocab_size,
        'image_token_id': expected.image_token_id,
        'vision_start_token_id': expected.vision_start_token_id,
        'vision_end_token_id': expected.vision_end_token_id,
        'mrope_section': list(expected.mrope_section),
        'mrope_position_ids': mrope['positions'].tolist(),
        'rope_delta': int(mrope['rope_delta']),
        'mrope_check': mrope['check'],
    }


def save_structure(out_dir, expected, info, layout, mrope):
    np.savez(
        out_dir / 'structure.npz',
        window_index=layout['window_index'],
        cu_window_seqlens=layout['cu_window_seqlens'],
        cu_seqlens=layout['cu_seqlens'],
        full_attention_blocks=np.asarray(expected.fullatt_blocks, dtype=np.int32),
        block_kinds=np.asarray(layout['block_kinds']),
        vision_pos_ids=layout['vision_pos_ids'],
        vision_patch_order=layout['vision_patch_order'],
        vision_rotary=layout['vision_rotary'],
        vision_cos=layout['vision_cos'],
        vision_sin=layout['vision_sin'],
        image_grid_thw=np.asarray(IMAGE_GRID, dtype=np.int32),
        input_ids=np.asarray(info['input_ids'], dtype=np.int64),
        image_positions=np.asarray(info['image_positions'], dtype=np.int32),
        mrope_position_ids=np.asarray(mrope['positions'], dtype=np.int64),
        mrope_cos=np.asarray(mrope['cos'], dtype=np.float32),
        mrope_sin=np.asarray(mrope['sin'], dtype=np.float32),
        rope_delta=np.asarray(mrope['rope_delta'], dtype=np.int64),
    )


def save_images(out_dir, names, images):
    np.savez_compressed(
        out_dir / 'images.npz',
        names=np.asarray(list(names)),
        **{name: images[name] for name in names},
    )


def save_replay(out_dir, names, replay_points, results):
    layers = np.asarray([point['layer'] for point in replay_points], dtype=np.int32)
    positions = np.asarray([point['position'] for point in replay_points], dtype=np.int32)
    selectors = np.asarray([point['position_selector'] for point in replay_points])
    point_names = np.asarray([point['name'] for point in replay_points])
    token_ids = np.stack([result['replay_token_ids'] for result in results])
    if not all(np.array_equal(row, token_ids[0]) for row in token_ids):
        raise RuntimeError('replay token ids differ across images')
    x = np.stack([result['replay_x'] for result in results])
    y = np.stack([result['replay_y'] for result in results])
    np.savez(
        out_dir / 'replay.npz',
        image_names=np.asarray(list(names)),
        point_names=point_names,
        layers=layers,
        positions=positions,
        position_selectors=selectors,
        token_ids=token_ids,
        x=x,
        y=y,
    )
    default = results[0]
    np.savez(
        out_dir / 'k0.npz',
        x=default['replay_x'][0].astype(np.float32),
        y=default['replay_y'][0].astype(np.float32),
        layer=np.asarray(replay_points[0]['layer'], dtype=np.int16),
        position=np.asarray(replay_points[0]['position'], dtype=np.int32),
        token_id=np.asarray(replay_points[0]['token_id'], dtype=np.int64),
    )
    return x, y, token_ids


def save_calibration(out_dir, expected, names, calibrations, structure):
    """Write compact private calibration summaries (not raw token activations)."""
    if not calibrations:
        raise ValueError('no calibration records to save')
    keys = list(calibrations[0].keys())
    for key in keys:
        if any(key not in record for record in calibrations):
            raise RuntimeError(f'calibration key {key!r} missing from an image')
        if any(record[key].shape != calibrations[0][key].shape
               for record in calibrations[1:]):
            raise RuntimeError(f'calibration key {key!r} has inconsistent shapes')
    arrays = {}
    for key in keys:
        arrays[key] = np.stack([np.asarray(record[key]) for record in calibrations])
    roles = [SPEC_BY_NAME[name].role for name in names]
    arrays['image_names'] = np.asarray(list(names))
    arrays['image_roles'] = np.asarray(roles)
    arrays['quantiles'] = calibrate.QUANTILES.astype(np.float64)
    arrays['input_lengths'] = np.asarray([structure['input_length']] * len(names), dtype=np.int32)
    arrays['first_image_positions'] = np.asarray(
        [structure['first_image_position']] * len(names), dtype=np.int32)
    np.savez_compressed(out_dir / 'calibration.npz', **arrays)

    sample_rows = calibrations[0].get('lang_mlp_sample_rows')
    sampling = {
        'attention_scores': 'exact: all valid score pairs per layer and head, all query rows (prefill only)',
        'attention_row_stats': 'exact: row sum/max/min/range and softmax denominator over all valid keys, all query rows',
        'rmsnorm': 'exact: per-token variance and mean over all hidden dimensions of the RMSNorm input, all prefill tokens',
        'vision_swiglu': 'exact: all 256 patch rows; gate/up quantiles and absmax over all rows',
        'language_swiglu': {
            'rows': int(calibrate.LANG_MLP_SAMPLE_ROWS),
            'actual_rows': int(len(sample_rows)) if sample_rows is not None else None,
            'rule': 'quantiles over deterministic evenly spaced token rows (route_a.calibrate.even_rows); absmax over all prefill tokens',
        },
        'merger_gelu': 'exact: all 64 merged rows',
        'steps': 'prefill only; decode steps are not included in calibration statistics',
        'score_recompute': 'scores recomputed in float32 from the captured q/k projections after the same RoPE; masked positions excluded',
        'quantile_grid': '105 points: 0, 0.1%, 0.5%, 1%..99%, 99.5%, 99.9%, 100%',
    }
    descriptions = {
        'vision_norm_var': 'RMSNorm input per-token variance, vision blocks x (norm1,norm2) x quantiles',
        'vision_norm_mean': 'RMSNorm input per-token mean, vision blocks x (norm1,norm2) x quantiles',
        'vision_merger_norm_var': 'merger ln_q input variance quantiles',
        'vision_merger_norm_mean': 'merger ln_q input mean quantiles',
        'vision_mlp_gate': 'vision SwiGLU gate_proj output quantiles',
        'vision_mlp_up': 'vision SwiGLU up_proj output quantiles',
        'vision_mlp_silu_mul': 'vision silu(gate)*up quantiles',
        'vision_mlp_gate_absmax': 'vision gate_proj absmax over all rows',
        'vision_mlp_up_absmax': 'vision up_proj absmax over all rows',
        'vision_merger_gelu': 'merger GELU input quantiles',
        'vision_attn_score': 'vision pre-softmax score quantiles per block and head',
        'vision_attn_row_sum': 'vision raw score row-sum quantiles per block and head',
        'vision_attn_row_max': 'vision row-max score quantiles per block and head',
        'vision_attn_row_min': 'vision row-min score quantiles per block and head',
        'vision_attn_row_range': 'vision row range (max-min) quantiles per block and head',
        'vision_attn_denom': 'vision softmax row-denominator quantiles per block and head',
        'vision_attn_absmax': 'vision score absmax per block and head',
        'vision_attn_rows': 'number of query rows per vision block',
        'vision_attn_valid_pairs': 'number of valid score pairs per vision block',
        'lang_norm_var': 'RMSNorm input per-token variance, decoder layers x (input,post-attention) x quantiles',
        'lang_norm_mean': 'RMSNorm input per-token mean, decoder layers x (input,post-attention) x quantiles',
        'lang_final_norm_var': 'final model.norm input variance quantiles',
        'lang_final_norm_mean': 'final model.norm input mean quantiles',
        'lang_mlp_gate': 'decoder SwiGLU gate_proj output quantiles (sampled rows)',
        'lang_mlp_up': 'decoder SwiGLU up_proj output quantiles (sampled rows)',
        'lang_mlp_silu_mul': 'decoder silu(gate)*up quantiles (sampled rows)',
        'lang_mlp_gate_absmax': 'decoder gate_proj absmax over all prefill tokens',
        'lang_mlp_up_absmax': 'decoder up_proj absmax over all prefill tokens',
        'lang_attn_score': 'decoder causal pre-softmax score quantiles per layer and head',
        'lang_attn_row_sum': 'decoder raw score row-sum quantiles per layer and head',
        'lang_attn_row_max': 'decoder row-max score quantiles per layer and head',
        'lang_attn_row_min': 'decoder row-min score quantiles per layer and head',
        'lang_attn_row_range': 'decoder row range (max-min) quantiles per layer and head',
        'lang_attn_denom': 'decoder softmax row-denominator quantiles per layer and head',
        'lang_attn_absmax': 'decoder score absmax per layer and head',
        'lang_attn_rows': 'number of query rows per decoder layer',
        'lang_attn_valid_pairs': 'number of valid causal score pairs per decoder layer',
        'lang_mlp_sample_rows': 'sampled token rows used for language SwiGLU quantiles',
    }
    meta = {
        'schema': CALIBRATION_SCHEMA,
        'private': True,
        'created_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'images': {
            'order': list(names),
            'calibration': [name for name in names if SPEC_BY_NAME[name].role == 'calibration'],
            'holdout': [name for name in names if SPEC_BY_NAME[name].role == 'holdout'],
        },
        'quantiles': calibrate.QUANTILES.tolist(),
        'sampling': sampling,
        'structure': structure,
        'arrays': {
            key: {'shape': list(value.shape), 'dtype': str(value.dtype),
                  'description': descriptions.get(key, '')}
            for key, value in arrays.items()
        },
        'note': ('Private calibration summary; no per-token activation tensors are stored. '
                 'Fit and validate intervals with `python -m route_a.calibrate --oracle <dir>`. '
                 'Statistics cover the prefill only.'),
    }
    if not meta['images']['calibration'] or not meta['images']['holdout']:
        meta['warning'] = ('calibration and holdout roles are both required for '
                           'route_a.calibrate; rerun with --images including both roles')
    _write_json(meta, out_dir / 'calibration.json')
    return meta


def hash_outputs(out_dir):
    """SHA-256 of every output file except the manifest pair itself."""
    out_dir = Path(out_dir)
    result = {}
    for path in sorted(out_dir.rglob('*')):
        if not path.is_file():
            continue
        relative = path.relative_to(out_dir).as_posix()
        if relative in ('manifest.json', 'manifest.sha256'):
            continue
        result[relative] = {'sha256': hash_file(path), 'bytes': path.stat().st_size}
    return result


def write_manifest(out_dir, payload):
    """Write manifest.json and a detached manifest.sha256; make both read-only."""
    out_dir = Path(out_dir)
    manifest = dict(payload)
    manifest['files'] = hash_outputs(out_dir)
    manifest_path = out_dir / 'manifest.json'
    sha_path = out_dir / 'manifest.sha256'
    if manifest_path.exists() or sha_path.exists():
        raise FileExistsError('manifest already exists; refusing to overwrite')
    _write_json(manifest, manifest_path)
    digest = hash_file(manifest_path)
    sha_path.write_text(f'{digest}  manifest.json\n', encoding='utf-8')
    if os.name == 'posix':
        os.chmod(manifest_path, 0o400)
        os.chmod(sha_path, 0o400)
    return manifest


def verify_output_manifest(out_dir):
    """Recompute the detached manifest hash and every recorded file hash."""
    out_dir = Path(out_dir)
    manifest_path = out_dir / 'manifest.json'
    sha_path = out_dir / 'manifest.sha256'
    if not manifest_path.is_file() or not sha_path.is_file():
        raise FileNotFoundError('manifest.json/manifest.sha256 not found')
    recorded = sha_path.read_text(encoding='utf-8').split()[0]
    if recorded != hash_file(manifest_path):
        raise ValueError('manifest.sha256 does not match manifest.json')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    actual = hash_outputs(out_dir)
    if actual != manifest.get('files'):
        raise ValueError('output files do not match the hashes in manifest.json')
    return manifest


# ---------------------------------------------------------------------------
# Options and the main runner
# ---------------------------------------------------------------------------

@dataclass
class Options:
    images: tuple = IMAGE_NAMES
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS
    calibrate: bool = False
    replay_layers: str = DEFAULT_REPLAY_LAYERS
    replay_positions: str = DEFAULT_REPLAY_POSITIONS
    revision: str = PINNED_REVISION


def run(checkpoint, out, options=None, *, loader=None, expected=LINGSHU):
    """Build the native plaintext oracle.  ``loader`` exists for offline tests."""
    import torch

    options = options or Options()
    run_start = time.perf_counter()
    if not 1 <= int(options.max_new_tokens) <= MAX_NEW_TOKENS_LIMIT:
        raise ValueError(f'max_new_tokens must be in [1, {MAX_NEW_TOKENS_LIMIT}]')
    offline = loader is not None
    checkpoint_path = Path(checkpoint)
    out_dir = validate_output_dir(out, checkpoint=checkpoint_path, repo_root=None)
    names = tuple(options.images)
    images = build_images(names)
    image_meta = image_specs_manifest(images)
    code_sha = image_generation_code_sha256()
    device = 'cpu' if offline else 'cuda:0'
    if not offline and not torch.cuda.is_available():
        raise RuntimeError('native reference needs CUDA')

    if not offline:
        torch.cuda.reset_peak_memory_stats()
    load_start = time.perf_counter()
    pinned_tensors = None
    if offline:
        model, processor = loader(checkpoint)
    else:
        pinned_tensors = verify_pinned_tensors(checkpoint)
        model, processor = default_loader(checkpoint)
    metadata = hash_metadata_files(checkpoint) if checkpoint_path.is_dir() else {}
    load_s = time.perf_counter() - load_start
    load_peak_allocated = load_peak_reserved = None
    if not offline:
        load_peak_allocated = int(torch.cuda.max_memory_allocated())
        load_peak_reserved = int(torch.cuda.max_memory_reserved())
    environment = environment_info(offline)
    config_checks = check_model_config(model, expected)

    conversation = build_conversation()
    rendered = processor.apply_chat_template(
        conversation, tokenize=False, add_generation_prompt=ADD_GENERATION_PROMPT)
    if not isinstance(rendered, str) or not rendered:
        raise ValueError('processor.apply_chat_template did not return prompt text')
    prompt_sha = hashlib.sha256(rendered.encode('utf-8')).hexdigest()
    prompt_meta = {
        'text': PUBLIC_PROMPT,
        'conversation': conversation,
        'add_generation_prompt': ADD_GENERATION_PROMPT,
        'rendered': rendered,
        'rendered_sha256': prompt_sha,
        'tokenizer_config_sha256': metadata.get('tokenizer_config.json', {}).get('sha256'),
        'public': True,
        'note': 'fixed public question; no patient data and no label-derived prompt',
    }

    first_name = names[0]
    first_preprocess_start = time.perf_counter()
    first_batch, first_cpu, first_info = preprocess_image(
        processor, rendered, images[first_name], expected)
    first_preprocess_s = time.perf_counter() - first_preprocess_start
    replay_points = resolve_replay_points(
        options.replay_layers, options.replay_positions, first_info['input_ids'],
        expected.language_layers, expected.image_token_id)
    layout = vision_layout(expected)
    layout_checks = crosscheck_vision_layout(model, layout, expected, first_cpu['image_grid_thw'])

    out_dir.mkdir(mode=0o700, parents=True, exist_ok=False)
    recorder = Recorder(expected, replay_points, options.calibrate)
    handles = attach_hooks(model, recorder)
    results = []
    summaries = {}
    calibrations = []
    first_structure = None
    first_mrope = None
    try:
        for index, name in enumerate(names):
            image_start = time.perf_counter()
            if index == 0:
                batch, cpu, info = first_batch, first_cpu, first_info
                preprocess_s = first_preprocess_s
            else:
                preprocess_start = time.perf_counter()
                batch, cpu, info = preprocess_image(processor, rendered, images[name], expected)
                preprocess_s = time.perf_counter() - preprocess_start
                if info['input_ids'].tolist() != first_info['input_ids'].tolist():
                    raise RuntimeError('prompt token ids changed between images')
                if info['image_positions'] != first_info['image_positions']:
                    raise RuntimeError('image positions changed between images')
            recorder.reset(name)
            result = generate_one(model, processor, batch, cpu, info, recorder, layout,
                                  options, offline, device)
            mrope = result['mrope']
            if first_mrope is None:
                first_mrope = mrope
            elif not np.array_equal(mrope['positions'], first_mrope['positions']):
                raise RuntimeError('mRoPE positions changed between images')
            if first_structure is None:
                first_structure = structure_payload(expected, info, layout, mrope)

            save_start = time.perf_counter()
            image_dir = out_dir / name
            image_dir.mkdir(mode=0o700)
            np.savez_compressed(image_dir / 'native.npz', **result['record'])
            save_s = time.perf_counter() - save_start
            image_total_s = time.perf_counter() - image_start

            record = result['record']
            summaries[name] = {
                'input_length': int(info['input_length']),
                'image_sha256': array_sha256(images[name]),
                'first_image_position': int(info['first_image_position']),
                'last_image_position': int(info['last_image_position']),
                'pixel_max_abs_diff': float(info['pixel_max_abs_diff']),
                'first_logits_sha256': array_sha256(record['first_logits']),
                'generated_ids': record['generated_ids'].tolist(),
                'generated_text': result['generated_text'],
                'generated_text_clean': result['generated_text_clean'],
                'eos_token_ids_configured': result['eos_ids'],
                'eos_positions': result['eos_positions'].tolist(),
                'truncated_ids': result['truncated_ids'].tolist(),
                'truncated_text': result['truncated_text'],
                'truncated_text_clean': result['truncated_text_clean'],
                'first_top1_id': int(record['first_top1_id']),
                'first_top5_ids': record['step_top5_ids'][0].tolist(),
                'first_top5_logits': [float(value) for value in record['step_top5_logits'][0]],
                'first_margin': float(record['first_margin']),
                'step_top5_ids': record['step_top5_ids'].tolist(),
                'step_logit_margins': [float(value) for value in record['step_logit_margins']],
                'replay_x_sha256': array_sha256(result['replay_x']),
                'replay_y_sha256': array_sha256(result['replay_y']),
                'mrope_check': mrope['check'],
                'vision_blocks_checked': int(result['vision_blocks_checked']['blocks_checked']),
                'vision_cos_max_abs_diff': float(result['vision_blocks_checked']['cos_max_abs_diff']),
                'vision_sin_max_abs_diff': float(result['vision_blocks_checked']['sin_max_abs_diff']),
                'timing': {
                    'preprocess_s': round(preprocess_s, 4),
                    'generate_s': round(result['generate_s'], 4),
                    'save_s': round(save_s, 4),
                    'total_s': round(image_total_s, 4),
                },
                'memory': result['memory'],
            }
            results.append(result)
            if result['calibration'] is not None:
                calibrations.append(result['calibration'])
    finally:
        for handle in handles:
            handle.remove()

    if first_mrope is None or first_structure is None:
        raise RuntimeError('no images were processed')
    structure = first_structure

    replay_x, replay_y, replay_token_ids = save_replay(out_dir, names, replay_points, results)
    save_images(out_dir, names, images)
    save_structure(out_dir, expected, first_info, layout, first_mrope)
    (out_dir / 'native.npz').write_bytes((out_dir / names[0] / 'native.npz').read_bytes())

    calibration_meta = None
    if options.calibrate:
        calibration_meta = save_calibration(out_dir, expected, names, calibrations, structure)

    total_s = time.perf_counter() - run_start
    per_image_peak_allocated = [item['memory']['peak_allocated_bytes']
                                for item in summaries.values()
                                if item['memory'] is not None]
    per_image_peak_reserved = [item['memory']['peak_reserved_bytes']
                               for item in summaries.values()
                               if item['memory'] is not None]
    if offline:
        memory_meta = {
            'cuda_memory': None,
            'note': 'offline mock loader; no CUDA measurements',
            'host_rss_peak_bytes_at_manifest': host_rss_peak_bytes(),
        }
    else:
        memory_meta = {
            'peak_allocated_bytes': max([load_peak_allocated] + per_image_peak_allocated),
            'peak_reserved_bytes': max([load_peak_reserved] + per_image_peak_reserved),
            'load_peak_allocated_bytes': load_peak_allocated,
            'load_peak_reserved_bytes': load_peak_reserved,
            'per_image': {name: summaries[name]['memory'] for name in names},
            'host_rss_peak_bytes_at_manifest': host_rss_peak_bytes(),
            'note': 'torch.cuda.max_memory_allocated/reserved; per-image peaks reset before generation; includes calibration hooks',
        }

    pinned_status = pinned_metadata_status(metadata, options.revision)
    if options.revision == PINNED_REVISION and pinned_status is False:
        print('warning: checkpoint metadata hashes do not match the pinned revision; '
              'pinned BF16 tensor verification still passed', file=sys.stderr)

    manifest = {
        'schema': ORACLE_SCHEMA,
        'created_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'private': True,
        'route': 'A',
        'stage': 'plaintext_native_only',
        'reference_kind': 'native_plaintext_greedy',
        'ckks': False,
        'gpu_runtime': False,
        'model': {
            'family': 'Lingshu-32B' if expected is LINGSHU else model.__class__.__name__,
            'class': model.__class__.__name__,
            'revision': options.revision,
            'pinned_revision': PINNED_REVISION,
            'revision_is_pinned': options.revision == PINNED_REVISION,
            'dtype': 'mock' if offline else 'bfloat16',
            'device': device,
            'metadata_files': metadata,
            'pinned_metadata_matches': pinned_status,
            'pinned_tensors': pinned_tensors,
            'checkpoint_path_recorded': False,
            'note': 'local checkpoint path is intentionally not recorded; revision, metadata hashes and pinned tensor hashes identify the weights',
        },
        'environment': environment,
        'config_checks': config_checks,
        'prompt': prompt_meta,
        'image_generation': {
            'side': SIDE,
            'dtype': 'uint8',
            'code_sha256': code_sha,
            'order': list(names),
            'specs': image_meta,
        },
        'generation': {
            'do_sample': False,
            'num_beams': 1,
            'max_new_tokens': int(options.max_new_tokens),
            'min_new_tokens': 0,
            'eos_token_id_override': None,
            'eos_token_ids_configured': _eos_token_ids(model),
            'pad_token_id': results[0]['pad_token_id'],
            'repetition_penalty': 1.0,
            'temperature': 1.0,
            'temperature_note': 'unused under greedy decoding; overrides the official 1e-6 to avoid a 4.51.3 warning',
            'use_cache': True,
            'output_logits': True,
            'return_dict_in_generate': True,
            'fixed_rounds': True,
            'eos_handling': ('EOS never stops generation; generated_ids always has max_new_tokens ids; '
                             'truncated_ids and eos_positions are saved for client-side truncation'),
            'greedy_consistency': 'generated_ids == argmax(raw step logits) asserted for every step',
            'determinism_note': ('greedy decoding on the same stack and checkpoint is deterministic in '
                                 'token ids; full-vocabulary logits may differ in the last bfloat16 bits '
                                 'across kernels or hardware'),
        },
        'structure': structure,
        'layout_checks': layout_checks,
        'replay': {
            'points': replay_points,
            'default_k0': {
                'name': replay_points[0]['name'],
                'layer': replay_points[0]['layer'],
                'position': replay_points[0]['position'],
                'token_id': replay_points[0]['token_id'],
            },
            'prefill_only': True,
            'note': 'x is the k_proj input after input_layernorm; y is the k_proj output; default layer 0 first-image point is k0.npz for route_a.demo --native',
            'file': 'replay.npz',
            'k0_file': 'k0.npz',
        },
        'calibration': {
            'enabled': bool(options.calibrate),
            'schema': CALIBRATION_SCHEMA if options.calibrate else None,
            'files': ['calibration.json', 'calibration.npz'] if options.calibrate else [],
            'prefill_only': True,
            'fit_command': ('python -m route_a.calibrate --oracle <oracle_dir>  # writes <oracle_dir>-fit/calibration_fit.{json,npz}'
                            if options.calibrate else None),
            'note': ('calibration.npz stores only quantile summaries and valid-pair counts; no raw activations. '
                     'The fit step writes a sibling <oracle>-fit directory by default so this manifest stays valid.'),
        },
        'per_image': summaries,
        'timing': {
            'model_load_s': round(load_s, 3),
            'total_s': round(total_s, 3),
            'per_image': {name: summaries[name]['timing'] for name in names},
        },
        'memory': memory_meta,
        'replay_max_abs': {
            'x': float(np.max(np.abs(replay_x))),
            'y': float(np.max(np.abs(replay_y))),
        },
        'notes': [
            'Plaintext native reference and diagnostics only; no CKKS ciphertext, key or security claim.',
            'Synthetic public images and a fixed public question; no patient data.',
            'The oracle directory is private and must stay outside Git; only aggregate summaries are public.',
            'Generated ids are fixed-round greedy argmax with eos_token_id disabled and repetition_penalty=1.0.',
            'Calibration statistics cover the prefill only; language SwiGLU quantiles use sampled token rows.',
        ],
    }
    manifest = write_manifest(out_dir, manifest)
    elapsed = time.perf_counter() - run_start
    summary = {
        'stage': 'plaintext_native_only',
        'images': list(names),
        'input_length': int(first_info['input_length']),
        'generated_per_image': int(options.max_new_tokens),
        'first_image_position': int(first_info['first_image_position']),
        'replay_points': len(replay_points),
        'calibration': bool(options.calibrate),
        'calibration_fit_command': (f'python -m route_a.calibrate --oracle {out_dir} '
                                    f'--out {out_dir}-fit' if options.calibrate else None),
        'peak_allocated_bytes': memory_meta.get('peak_allocated_bytes'),
        'model_load_s': round(load_s, 3),
        'total_s': round(total_s, 3),
        'elapsed_s': round(elapsed, 3),
        'manifest_sha256': (out_dir / 'manifest.sha256').read_text(encoding='utf-8').split()[0],
    }
    print(json.dumps(summary, ensure_ascii=False, default=_json_default))
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--checkpoint', type=Path, required=True,
                        help='local official Lingshu-32B checkpoint directory')
    parser.add_argument('--out', type=Path, required=True,
                        help='fresh private oracle directory outside the checkout')
    parser.add_argument('--images', default='all',
                        help=f'all or comma-separated subset of {", ".join(IMAGE_NAMES)}')
    parser.add_argument('--max-new-tokens', type=int, default=DEFAULT_MAX_NEW_TOKENS,
                        help=f'fixed greedy rounds, 1..{MAX_NEW_TOKENS_LIMIT} (default {DEFAULT_MAX_NEW_TOKENS}; use 8 for the 8-step reference)')
    parser.add_argument('--calibrate', action='store_true',
                        help='collect compact per-layer/head calibration summaries (prefill only)')
    parser.add_argument('--replay-layers', default=DEFAULT_REPLAY_LAYERS,
                        help=f'decoder layers for K input/output replay (default {DEFAULT_REPLAY_LAYERS}); layer 0 first-image is always added')
    parser.add_argument('--replay-positions', default=DEFAULT_REPLAY_POSITIONS,
                        help=f'position selectors or token indexes ({", ".join(POSITION_SELECTORS)}); default {DEFAULT_REPLAY_POSITIONS}')
    parser.add_argument('--revision', default=PINNED_REVISION,
                        help='checkpoint revision recorded in the manifest (default: pinned Hugging Face commit)')
    args = parser.parse_args(argv)
    options = Options(
        images=parse_image_names(args.images),
        max_new_tokens=args.max_new_tokens,
        calibrate=args.calibrate,
        replay_layers=args.replay_layers,
        replay_positions=args.replay_positions,
        revision=args.revision,
    )
    run(args.checkpoint, args.out, options)


if __name__ == '__main__':
    main()
