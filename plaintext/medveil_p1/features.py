"""Mask/image-derived proxy attributes for the ISIC-2016 public pretrial.

All formulas are fixed before test inference.  No function in this module
accepts or reads a diagnosis label.  The attributes are *not* SkinCon expert
concepts: they are computed from the image plus an additional human
segmentation mask.

Frozen definitions
------------------
Let F be the set of pixels with mask > 127 (native resolution), H x W the image
size, and Y = 0.299 R + 0.587 G + 0.114 B (Rec.601 luma, 0-255).

1. area_ratio          |F| / (H * W)
2. circularity         4 * pi * A / P^2, where A = |F| and P is the sum of
                       skimage.measure.regionprops(...).perimeter over 8-connected
                       foreground components (marching-squares perimeter; holes
                       included).  P == 0 -> unknown.
3. bbox_aspect         (max_col - min_col + 1) / (max_row - min_row + 1),
                       inclusive extents of F.
4. lr_reflection       Crop to the inclusive bbox of F.  Let Fh be F flipped
                       left-right and Yh the cropped luma flipped left-right.
                       Mean |Y - Yh| over (F | Fh).  The reflection axis is the
                       bbox centre; the metric mixes shape and luminance
                       asymmetry by design.
5. tb_reflection       Same with a top-bottom flip.
6. mean_luma           mean(Y) over F (0-255).
7. std_luma            population std (ddof=0) of Y over F (0-255).
8. lab_color_contrast  sRGB (0-255) -> CIELAB D65; mean Lab over F and mean Lab
                       over all non-F pixels ("background complement", not a
                       ring); DeltaE76 between the two mean Lab vectors.  The
                       L1 background check is not used.  No non-F pixels -> unknown.

Tertile bins
------------
For each field, q1 and q2 are the linear 1/3 and 2/3 quantiles of that field's
non-missing values over the official Training split (all 900 images).  Values
are coded as: x <= q1 -> "低"; q1 < x <= q2 -> "中"; x > q2 -> "高"; missing ->
"?".  Missing is never imputed.  Test labels are never used for thresholds.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
from PIL import Image

from .config import FIELD_KEYS, LEVELS, UNKNOWN

# Expected values used by unit tests and the synthetic demo.
MASK_THRESHOLD = 127


def _as_rgb(rgb) -> np.ndarray:
    arr = np.asarray(rgb)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"expected HxWx3 RGB array, got {arr.shape}")
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr


def _as_mask(mask, shape) -> np.ndarray:
    arr = np.asarray(mask)
    if arr.ndim == 3:
        if arr.shape[2] == 1:
            arr = arr[..., 0]
        else:
            raise ValueError(f"expected single-channel mask, got {arr.shape}")
    if arr.shape != shape:
        raise ValueError(f"mask shape {arr.shape} != image shape {shape}")
    return arr > MASK_THRESHOLD


def _luma(rgb: np.ndarray) -> np.ndarray:
    x = rgb.astype(np.float32)
    return x[..., 0] * 0.299 + x[..., 1] * 0.587 + x[..., 2] * 0.114


def empty_features() -> dict[str, float | None]:
    return {key: None for key in FIELD_KEYS}


def compute_features(rgb, mask) -> dict[str, float | None]:
    """Compute the eight proxy fields from one image/mask pair.

    Returns a dict in FIELD_KEYS order with floats or None (missing).  A mask
    with no foreground returns all None.  Dimension mismatch raises ValueError;
    the extraction caller records it as an invalid sample (no silent resizing).
    """
    rgb_arr = _as_rgb(rgb)
    fg = _as_mask(mask, rgb_arr.shape[:2])
    if not fg.any():
        return empty_features()

    # Local import keeps prompt/metric unit tests usable without scikit-image.
    from skimage.measure import label, regionprops

    h, w = fg.shape
    area = int(fg.sum())
    area_ratio = area / float(h * w)

    labeled = label(fg, connectivity=2)
    regions = regionprops(labeled)
    perimeter = float(sum(float(r.perimeter) for r in regions))
    circularity = None if perimeter <= 0 else float(4.0 * math.pi * area / (perimeter * perimeter))

    rows, cols = np.nonzero(fg)
    r0, r1 = int(rows.min()), int(rows.max()) + 1
    c0, c1 = int(cols.min()), int(cols.max()) + 1
    bbox_aspect = float((c1 - c0) / (r1 - r0))

    y = _luma(rgb_arr)
    fg_y = y[fg]
    mean_luma = float(fg_y.mean())
    std_luma = float(fg_y.std(ddof=0))

    y_crop = y[r0:r1, c0:c1]
    f_crop = fg[r0:r1, c0:c1]

    def reflection(flip_axis: int) -> float | None:
        y_ref = np.flip(y_crop, axis=flip_axis)
        f_ref = np.flip(f_crop, axis=flip_axis)
        union = f_crop | f_ref
        if not union.any():
            return None
        return float(np.abs(y_crop - y_ref)[union].mean())

    lr_reflection = reflection(1)
    tb_reflection = reflection(0)

    from skimage.color import rgb2lab

    lab = rgb2lab(rgb_arr.astype(np.float32) / 255.0)
    bg = ~fg
    if bg.any():
        mean_fg_lab = lab[fg].mean(axis=0)
        mean_bg_lab = lab[bg].mean(axis=0)
        lab_color_contrast = float(np.linalg.norm(mean_fg_lab - mean_bg_lab))
    else:
        lab_color_contrast = None

    return {
        "area_ratio": float(area_ratio),
        "circularity": circularity,
        "bbox_aspect": float(bbox_aspect),
        "lr_reflection": lr_reflection,
        "tb_reflection": tb_reflection,
        "mean_luma": mean_luma,
        "std_luma": std_luma,
        "lab_color_contrast": lab_color_contrast,
    }


def fit_bins(train_features: Iterable[Mapping[str, float | None]]) -> dict:
    """Fit train-only tertiles for each field.  Returns thresholds and counts."""
    rows = list(train_features)
    thresholds: dict[str, list[float] | None] = {}
    counts: dict[str, int] = {}
    for key in FIELD_KEYS:
        vals = [float(row[key]) for row in rows if row.get(key) is not None]
        counts[key] = len(vals)
        if not vals:
            thresholds[key] = None
        else:
            q1, q2 = np.quantile(np.asarray(vals, dtype=np.float64), [1.0 / 3.0, 2.0 / 3.0], method="linear")
            thresholds[key] = [float(q1), float(q2)]
    return {
        "field_keys": list(FIELD_KEYS),
        "quantile_method": "linear",
        "quantiles": [1.0 / 3.0, 2.0 / 3.0],
        "thresholds": thresholds,
        "fit_n_nonmissing": counts,
        "fit_rows": len(rows),
        "rule": "x<=q1 -> 低; q1<x<=q2 -> 中; x>q2 -> 高; missing -> ?",
    }


def encode_value(value: float | None, threshold: Sequence[float] | None) -> str:
    if value is None or threshold is None:
        return UNKNOWN
    q1, q2 = float(threshold[0]), float(threshold[1])
    if value <= q1:
        return LEVELS[0]
    if value <= q2:
        return LEVELS[1]
    return LEVELS[2]


def encode_row(row: Mapping[str, float | None], bins: Mapping) -> tuple[str, ...]:
    thresholds = bins["thresholds"]
    return tuple(encode_value(row.get(key), thresholds.get(key)) for key in FIELD_KEYS)


def level_counts(coded_rows: Iterable[Sequence[str]]) -> dict:
    counts = {key: {**{level: 0 for level in LEVELS}, UNKNOWN: 0} for key in FIELD_KEYS}
    n = 0
    for codes in coded_rows:
        n += 1
        for key, code in zip(FIELD_KEYS, codes, strict=True):
            counts[key][code] += 1
    return {"n": n, "counts": counts}


def extract_features(
    records: Sequence[Mapping],
    *,
    progress_every: int = 100,
    progress=None,
) -> list[dict]:
    """Extract raw features for records with image_path/mask_path.

    Records are returned with the same order and IDs; raw values are floats or
    None.  No labels are read.  Dimension mismatches are recorded as all-missing
    with an `error` flag rather than silently resized.
    """
    out: list[dict] = []
    for idx, rec in enumerate(records):
        image_path = Path(rec["image_path"])
        mask_path = Path(rec["mask_path"])
        error = None
        try:
            with Image.open(image_path) as im:
                rgb = np.asarray(im.convert("RGB"))
            with Image.open(mask_path) as im:
                mask = np.asarray(im.convert("L"))
            feats = compute_features(rgb, mask)
        except Exception as exc:  # recorded, not hidden
            error = f"{type(exc).__name__}: {exc}"
            feats = empty_features()
        row = {"id": rec["id"], "raw": feats}
        if error is not None:
            row["error"] = error
        out.append(row)
        if progress is not None and (idx + 1) % progress_every == 0:
            progress(idx + 1, len(records))
    return out
