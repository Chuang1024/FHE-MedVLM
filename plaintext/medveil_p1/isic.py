"""ISIC 2016 Task 1 + Task 3 loading, integrity audit and frozen selection.

The Task 3 CSVs are **headerless**: the first line is a data row.  A naive
`csv.DictReader` would silently drop `ISIC_0000000` and `ISIC_0000003`.
Labels are `benign`/`malignant` in Training and `0.0`/`1.0` in Test; the test
mapping 0.0 -> benign, 1.0 -> malignant is the challenge score convention
(asserted against the released class counts).

The public fallback has no patient/subject identifiers.  Splits are therefore
image-level and all bootstrap intervals are exploratory (see stats.py).
"""
from __future__ import annotations

import csv
import io
import random
import re
import zipfile
from pathlib import Path
from typing import Iterable

from PIL import Image

from .config import (
    DEBUG_N,
    DEBUG_STRATA,
    ISIC_PRIMARY_TEST_N,
    ISIC_QUARANTINE_TEST_IDS,
    ISIC_SOURCE_FILES,
    ISIC_SOURCE_SHA256,
    ISIC_TEST_LABEL_COUNTS,
    ISIC_TEST_N,
    ISIC_TRAIN_LABEL_COUNTS,
    ISIC_TRAIN_N,
    SEED_DEBUG,
    SEED_S,
)
from .protocol import (
    derangement,
    ids_hash,
    mapping_from_ids,
    mapping_hash,
    sha256_file,
    sha256_json,
)

IMAGE_RE = re.compile(r"^(ISIC_\d{7})\.jpg$")
MASK_RE = re.compile(r"^(ISIC_\d{7})_Segmentation\.png$")

TRAIN_LABELS = "ISBI2016_ISIC_Part3_Training_GroundTruth.csv"
TEST_LABELS = "ISBI2016_ISIC_Part3_Test_GroundTruth.csv"


# ---------------------------------------------------------------------------
# Source verification / extraction
# ---------------------------------------------------------------------------
def source_paths(data_dir: Path) -> dict[str, Path]:
    data_dir = Path(data_dir)
    return {name: data_dir / name for name in ISIC_SOURCE_FILES}


def verify_sources(data_dir: Path) -> dict[str, str]:
    """Check byte hashes of the six official source files.  Raises on mismatch."""
    out: dict[str, str] = {}
    for name, path in source_paths(data_dir).items():
        if not path.is_file():
            raise FileNotFoundError(f"missing official source file: {path}")
        digest = sha256_file(path)
        expected = ISIC_SOURCE_SHA256[name]
        if digest != expected:
            raise ValueError(f"source hash mismatch for {name}: {digest} != {expected}")
        out[name] = digest
    return out


def _has_complete_extraction(root: Path) -> bool:
    if not root.is_dir():
        return False
    images = list(root.rglob("ISIC_*.jpg"))
    masks = list(root.rglob("ISIC_*_Segmentation.png"))
    return len(images) >= ISIC_TRAIN_N + ISIC_TEST_N and len(masks) >= ISIC_TRAIN_N + ISIC_TEST_N


def extract_sources(data_dir: Path) -> Path:
    """Extract the four official ZIPs to <data_dir>/extracted (idempotent)."""
    data_dir = Path(data_dir)
    root = data_dir / "extracted"
    if _has_complete_extraction(root):
        return root
    root.mkdir(parents=True, exist_ok=True)
    for name in ISIC_SOURCE_FILES:
        if not name.endswith(".zip"):
            continue
        path = data_dir / name
        with zipfile.ZipFile(path) as zf:
            # Official challenge archives only contain relative paths; still
            # reject absolute/traversal members.
            for member in zf.namelist():
                target = (root / member).resolve()
                if not str(target).startswith(str(root.resolve())):
                    raise ValueError(f"unsafe zip member: {member}")
            zf.extractall(root)
    return root


def data_root(data_dir: Path) -> Path:
    data_dir = Path(data_dir)
    extracted = data_dir / "extracted"
    if _has_complete_extraction(extracted):
        return extracted
    # If the user already unpacked the ZIPs directly into data_dir, accept that.
    if _has_complete_extraction(data_dir):
        return data_dir
    root = extract_sources(data_dir)
    if not _has_complete_extraction(root):
        raise RuntimeError("could not obtain 900+379 images and masks from official archives")
    return root


# ---------------------------------------------------------------------------
# Label parsing and file scanning
# ---------------------------------------------------------------------------
def _label_to_int(raw: str) -> int:
    val = raw.strip()
    if val in ("benign", "0", "0.0"):
        return 0
    if val in ("malignant", "1", "1.0"):
        return 1
    raise ValueError(f"unrecognised label value: {raw!r}")


def parse_labels(path: Path, split: str) -> dict[str, int]:
    """Parse a headerless Task 3 CSV.  Returns id -> 0/1 (malignant=1)."""
    rows = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        for lineno, row in enumerate(csv.reader(f), 1):
            if not row or all(not c.strip() for c in row):
                continue
            if len(row) != 2:
                raise ValueError(f"{path}:{lineno}: expected 2 fields, got {len(row)}")
            key, label = row[0].strip(), row[1].strip()
            if key.lower() in ("image", "image_id", "id") or label.lower() in ("label", "malignant", "benign"):
                # A header is not present in the official files; do not silently skip it.
                if key.lower() in ("id", "image", "image_id"):
                    raise ValueError(f"{path}:{lineno}: unexpected header row; official CSVs are headerless")
            if not re.fullmatch(r"ISIC_\d{7}", key):
                raise ValueError(f"{path}:{lineno}: unexpected image id {key!r}")
            rows.append((key, _label_to_int(label)))
    ids = [r[0] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate IDs in {path}")
    labels = dict(rows)
    expected_n = ISIC_TRAIN_N if split == "train" else ISIC_TEST_N
    expected_counts = ISIC_TRAIN_LABEL_COUNTS if split == "train" else ISIC_TEST_LABEL_COUNTS
    if len(labels) != expected_n:
        raise ValueError(f"{split} label count {len(labels)} != {expected_n}")
    counts = {"benign": sum(v == 0 for v in labels.values()), "malignant": sum(v == 1 for v in labels.values())}
    if counts != expected_counts:
        raise ValueError(f"{split} label distribution {counts} != expected {expected_counts}")
    return labels


def scan_files(root: Path) -> tuple[dict[str, Path], dict[str, Path]]:
    images: dict[str, Path] = {}
    masks: dict[str, Path] = {}
    for path in sorted(Path(root).rglob("*")):
        if not path.is_file():
            continue
        m = IMAGE_RE.match(path.name)
        if m:
            key = m.group(1)
            if key in images:
                raise ValueError(f"duplicate image {key}: {images[key]} and {path}")
            images[key] = path
            continue
        m = MASK_RE.match(path.name)
        if m:
            key = m.group(1)
            if key in masks:
                raise ValueError(f"duplicate mask {key}: {masks[key]} and {path}")
            masks[key] = path
    return images, masks


def load_splits(data_dir: Path) -> dict:
    """Return records (paths, labels) for train and test without using labels for selection."""
    data_dir = Path(data_dir)
    root = data_root(data_dir)
    images, masks = scan_files(root)
    train_labels = parse_labels(data_dir / TRAIN_LABELS, "train")
    test_labels = parse_labels(data_dir / TEST_LABELS, "test")
    train_ids = set(train_labels)
    test_ids = set(test_labels)
    if set(images) != set(masks) or set(images) != train_ids | test_ids:
        raise ValueError(
            f"ID join mismatch: images={len(images)} masks={len(masks)} labels={len(train_ids) + len(test_ids)}"
        )
    if train_ids & test_ids:
        raise ValueError(f"train/test ID overlap: {sorted(train_ids & test_ids)[:10]}")
    return {
        "root": root,
        "images": images,
        "masks": masks,
        "train_labels": train_labels,
        "test_labels": test_labels,
        "train_ids": sorted(train_ids),
        "test_ids": sorted(test_ids),
    }


# ---------------------------------------------------------------------------
# Integrity audit + frozen selection
# ---------------------------------------------------------------------------
def _open_image_info(path: Path) -> tuple[tuple[int, int], str, str]:
    with Image.open(path) as im:
        size = im.size
        mode = im.mode
        fmt = im.format or ""
        im.load()
    return size, mode, fmt


def _mask_info(path: Path) -> tuple[tuple[int, int], str, bool, bool]:
    import numpy as np

    with Image.open(path) as im:
        size = im.size
        mode = im.mode
        arr = np.asarray(im.convert("L"))
    nonempty = bool((arr > 127).any())
    binary = bool(set(np.unique(arr).tolist()) <= {0, 255})
    return size, mode, nonempty, binary


def build_manifest(data_dir: Path, *, verbose: bool = True) -> dict:
    """Audit integrity and build the label-independent frozen selection.

    Reads labels only for integrity counts and for the stratified debug draw
    (8 benign / 8 malignant from Training, disclosed).  Test labels never drive
    quarantine, S, thresholds, or prompts.  Quarantine is determined solely by
    exact SHA-256 duplicate image/mask bytes across train/test.
    """
    import numpy as np

    data_dir = Path(data_dir)
    source_hashes = verify_sources(data_dir)
    splits = load_splits(data_dir)
    root = splits["root"]
    images, masks = splits["images"], splits["masks"]
    train_labels, test_labels = splits["train_labels"], splits["test_labels"]
    train_ids, test_ids = splits["train_ids"], splits["test_ids"]

    if verbose:
        print(f"[audit] {len(train_ids)} train / {len(test_ids)} test; hashing and decoding...", flush=True)

    image_hashes: dict[str, str] = {}
    mask_hashes: dict[str, str] = {}
    dim_mismatch: list[str] = []
    empty_masks: list[str] = []
    nonbinary_masks: list[str] = []
    decode_errors: list[str] = []
    image_sizes: dict[str, tuple[int, int]] = {}
    mask_sizes: dict[str, tuple[int, int]] = {}
    for key in train_ids + test_ids:
        try:
            image_hashes[key] = sha256_file(images[key])
            mask_hashes[key] = sha256_file(masks[key])
            isize, _, _ = _open_image_info(images[key])
            msize, mmode, nonempty, binary = _mask_info(masks[key])
            image_sizes[key] = isize
            mask_sizes[key] = msize
        except Exception as exc:
            decode_errors.append(f"{key}: {type(exc).__name__}: {exc}")
            continue
        if isize != msize:
            dim_mismatch.append(f"{key}: image={isize} mask={msize}")
        if not nonempty:
            empty_masks.append(key)
        if not binary or mmode != "L":
            nonbinary_masks.append(f"{key}: mode={mmode}")

    # Duplicate groups (exact raw bytes).
    def groups(hashes: dict[str, str]) -> list[list[str]]:
        by_hash: dict[str, list[str]] = {}
        for k, h in hashes.items():
            by_hash.setdefault(h, []).append(k)
        return [sorted(v) for v in by_hash.values() if len(v) > 1]

    image_groups = groups(image_hashes)
    mask_groups = groups(mask_hashes)
    train_image_hashes = {image_hashes[i] for i in train_ids}
    train_mask_hashes = {mask_hashes[i] for i in train_ids}
    quarantine = sorted(
        i
        for i in test_ids
        if image_hashes.get(i) in train_image_hashes or mask_hashes.get(i) in train_mask_hashes
    )
    if quarantine != sorted(ISIC_QUARANTINE_TEST_IDS):
        raise AssertionError(
            f"hash-based test quarantine {quarantine} != audited expected {sorted(ISIC_QUARANTINE_TEST_IDS)}"
        )

    duplicate_affected_train = sorted(
        {i for g in image_groups + mask_groups for i in g if i in set(train_ids)}
    )
    primary_test_ids = sorted(set(test_ids) - set(quarantine))
    if len(primary_test_ids) != ISIC_PRIMARY_TEST_N:
        raise AssertionError(f"primary test n={len(primary_test_ids)} != {ISIC_PRIMARY_TEST_N}")

    primary_counts = {
        "benign": sum(test_labels[i] == 0 for i in primary_test_ids),
        "malignant": sum(test_labels[i] == 1 for i in primary_test_ids),
    }
    if primary_counts != {"benign": 302, "malignant": 73}:
        raise AssertionError(f"unexpected primary test label counts: {primary_counts}")

    # Debug set: 16 Training images, stratified 8/8, excluding all exact-duplicate
    # affected IDs.  The label use is for stratification only, disclosed in the
    # protocol; no prompt, threshold or mapping uses labels.
    eligible = sorted(set(train_ids) - set(duplicate_affected_train))
    rng = random.Random(SEED_DEBUG)
    debug_ids: list[str] = []
    for cls, want in (("benign", DEBUG_STRATA["benign"]), ("malignant", DEBUG_STRATA["malignant"])):
        pool = [i for i in eligible if train_labels[i] == (0 if cls == "benign" else 1)]
        rng.shuffle(pool)
        if len(pool) < want:
            raise ValueError(f"not enough {cls} training samples for debug")
        debug_ids.extend(pool[:want])
    debug_ids = sorted(debug_ids)
    if len(debug_ids) != DEBUG_N:
        raise AssertionError("debug set size mismatch")
    debug_counts = {
        "benign": sum(train_labels[i] == 0 for i in debug_ids),
        "malignant": sum(train_labels[i] == 1 for i in debug_ids),
    }
    if debug_counts != DEBUG_STRATA:
        raise AssertionError(f"debug strata mismatch: {debug_counts}")

    # Fixed-seed image-level derangements.  No subject IDs exist in ISIC 2016.
    s_perm_test = derangement(len(primary_test_ids), SEED_S)
    s_map_test = mapping_from_ids(primary_test_ids, s_perm_test)
    s_perm_debug = derangement(len(debug_ids), SEED_S)
    s_map_debug = mapping_from_ids(debug_ids, s_perm_debug)

    manifest = {
        "dataset": "ISIC 2016 Task 1 images/masks + Task 3 benign/malignant labels",
        "license": "CC-0 (ISIC 2016 official data page)",
        "source_hashes": source_hashes,
        "data_dir": str(data_dir),
        "data_root": str(root),
        "counts": {
            "official_train": len(train_ids),
            "official_test": len(test_ids),
            "primary_test": len(primary_test_ids),
            "test_quarantined": len(quarantine),
            "debug": len(debug_ids),
            "train_label_counts": ISIC_TRAIN_LABEL_COUNTS,
            "test_label_counts": ISIC_TEST_LABEL_COUNTS,
            "primary_test_label_counts": primary_counts,
            "debug_label_counts": debug_counts,
        },
        "joins": {
            "images": len(images),
            "masks": len(masks),
            "labels": len(train_labels) + len(test_labels),
            "train_test_id_overlap": len(set(train_ids) & set(test_ids)),
            "missing_labels": 0,
            "missing_images": 0,
            "missing_masks": 0,
            "dimension_mismatches": dim_mismatch,
            "empty_masks": empty_masks,
            "nonbinary_masks": nonbinary_masks,
            "decode_errors": decode_errors,
        },
        "duplicates": {
            "image_groups": image_groups,
            "mask_groups": mask_groups,
            "quarantine_test_ids": quarantine,
            "duplicate_affected_train_ids": duplicate_affected_train,
            "quarantine_rule": "test image SHA-256 in training image hashes OR test mask SHA-256 in training mask hashes; label-independent",
        },
        "ids": {
            "train_sha256": ids_hash(train_ids),
            "test_sha256": ids_hash(test_ids),
            "primary_test_sha256": ids_hash(primary_test_ids),
            "debug_sha256": ids_hash(debug_ids),
            "quarantined_test_sha256": ids_hash(quarantine),
        },
        "train_ids": train_ids,
        "test_ids": test_ids,
        "test_primary_ids": primary_test_ids,
        "debug_ids": debug_ids,
        "s_mapping_test": s_map_test,
        "s_mapping_debug": s_map_debug,
        "s": {
            "seed": SEED_S,
            "unit": "image (no subject IDs in ISIC 2016)",
            "direction": "S_i uses the C row of source_of[i]",
            "test_mapping_sha256": mapping_hash(s_map_test),
            "debug_mapping_sha256": mapping_hash(s_map_debug),
            "no_fixed_points": True,
            "bijection": True,
        },
        "source_selection": {
            "quarantine_ids": quarantine,
            "notes": "4 test IDs excluded from all conditions (3 cross-split image duplicates + 1 cross-split mask duplicate); same-sample guarantee preserved.",
        },
    }
    if dim_mismatch or empty_masks or nonbinary_masks or decode_errors:
        raise ValueError(
            f"data integrity issues: dim={len(dim_mismatch)} empty={len(empty_masks)} "
            f"nonbinary={len(nonbinary_masks)} decode={len(decode_errors)}"
        )
    return manifest


def records_for_ids(splits: dict, ids: Iterable[str]) -> list[dict]:
    return [
        {"id": i, "image_path": str(splits["images"][i]), "mask_path": str(splits["masks"][i])}
        for i in ids
    ]
