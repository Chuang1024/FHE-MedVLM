"""Frozen image sets for MedVeil-I2T (nlpconnect/vit-gpt2-image-captioning).

The 32 calibration / 8 validation / 8 test natural images are frozen in
``data/manifest.json`` (sanitized, committed) and mirrored with the actual image files
under ``$VITGPT2_DATA_ROOT`` (default ``/root/autodl-tmp/medveil-vitgpt2/datasets/vitgpt2``,
private, never committed).

Every image record carries: stable id, split, content tag (dog/cat/car/airplane/train/
food/building/mountain/beach/indoor), source dataset + pinned revision, hf-mirror URL,
per-image license, content evidence from the source annotations, byte size and sha256.

This module only reads public metadata and local image files; it never touches secrets.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

WORK_DEFAULT = "/root/autodl-tmp/medveil-vitgpt2"
DATA_ROOT_DEFAULT = os.path.join(WORK_DEFAULT, "datasets", "vitgpt2")

SPLITS = ("calibration", "validation", "test")
SPLIT_COUNTS = {"calibration": 32, "validation": 8, "test": 8}
CONTENT_TAGS = ("dog", "cat", "car", "airplane", "train", "food",
                "building", "mountain", "beach", "indoor")

_REPO_DIR = Path(__file__).resolve().parent
REPO_MANIFEST = _REPO_DIR / "data" / "manifest.json"


def data_root(root: str | os.PathLike | None = None) -> Path:
    """Directory holding the actual image files (private, on the server)."""
    if root is not None:
        return Path(root)
    return Path(os.environ.get("VITGPT2_DATA_ROOT", DATA_ROOT_DEFAULT))


def manifest_path(path: str | os.PathLike | None = None) -> Path:
    """Manifest resolution: explicit path, then $WORK/datasets/vitgpt2/manifest.json,
    then the sanitized copy committed in the repository."""
    if path is not None:
        return Path(path)
    env = os.environ.get("VITGPT2_MANIFEST")
    if env:
        return Path(env)
    served = data_root() / "manifest.json"
    if served.exists():
        return served
    return REPO_MANIFEST


def load_manifest(path: str | os.PathLike | None = None) -> dict:
    """Load the frozen manifest (JSON)."""
    p = manifest_path(path)
    with open(p, "r", encoding="utf-8") as f:
        m = json.load(f)
    if "images" not in m or "splits" not in m:
        raise ValueError(f"not a MedVeil-I2T image manifest: {p}")
    return m


def records(split: str | None = None, manifest: dict | None = None) -> list[dict]:
    """Image records in frozen order, optionally filtered to one split."""
    m = manifest if manifest is not None else load_manifest()
    recs = m["images"]
    if split is None:
        return list(recs)
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; expected one of {SPLITS}")
    by_id = {r["id"]: r for r in recs}
    out = [by_id[i] for i in m["splits"][split]]
    return out


def split_ids(split: str, manifest: dict | None = None) -> list[str]:
    m = manifest if manifest is not None else load_manifest()
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; expected one of {SPLITS}")
    return list(m["splits"][split])


def record(image_id: str, manifest: dict | None = None) -> dict:
    m = manifest if manifest is not None else load_manifest()
    for r in m["images"]:
        if r["id"] == image_id:
            return r
    raise KeyError(image_id)


def image_path(rec_or_id: str | dict, root: str | os.PathLike | None = None,
               manifest: dict | None = None) -> Path:
    """Absolute path of a frozen image: ``data_root()/record["path"]``."""
    rec = rec_or_id if isinstance(rec_or_id, dict) else record(rec_or_id, manifest)
    return data_root(root) / rec["path"]


def iter_split(split: str, root: str | os.PathLike | None = None,
               manifest: dict | None = None):
    """Yield ``(record, path)`` for one split in frozen order."""
    m = manifest if manifest is not None else load_manifest()
    for r in records(split, m):
        yield r, data_root(root) / r["path"]


def sha256_file(path: str | os.PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(root: str | os.PathLike | None = None, split: str | None = None,
           manifest: dict | None = None) -> list[str]:
    """Check presence, byte size and sha256 of the frozen images. Returns error strings."""
    m = manifest if manifest is not None else load_manifest()
    root = data_root(root)
    errors: list[str] = []
    recs = m["images"] if split is None else records(split, m)
    for r in recs:
        p = root / r["path"]
        if not p.exists():
            errors.append(f"missing: {r['id']} ({p})")
            continue
        size = p.stat().st_size
        if size != r["bytes"]:
            errors.append(f"size mismatch: {r['id']} got {size} expected {r['bytes']}")
            continue
        digest = sha256_file(p)
        if digest != r["sha256"]:
            errors.append(f"sha256 mismatch: {r['id']} got {digest} expected {r['sha256']}")
    return errors


def summary(manifest: dict | None = None) -> dict:
    """Small sanitized summary: counts per split / content tag / source."""
    m = manifest if manifest is not None else load_manifest()
    by_split: dict[str, int] = {}
    by_tag: dict[str, int] = {}
    by_source: dict[str, int] = {}
    for r in m["images"]:
        by_split[r["split"]] = by_split.get(r["split"], 0) + 1
        by_tag[r["content_tag"]] = by_tag.get(r["content_tag"], 0) + 1
        by_source[r["source"]] = by_source.get(r["source"], 0) + 1
    return {
        "schema": m.get("schema"),
        "frozen_at": m.get("frozen_at"),
        "total": len(m["images"]),
        "splits": by_split,
        "content_tags": by_tag,
        "sources": by_source,
    }
