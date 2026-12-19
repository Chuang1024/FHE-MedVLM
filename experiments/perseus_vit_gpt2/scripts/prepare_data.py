#!/usr/bin/env python3
"""Freeze the 32/8/8 MedVeil-I2T image sets and download them to the private work dir.

Selection is deterministic: each content pool is sorted by source id/filename and shuffled
with a fixed seed; slots then take candidates in order (calibration first, then validation,
then test).  Sources (both reachable from the server through hf-mirror.com):

* ``LibreYOLO/coco-val2017-mini500`` (HF dataset, revision 6c5d8d10..., CC-BY-4.0): a
  deterministic 500-image slice of COCO val2017 with the official instance annotations.
  Content is verified from COCO instance categories (dog/cat/car/airplane/train/food) and
  the per-image Flickr license is copied from the COCO annotations.
* ``rumenguin/places365-val`` (HF dataset, revision 9cbdeadc..., MIT per dataset card):
  Places365 validation images, 100 per scene class, content verified from the class
  directory (beach/mountain/house/apartment_building-outdoor/office_building and indoor
  rooms).  Upstream Places365 images come from Flickr and are offered for non-commercial
  research/educational use; they are used here only as private research inputs.

Images land under ``$VITGPT2_DATA_ROOT`` (default
``/root/autodl-tmp/medveil-vitgpt2/datasets/vitgpt2``) as
``{calibration,validation,test}/<id>.jpg`` plus ``manifest.json`` and ``sources/``.
A sanitized copy of the manifest is written into the repo at
``experiments/perseus_vit_gpt2/data/manifest.json``; images are never committed.

Usage (from the repo root or anywhere):
    python experiments/perseus_vit_gpt2/scripts/prepare_data.py            # prepare + freeze
    python experiments/perseus_vit_gpt2/scripts/prepare_data.py --check    # verify bytes/sha
    python experiments/perseus_vit_gpt2/scripts/prepare_data.py --dry-run  # selection only
    python experiments/perseus_vit_gpt2/scripts/prepare_data.py --contact-sheet /tmp/sheet.png
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent.parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

import data as D  # noqa: E402

SCHEMA = "medveil-vitgpt2-images/v1"
FROZEN_AT = "2026-12-19"
SEED_PREFIX = "medveil-vitgpt2-images/v1/"

MIRROR = "https://hf-mirror.com/datasets"

COCO = "coco-val2017-mini500"
COCO_REPO = "LibreYOLO/coco-val2017-mini500"
COCO_REV = "6c5d8d10dab92cf6f2cd476e1d5509ab5786cb88"
COCO_BASE = f"{MIRROR}/{COCO_REPO}/resolve/{COCO_REV}"
COCO_ANN_FILE = "annotations/instances_val2017_mini500.json"
COCO_ANN_SHA = "31c8e48b3e0bc957da945ad43697f8d519d7aaeb5971cef19e4cfaa4a8423a56"
COCO_MANIFEST_SHA = "74bea76eee276928bb1fb2f3b30e6a6e2760124a1de4931727b50080ccf81951"

PLACES = "places365-val"
PLACES_REPO = "rumenguin/places365-val"
PLACES_REV = "9cbdeadc785f7fe6ef39ba79e40d71a05d3a0db7"
PLACES_BASE = f"{MIRROR}/{PLACES_REPO}/resolve/{PLACES_REV}"
PLACES_API = f"https://hf-mirror.com/api/datasets/{PLACES_REPO}/tree/main/images"
PLACES_CLASSES = (
    "house", "apartment_building-outdoor", "office_building",
    "mountain", "beach",
    "living_room", "kitchen", "restaurant", "bedroom",
)

# COCO instance categories used to verify content; a "clean" image has its target category
# and none of the other target categories.
COCO_FOODS = ("pizza", "sandwich", "cake", "donut", "hot dog")
COCO_TARGET_CATS = ("dog", "cat", "car", "airplane", "train", "pizza", "sandwich", "cake", "donut", "hot dog")
# Quality rule: the target category's annotated boxes cover at least this fraction of the image,
# so a "dog" image is not a motorcycle photo with a tiny dog in the background.
MIN_TARGET_AREA_FRAC = 0.04

# Visual-review rejects from the candidate montages (weak or misleading content).  Keyed by
# ``<source>:<source_path>``; applied before the seeded shuffle, so selection stays deterministic.
VISUAL_REJECTS = {
    # COCO "train" candidates: a horse-drawn carriage street scene, no recognisable train
    "coco-val2017-mini500:images/val2017/000000016228.jpg": "horse carriage scene, train not recognisable",
    # COCO "cat" candidates: extreme close-up of fur; a cat on a fridge seen from below
    "coco-val2017-mini500:images/val2017/000000014831.jpg": "extreme close-up of fur, cat not recognisable",
    "coco-val2017-mini500:images/val2017/000000014007.jpg": "cat barely visible on top of a refrigerator",
    # COCO "car" candidates: orange dominates; street scene with rickshaw/bus; baseball game;
    # bus rear; street vendor; fire hydrant
    "coco-val2017-mini500:images/val2017/000000050679.jpg": "orange in foreground dominates, cars tiny",
    "coco-val2017-mini500:images/val2017/000000033854.jpg": "street scene with rickshaw and bus, car not clear",
    "coco-val2017-mini500:images/val2017/000000054593.jpg": "baseball game, cars only in background",
    "coco-val2017-mini500:images/val2017/000000017207.jpg": "rear of a bus, car not clear",
    "coco-val2017-mini500:images/val2017/000000040083.jpg": "street vendor cart, car not clear",
    "coco-val2017-mini500:images/val2017/000000026926.jpg": "fire hydrant dominates, car in background",
    # COCO "donut" candidate: bakery display case, donut not identifiable
    "coco-val2017-mini500:images/val2017/000000034417.jpg": "bakery display case, donut not identifiable",
    # COCO "hot dog" candidates: person holding a tray / person eating, hot dog not prominent
    "coco-val2017-mini500:images/val2017/000000024567.jpg": "person holding a tray, hot dogs not prominent",
    "coco-val2017-mini500:images/val2017/000000020992.jpg": "person eating, hot dog partly hidden",
    # COCO "pizza" candidate: person eating in a hood, pizza not prominent
    "coco-val2017-mini500:images/val2017/000000019402.jpg": "person in a hood eating, pizza not prominent",
    # Places365-val "mountain" candidates that are not recognisably mountains
    "places365-val:images/mountain/Places365_val_00026812.jpg": "golf course, mountain not visible",
    "places365-val:images/mountain/Places365_val_00030604.jpg": "forest stream, mountain not visible",
    # Places365-val "beach" candidates: harbour / sky-only / rocky shore
    "places365-val:images/beach/Places365_val_00030712.jpg": "harbour with lighthouse, no beach",
    "places365-val:images/beach/Places365_val_00027201.jpg": "sunset sky over sea, beach not visible",
    "places365-val:images/beach/Places365_val_00000331.jpg": "rocky shore, beach not visible",
    # Places365-val "restaurant" candidates: night market crowd, no restaurant
    "places365-val:images/restaurant/Places365_val_00007535.jpg": "night market crowd, no restaurant interior",
}

# (split, content_tag, source, pool, content_subtag)
SLOTS: list[tuple[str, str, str, str, str]] = [
    # ── calibration: 32 ───────────────────────────────────────────────────────────────────
    ("calibration", "dog", "coco", "dog", "dog"),
    ("calibration", "dog", "coco", "dog", "dog"),
    ("calibration", "dog", "coco", "dog", "dog"),
    ("calibration", "dog", "coco", "dog", "dog"),
    ("calibration", "cat", "coco", "cat", "cat"),
    ("calibration", "cat", "coco", "cat", "cat"),
    ("calibration", "cat", "coco", "cat", "cat"),
    ("calibration", "cat", "coco", "cat", "cat"),
    ("calibration", "car", "coco", "car", "car"),
    ("calibration", "car", "coco", "car", "car"),
    ("calibration", "car", "coco", "car", "car"),
    ("calibration", "car", "coco", "car", "car"),
    ("calibration", "airplane", "coco", "airplane", "airplane"),
    ("calibration", "airplane", "coco", "airplane", "airplane"),
    ("calibration", "airplane", "coco", "airplane", "airplane"),
    ("calibration", "train", "coco", "train", "train"),
    ("calibration", "train", "coco", "train", "train"),
    ("calibration", "train", "coco", "train", "train"),
    ("calibration", "food", "coco", "pizza", "pizza"),
    ("calibration", "food", "coco", "sandwich", "sandwich"),
    ("calibration", "food", "coco", "cake", "cake"),
    ("calibration", "food", "coco", "donut", "donut"),
    ("calibration", "building", "places", "house", "house"),
    ("calibration", "building", "places", "apartment_building-outdoor", "apartment_building-outdoor"),
    ("calibration", "building", "places", "office_building", "office_building"),
    ("calibration", "mountain", "places", "mountain", "mountain"),
    ("calibration", "mountain", "places", "mountain", "mountain"),
    ("calibration", "mountain", "places", "mountain", "mountain"),
    ("calibration", "beach", "places", "beach", "beach"),
    ("calibration", "beach", "places", "beach", "beach"),
    ("calibration", "indoor", "places", "living_room", "living_room"),
    ("calibration", "indoor", "places", "kitchen", "kitchen"),
    # ── validation: 8 ─────────────────────────────────────────────────────────────────────
    ("validation", "dog", "coco", "dog", "dog"),
    ("validation", "cat", "coco", "cat", "cat"),
    ("validation", "airplane", "coco", "airplane", "airplane"),
    ("validation", "food", "coco", "hot dog", "hot dog"),
    ("validation", "building", "places", "apartment_building-outdoor", "apartment_building-outdoor"),
    ("validation", "mountain", "places", "mountain", "mountain"),
    ("validation", "beach", "places", "beach", "beach"),
    ("validation", "indoor", "places", "restaurant", "restaurant"),
    # ── test: 8 ───────────────────────────────────────────────────────────────────────────
    ("test", "dog", "coco", "dog", "dog"),
    ("test", "cat", "coco", "cat", "cat"),
    ("test", "car", "coco", "car", "car"),
    ("test", "train", "coco", "train", "train"),
    ("test", "food", "coco", "pizza", "pizza"),
    ("test", "building", "places", "house", "house"),
    ("test", "beach", "places", "beach", "beach"),
    ("test", "indoor", "places", "bedroom", "bedroom"),
]


# ── small utilities ───────────────────────────────────────────────────────────────────────

def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def http_get(url: str, *, retries: int = 5, timeout: int = 60) -> bytes:
    last = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={
                "User-Agent": "MedVeil-I2T-research/1.0 (private research dataset freeze)"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:  # noqa: PERF203
            last = e
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"download failed after {retries} tries: {url}: {last}")


def download_to(url: str, dest: Path, expected_sha: str | None = None) -> bytes:
    dest.parent.mkdir(parents=True, exist_ok=True)
    data = http_get(url)
    if expected_sha is not None and sha256_bytes(data) != expected_sha:
        raise RuntimeError(f"sha256 mismatch for {url}: got {sha256_bytes(data)} expected {expected_sha}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.write_bytes(data)
    tmp.replace(dest)
    return data


def jpeg_dimensions(path: Path) -> tuple[int, int]:
    """(width, height) from the JPEG SOF marker; no third-party dependency."""
    with open(path, "rb") as f:
        if f.read(2) != b"\xff\xd8":
            raise ValueError(f"not a JPEG: {path}")
        while True:
            b = f.read(1)
            if not b:
                raise ValueError(f"no SOF marker: {path}")
            if b != b"\xff":
                continue
            marker = f.read(1)
            while marker == b"\xff":
                marker = f.read(1)
            if not marker:
                raise ValueError(f"truncated JPEG: {path}")
            m = marker[0]
            if m in (0xD8, 0xD9) or 0xD0 <= m <= 0xD7:
                continue
            seg = f.read(2)
            if len(seg) < 2:
                raise ValueError(f"truncated JPEG segment: {path}")
            n = int.from_bytes(seg, "big")
            if m in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
                body = f.read(5)
                h = int.from_bytes(body[1:3], "big")
                w = int.from_bytes(body[3:5], "big")
                return w, h
            f.seek(n - 2, 1)


# ── source snapshots ──────────────────────────────────────────────────────────────────────

def ensure_coco_annotations(root: Path) -> dict:
    src = root / "sources"
    src.mkdir(parents=True, exist_ok=True)
    ann = src / "coco_instances_val2017_mini500.json"
    if not ann.exists():
        print(f"[sources] downloading {COCO_ANN_FILE}", flush=True)
        download_to(f"{COCO_BASE}/{COCO_ANN_FILE}", ann, expected_sha=COCO_ANN_SHA)
    got = sha256_file(ann)
    if got != COCO_ANN_SHA:
        raise RuntimeError(f"COCO annotation snapshot sha mismatch: {got}")
    return json.loads(ann.read_text(encoding="utf-8"))


def ensure_places_listing(root: Path) -> dict[str, list[str]]:
    """Snapshot of the Places365-val class directories used by the slots."""
    src = root / "sources"
    src.mkdir(parents=True, exist_ok=True)
    listing_path = src / "places365_val_listing.json"
    listing = json.loads(listing_path.read_text(encoding="utf-8")) if listing_path.exists() else {}
    changed = False
    for cls in PLACES_CLASSES:
        if cls in listing:
            continue
        print(f"[sources] listing Places365-val class {cls}", flush=True)
        raw = json.loads(http_get(f"{PLACES_API}/{cls}").decode("utf-8"))
        files = sorted(Path(x["path"]).name for x in raw if x.get("type") == "file")
        if not files:
            raise RuntimeError(f"Places365-val class {cls!r} has no files")
        listing[cls] = files
        changed = True
    if changed:
        listing_path.write_text(json.dumps({
            "repo": PLACES_REPO, "revision": PLACES_REV, "api": PLACES_API,
            "classes": {k: listing[k] for k in sorted(listing)},
        }, indent=1) + "\n", encoding="utf-8")
    return {k: listing[k] for k in PLACES_CLASSES}


# ── selection ─────────────────────────────────────────────────────────────────────────────

def coco_candidates(coco: dict, target: str) -> dict[int, dict]:
    """Clean COCO images for one target category (the target plus no other target category)."""
    cats = {c["id"]: c["name"] for c in coco["categories"]}
    by_img: dict[int, set[str]] = {}
    annots: dict[int, list[dict]] = {}
    for a in coco["annotations"]:
        name = cats[a["category_id"]]
        by_img.setdefault(a["image_id"], set()).add(name)
        if name == target:
            annots.setdefault(a["image_id"], []).append(a)
    out: dict[int, dict] = {}
    for im in coco["images"]:
        names = by_img.get(im["id"], set())
        if target not in names:
            continue
        if names & (set(COCO_TARGET_CATS) - {target}):
            continue
        area_frac = sum(float(a["bbox"][2]) * float(a["bbox"][3]) for a in annots[im["id"]]) \
            / (float(im["width"]) * float(im["height"]))
        if area_frac < MIN_TARGET_AREA_FRAC:
            continue
        out[im["id"]] = {"image": im, "categories": sorted(names), "annots": annots[im["id"]],
                         "target_area_frac": area_frac}
    return out


def select(ann: dict, places: dict[str, list[str]]) -> list[dict]:
    """Deterministic slot assignment.  Returns records without bytes/sha256 (filled on download)."""
    rng: dict[str, random.Random] = {}

    def shuffled(pool: str, items: list) -> list:
        if pool not in rng:
            rng[pool] = random.Random(SEED_PREFIX + pool)
        items = list(items)
        rng[pool].shuffle(items)
        return items

    coco_pools: dict[str, dict[int, dict]] = {}
    places_pools: dict[str, list[str]] = {}
    cursors: dict[str, int] = {}
    used: set[str] = set()
    licenses = {lic["id"]: {"id": lic["id"], "name": lic["name"], "url": lic["url"]}
                for lic in ann["licenses"]}
    out: list[dict] = []

    for split, tag, source, pool, subtag in SLOTS:
        key = f"{source}:{pool}"
        if key not in cursors:
            cursors[key] = 0
        if source == "coco":
            if pool not in coco_pools:
                cand = coco_candidates(ann, pool)
                coco_pools[pool] = shuffled(pool, [cand[iid] for iid in sorted(cand)])
            cands = coco_pools[pool]
            cand = None
            while cursors[key] < len(cands):
                c = cands[cursors[key]]
                cursors[key] += 1
                src_path = f"images/val2017/{c['image']['file_name']}"
                if f"{COCO}:{src_path}" in VISUAL_REJECTS:
                    continue
                cand = c
                break
            if cand is None:
                raise RuntimeError(f"COCO pool {pool!r} exhausted ({len(cands)} candidates)")
            iid = cand["image"]["id"]
            im = cand["image"]
            image_id = f"coco_{tag}_{iid:012d}"
            if image_id in used:
                raise RuntimeError(f"duplicate {image_id}")
            used.add(image_id)
            bboxes = [[round(float(v), 2) for v in a["bbox"]] for a in cand["annots"]]
            rec = {
                "id": image_id,
                "split": split,
                "content_tag": tag,
                "content_subtag": subtag,
                "source": COCO,
                "source_path": f"images/val2017/{im['file_name']}",
                "path": f"{split}/{image_id}.jpg",
                "url": f"{COCO_BASE}/images/val2017/{im['file_name']}",
                "original_url": im.get("coco_url"),
                "flickr_url": im.get("flickr_url"),
                "width": int(im["width"]),
                "height": int(im["height"]),
                "license": licenses.get(int(im.get("license", -1)),
                                       {"id": im.get("license"), "name": "unknown", "url": None}),
                "evidence": {
                    "source_annotation": f"COCO val2017 {COCO_ANN_FILE} (sha256 {COCO_ANN_SHA})",
                    "coco_categories": cand["categories"],
                    "target_category": pool,
                    "target_bboxes_xywh": bboxes,
                    "target_area_frac": round(cand["target_area_frac"], 4),
                },
            }
        else:
            if pool not in places_pools:
                places_pools[pool] = shuffled(pool, sorted(places[pool]))
            files = places_pools[pool]
            fname = None
            while cursors[key] < len(files):
                f = files[cursors[key]]
                cursors[key] += 1
                if f"{PLACES}:images/{pool}/{f}" in VISUAL_REJECTS:
                    continue
                fname = f
                break
            if fname is None:
                raise RuntimeError(f"Places365 class {pool!r} exhausted ({len(files)} files)")
            stem = fname[:-4] if fname.lower().endswith(".jpg") else fname
            image_id = f"places_{tag}_{pool}_{stem}"
            if image_id in used:
                raise RuntimeError(f"duplicate {image_id}")
            used.add(image_id)
            rec = {
                "id": image_id,
                "split": split,
                "content_tag": tag,
                "content_subtag": subtag,
                "source": PLACES,
                "source_path": f"images/{pool}/{fname}",
                "path": f"{split}/{image_id}.jpg",
                "url": f"{PLACES_BASE}/images/{pool}/{fname}",
                "original_url": None,
                "width": None,
                "height": None,
                "license": {
                    "name": "HF dataset card: mit; upstream Places365: non-commercial research and educational use",
                    "url": "https://huggingface.co/datasets/rumenguin/places365-val",
                },
                "evidence": {
                    "source_annotation": "Places365 validation class directory",
                    "places_class": pool,
                    "note": "Upstream Places365 (Zhou et al., 2017) val image; original Flickr photographer retains rights.",
                },
            }
        out.append(rec)
    return out


# ── download / manifest ───────────────────────────────────────────────────────────────────

def source_meta(root: Path) -> dict:
    src = root / "sources"
    coco_ann = src / "coco_instances_val2017_mini500.json"
    places_list = src / "places365_val_listing.json"
    return {
        COCO: {
            "repo": COCO_REPO,
            "revision": COCO_REV,
            "hf_url": f"https://huggingface.co/datasets/{COCO_REPO}",
            "mirror_url": f"https://hf-mirror.com/datasets/{COCO_REPO}",
            "declared_license": "cc-by-4.0",
            "origin": "COCO val2017 (Lin et al., ECCV 2014); annotations CC BY 4.0, each image keeps its Flickr license (recorded per image)",
            "image_root": "images/val2017",
            "annotations_file": COCO_ANN_FILE,
            "annotations_sha256": COCO_ANN_SHA,
            "manifest_sha256": COCO_MANIFEST_SHA,
        },
        PLACES: {
            "repo": PLACES_REPO,
            "revision": PLACES_REV,
            "hf_url": f"https://huggingface.co/datasets/{PLACES_REPO}",
            "mirror_url": f"https://hf-mirror.com/datasets/{PLACES_REPO}",
            "declared_license": "mit (HF dataset card); upstream Places365 terms: non-commercial research/educational use",
            "origin": "Places365 validation set (Zhou et al., TPAMI 2017), 256x256 JPEG, 100 images per class; re-hosted on the HF Hub",
            "image_root": "images",
            "listing_sha256": sha256_file(places_list) if places_list.exists() else None,
            "class_dirs": list(PLACES_CLASSES),
        },
    }


def build_manifest(records: list[dict], root: Path) -> dict:
    splits = {s: [r["id"] for r in records if r["split"] == s] for s in D.SPLITS}
    tags: dict[str, int] = {}
    for r in records:
        tags[r["content_tag"]] = tags.get(r["content_tag"], 0) + 1
    return {
        "schema": SCHEMA,
        "frozen_at": FROZEN_AT,
        "description": "Frozen 32 calibration / 8 validation / 8 test natural images for MedVeil-I2T reference and calibration.",
        "selection": {
            "method": "per-pool sorted candidates shuffled with random.Random(SEED_PREFIX + pool); slots assigned in frozen order",
            "seed_prefix": SEED_PREFIX,
            "clean_coco_rule": "target COCO category present, no other target category present, target boxes cover >= "
                               f"{MIN_TARGET_AREA_FRAC:.0%} of the image",
            "visual_review_rejects": VISUAL_REJECTS,
            "visual_review_note": "candidate pools were reviewed as contact sheets; weak/misleading images were rejected before the seeded shuffle (rejections and reasons recorded above)",
        },
        "counts": {s: len(v) for s, v in splits.items()},
        "content_tags": {t: tags[t] for t in D.CONTENT_TAGS if t in tags},
        "splits": splits,
        "sources": source_meta(root),
        "images": records,
    }


def prepare(root: Path, repo_manifest: Path | None, dry_run: bool) -> dict:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    ann = ensure_coco_annotations(root)
    places = ensure_places_listing(root)
    recs = select(ann, places)
    print(f"[select] {len(recs)} images: " + ", ".join(
        f"{s}={sum(1 for r in recs if r['split'] == s)}" for s in D.SPLITS), flush=True)

    old_sha: dict[str, str] = {}
    old_manifest = root / "manifest.json"
    if old_manifest.exists():
        try:
            old = json.loads(old_manifest.read_text(encoding="utf-8"))
            old_sha = {r["id"]: r["sha256"] for r in old.get("images", []) if r.get("sha256")}
        except (ValueError, KeyError):
            old_sha = {}

    if not dry_run:
        for i, r in enumerate(recs, 1):
            dest = root / r["path"]
            data = None
            if dest.exists() and r["id"] in old_sha:
                cand = dest.read_bytes()
                if sha256_bytes(cand) == old_sha[r["id"]]:
                    data = cand
            if data is None:
                data = download_to(r["url"], dest)
            r["bytes"] = len(data)
            r["sha256"] = sha256_bytes(data)
            w, h = jpeg_dimensions(dest)
            if r["source"] == COCO and (w, h) != (r["width"], r["height"]):
                raise RuntimeError(f"dimension mismatch for {r['id']}: got {(w, h)} expected {(r['width'], r['height'])}")
            r["width"], r["height"] = w, h
            if i % 8 == 0 or i == len(recs):
                print(f"[download] {i}/{len(recs)} {r['id']} {len(data)}B {w}x{h}", flush=True)

    manifest = build_manifest(recs, root)
    if not dry_run:
        # remove files in the split directories that are not part of that split in the frozen manifest
        keep = {s: {r["id"] + ".jpg" for r in recs if r["split"] == s} for s in D.SPLITS}
        for s in D.SPLITS:
            d = root / s
            if not d.is_dir():
                continue
            for p in sorted(d.iterdir()):
                if p.is_file() and p.name not in keep[s]:
                    p.unlink()
                    print(f"[clean] removed stale {s}/{p.name}", flush=True)
        (root / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
        print(f"[freeze] wrote {root / 'manifest.json'}", flush=True)
        if repo_manifest is not None:
            repo_manifest.parent.mkdir(parents=True, exist_ok=True)
            repo_manifest.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
            print(f"[freeze] wrote {repo_manifest}", flush=True)
    return manifest


def contact_sheet(manifest: dict, root: Path, out: Path, cols: int = 8, cell: int = 176) -> None:
    """Optional review grid (not part of the frozen data): one row per split, tag labelled."""
    from PIL import Image, ImageDraw
    recs = manifest["images"]
    rows = len(D.SPLITS)
    per_row = max(1, -(-len(recs) // rows))
    cols = cols if cols else per_row
    rows = -(-len(recs) // cols)
    pad, label_h = 6, 18
    W = cols * (cell + pad) + pad
    H = rows * (cell + label_h + pad) + pad
    sheet = Image.new("RGB", (W, H), (245, 245, 245))
    dr = ImageDraw.Draw(sheet)
    for i, r in enumerate(recs):
        x = pad + (i % cols) * (cell + pad)
        y = pad + (i // cols) * (cell + label_h + pad)
        im = Image.open(root / r["path"]).convert("RGB")
        im.thumbnail((cell, cell))
        sheet.paste(im, (x + (cell - im.width) // 2, y + (cell - im.height) // 2))
        dr.text((x + 2, y + cell + 3), f"{r['id'][:30]} [{r['split'][:3]}]", fill=(0, 0, 0))
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    print(f"[sheet] {out} ({W}x{H})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(D.data_root()), help="private data root (default $VITGPT2_DATA_ROOT)")
    ap.add_argument("--repo-manifest", default=str(D.REPO_MANIFEST),
                    help="where to write the sanitized repo copy of the manifest")
    ap.add_argument("--dry-run", action="store_true", help="select only; no image downloads, no manifest write")
    ap.add_argument("--check", action="store_true", help="verify existing images against the manifest and exit")
    ap.add_argument("--contact-sheet", default=None, help="write a labelled review grid PNG")
    args = ap.parse_args()
    root = Path(args.root)

    if args.check:
        m = D.load_manifest(root / "manifest.json")
        errs = D.verify(root=root, manifest=m)
        print(f"[check] {len(m['images'])} records, {len(errs)} errors")
        for e in errs[:20]:
            print("  ", e)
        sys.exit(1 if errs else 0)

    manifest = prepare(root, Path(args.repo_manifest) if args.repo_manifest else None, args.dry_run)
    if args.dry_run:
        for r in manifest["images"]:
            print(f"{r['split']:12s} {r['content_tag']:9s} {r['content_subtag']:28s} {r['id']}")
        sys.exit(0)
    if args.contact_sheet:
        contact_sheet(manifest, root, Path(args.contact_sheet))


if __name__ == "__main__":
    main()
