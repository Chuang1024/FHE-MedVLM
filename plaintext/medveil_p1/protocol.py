"""Deterministic protocol helpers: hashes, derangements, freeze/report I/O."""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Iterable, Mapping, Sequence


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def canonical_json(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha256_json(obj) -> str:
    return sha256_text(canonical_json(obj))


def derangement(n: int, seed: int, groups: Sequence | None = None, max_attempts: int = 1_000_000) -> list[int]:
    """Return a permutation with no fixed points (and no same-group mappings).

    Uses Python's Mersenne Twister `random.Random(seed)` and rejection sampling.
    `groups[i]` optionally gives a subject/group key; mappings within the same
    group are rejected.  The returned list maps destination index i to source
    index perm[i] (i.e. S_i uses C[perm[i]]).
    """
    rng = random.Random(seed)
    perm = list(range(n))
    for _ in range(max_attempts):
        rng.shuffle(perm)
        ok = True
        for i, j in enumerate(perm):
            if j == i:
                ok = False
                break
            if groups is not None and groups[i] == groups[j]:
                ok = False
                break
        if ok:
            return perm
    raise RuntimeError(f"could not find constrained derangement for n={n}, seed={seed}")


def mapping_from_ids(ids: Sequence[str], perm: Sequence[int]) -> dict[str, str]:
    """Map destination sample id -> source sample id (bijection, no fixed points)."""
    if sorted(perm) != list(range(len(ids))):
        raise ValueError("not a bijection")
    out = {}
    for i, j in enumerate(perm):
        if i == j:
            raise ValueError("fixed point in derangement")
        out[ids[i]] = ids[j]
    if len(set(out.values())) != len(out):
        raise ValueError("not injective")
    return out


def mapping_hash(mapping: Mapping[str, str]) -> str:
    items = sorted((str(k), str(v)) for k, v in mapping.items())
    return sha256_json(items)


def ids_hash(ids: Iterable[str]) -> str:
    return sha256_json(sorted(str(i) for i in ids))


def write_json(path: Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_jsonl(path: Path, rows: Iterable[Mapping]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def dir_hashes(paths: Iterable[Path]) -> dict[str, str]:
    return {Path(p).name: sha256_file(Path(p)) for p in sorted(paths, key=lambda x: str(x))}
