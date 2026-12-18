"""CKKStream-style compact pre-RNS coefficient streaming for the route_a projections.

Scope
-----
The public weight row is already a *real CKKS plaintext made of slots*: route_a's
``coefficients.compress`` turns one slot vector into ``2 * slots`` signed int16
polynomial coefficients plus one power-of-two scale per row.  That is the
"pre-RNS coefficient" representation of CKKStream (arXiv:2612.19702): compact,
level-agnostic, and expanded to the current RNS/NTT limbs only when a weight is
used.  This module adds four things around the existing representation without
changing route_a's core files:

1. a block container (``.ckkc``) with a fixed header, a JSON descriptor, an
   index and page-aligned blocks: mmap-able, random-access, and readable with
   ``pread`` into a caller-owned double buffer;
2. explicit per-level materialization:
   ``coeff64`` / ``coeff32`` (normalized rows, the form Perseus' eager
   ``Fhe.mult_coeff_sum`` and ``Session.stream_weights`` consume),
   ``ints`` (exact int64 rows at a level scaling factor, for ``store_int_pts``)
   and ``rns`` (residues per limb, simulation / audit only);
3. a double-buffered host ring with a prefetch thread, the three comparison
   strategies (resident, host streaming, NVMe streaming), and honest counters:
   compact bytes read, expanded bytes, accounted upload bytes, timings, stalls,
   RSS, and optional NVML samples;
4. the exact Perseus adapter that can run *today* on the pinned commit
   (``fdf59984``): eager ``mult_coeff_sum`` and level-materialized
   ``store_coeff_pts`` + ``mult_coeff_sum_stored`` + ``erase_pts``.

Boundaries (see notes/ckkstream.md for the line references)
------------------------------------------------------------
Perseus at the pinned commit expands float32 (not int16) coefficient rows on
the device inside the planned ``CoeffSum`` kernel (``CoeffRowsDevice``) and
pins *all* of a model's float32 rows at session setup (``Session.stream_weights``).
It has no int16 container, no per-row exponent in the kernel and no NVMe/page
feed into the weight ring.  What runs on the GPU in this module is therefore
either (a) the existing eager ``mult_coeff_sum`` path fed with compact rows
expanded to float64 on the host, or (b) the existing eager plaintext store fed
level by level and evicted after use.  Device-side int16 expansion, true GPU
compute/IO overlap and the planned ``StreamRing`` integration are design items
(``PerseusConsumer`` marks their boundary and ``notes/ckkstream.md`` gives the
patch points).  The CPU scheduler is a real, deterministic simulation used for
tests and host/I/O measurements; CPU timings are never reported as GPU timings.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import mmap
import os
import struct
import subprocess
import sys
import threading
import time
import zlib
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, BinaryIO, Callable, Iterable, Iterator, Sequence

import numpy as np

from .coefficients import compress, decode
from .projection import STRIDE, chunks, lanes, tiles
from .weights import SPECS

__all__ = [
    "MAGIC",
    "VERSION",
    "DEFAULT_SLOTS",
    "DEFAULT_CHAIN",
    "Block",
    "CompactGeometry",
    "CompactStore",
    "CorruptionError",
    "GpuMemorySampler",
    "LevelMaterializer",
    "Payload",
    "PerseusConsumer",
    "SinkConsumer",
    "SlotLinearConsumer",
    "StreamScheduler",
    "audit_scales",
    "cache_key",
    "chain_limbs",
    "compact_geometry",
    "container_bytes",
    "ensure_compact_store",
    "estimate_projection",
    "expand_rows",
    "process_memory",
    "to_level_int_rows",
    "to_rns_rows",
    "write_compact",
]

# ── format constants ────────────────────────────────────────────────────────────────────────────────────────────────
MAGIC = b"MVCCKK01"
VERSION = 1
HEADER_SIZE = 256
META_OFFSET = HEADER_SIZE
META_REGION = 4096 - HEADER_SIZE          # 3840 bytes: index starts at page 4096
INDEX_ENTRY_SIZE = 24
PAGE_ALIGNMENT = 4096
DEFAULT_ALIGNMENT = 512                   # block start alignment; 4096 is available for O_DIRECT experiments
DEFAULT_SLOTS = 1 << 15                   # Perseus n32: N = 2^16, slots = 2^15
LEGACY_SLOTS = 1 << 12                    # the CPU OpenFHE/README coeff16 runs
POWER2_MAX = 32767
STAGE_IDS = {"patch": 0, "k0": 1}
STAGE_NAMES = {v: k for k, v in STAGE_IDS.items()}
FORMAT_NAME = "medveil-ckkstream-compact"
DEFAULT_CHAIN = {"preset": "n32", "n_q": 54, "unit": 2, "word_bytes": 4}
COEFF_MAXT = 32                           # Perseus pc-kernels COEFF_MAXT (scratch term dimension)
COEFF_MAXL = 64                           # Perseus pc-kernels COEFF_MAXL

# Header fields, little-endian.  Size is asserted below.
HEADER_STRUCT = struct.Struct("<8sHHIIIIIIIII32s32sQQQIIQ104s")
INDEX_STRUCT = struct.Struct("<QIIII")
assert HEADER_STRUCT.size == HEADER_SIZE, HEADER_STRUCT.size
assert INDEX_STRUCT.size == INDEX_ENTRY_SIZE, INDEX_STRUCT.size
assert HEADER_SIZE + META_REGION == PAGE_ALIGNMENT


class CorruptionError(ValueError):
    """A compact store failed a structural, CRC or digest check."""


def _align(n: int, alignment: int) -> int:
    if alignment < 1:
        raise ValueError("alignment must be >= 1")
    return (n + alignment - 1) // alignment * alignment


def _digest_bytes(value: bytes | str | None) -> bytes:
    if value is None:
        return b"\0" * 32
    if isinstance(value, str):
        raw = bytes.fromhex(value)
    elif isinstance(value, (bytes, bytearray, memoryview)):
        raw = bytes(value)
    else:
        raise TypeError("digest must be None, hex str or bytes")
    if len(raw) != 32:
        raise ValueError("digest must be 32 bytes")
    return raw


def _digest_hex(value: bytes | str | None) -> str | None:
    if value is None:
        return None
    return _digest_bytes(value).hex()


def _writable_mv(buffer: Any) -> memoryview:
    """A writable, byte-addressed memoryview over a bytearray / numpy uint8 buffer."""
    try:
        mv = memoryview(buffer)
    except TypeError as exc:  # pragma: no cover - programming error
        raise TypeError(f"buffer is not writable: {type(buffer)!r}") from exc
    if mv.readonly:
        raise TypeError("buffer must be writable")
    return mv.cast("B")


def _byte_mv(buffer: Any) -> memoryview:
    return memoryview(buffer).cast("B")


# ── geometry ──────────────────────────────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class CompactGeometry:
    """Shape and blocking of one compact coefficient store."""

    stage: str
    slots: int
    channels: int
    lanes: int
    chunks: int
    rows: int
    row_coeffs: int
    row_bytes: int
    tiles: int
    tiles_per_block: int
    rows_per_block: int
    n_blocks: int
    block_alignment: int = DEFAULT_ALIGNMENT

    @property
    def stage_id(self) -> int:
        return STAGE_IDS[self.stage]

    @property
    def ring_degree(self) -> int:
        return 2 * self.slots

    @property
    def compact_payload_bytes(self) -> int:
        return self.rows * self.row_bytes

    def to_dict(self) -> dict:
        return asdict(self)


def compact_geometry(
    stage: str,
    slots: int = DEFAULT_SLOTS,
    channels: int | None = None,
    *,
    tiles_per_block: int = 1,
    block_alignment: int = DEFAULT_ALIGNMENT,
) -> CompactGeometry:
    """Validate a projection shape and derive its blocked layout.

    Rows are ordered ``tile-major, chunk-minor``: tile ``t`` covers output
    channels ``[t * lanes, (t + 1) * lanes)`` and contributes ``chunks(stage)``
    coefficient rows (one encrypted input chunk per row).  A block contains
    whole tiles, so a block is always a valid input to ``mult_coeff_sum``.
    """
    if stage not in SPECS:
        raise ValueError(f"unknown stage {stage!r}")
    spec = SPECS[stage]
    if not isinstance(slots, (int, np.integer)) or int(slots) < STRIDE or int(slots) & (int(slots) - 1):
        raise ValueError("slots must be a power of two >= 1024")
    slots = int(slots)
    channels = spec.out if channels is None else int(channels)
    if not 1 <= channels <= spec.out:
        raise ValueError(f"channels must be in [1, {spec.out}]")
    n_lanes = lanes(slots)
    n_chunks = chunks(stage)
    n_tiles = (channels + n_lanes - 1) // n_lanes
    if tiles_per_block < 1:
        raise ValueError("tiles_per_block must be >= 1")
    if block_alignment < 1:
        raise ValueError("block_alignment must be >= 1")
    rows = n_tiles * n_chunks
    rows_per_block = int(tiles_per_block) * n_chunks
    n_blocks = (n_tiles + int(tiles_per_block) - 1) // int(tiles_per_block)
    row_coeffs = 2 * slots
    row_bytes = 2 + 2 * row_coeffs
    return CompactGeometry(
        stage=stage,
        slots=slots,
        channels=channels,
        lanes=n_lanes,
        chunks=n_chunks,
        rows=rows,
        row_coeffs=row_coeffs,
        row_bytes=row_bytes,
        tiles=n_tiles,
        tiles_per_block=int(tiles_per_block),
        rows_per_block=rows_per_block,
        n_blocks=n_blocks,
        block_alignment=int(block_alignment),
    )


def _block_layout(geom: CompactGeometry) -> tuple[int, int, int, list[tuple[int, int, int]], int]:
    """(meta_offset, index_offset, data_offset, [(offset, nrows, payload_bytes)], file_size)."""
    index_offset = _align(META_OFFSET + META_REGION, PAGE_ALIGNMENT)
    data_offset = _align(index_offset + geom.n_blocks * INDEX_ENTRY_SIZE, PAGE_ALIGNMENT)
    pos = data_offset
    blocks = []
    for b in range(geom.n_blocks):
        nrows = min(geom.rows_per_block, geom.rows - b * geom.rows_per_block)
        nbytes = nrows * geom.row_bytes
        blocks.append((pos, nrows, nbytes))
        pos += _align(nbytes, geom.block_alignment)
    return META_OFFSET, index_offset, data_offset, blocks, pos


def container_bytes(geom: CompactGeometry) -> int:
    """Exact on-disk size of the container for this geometry (no payload read)."""
    return _block_layout(geom)[4]


# ── writer ─────────────────────────────────────────────────────────────────────────────────────────────────────────
def _meta_skeleton(
    geom: CompactGeometry,
    *,
    weight_digest: bytes = b"\0" * 32,
    source_nbytes: int | None = None,
    created_by: str = "route_a.streaming",
) -> dict:
    spec = SPECS[geom.stage]
    return {
        "format": FORMAT_NAME,
        "version": VERSION,
        "stage": geom.stage,
        "stage_id": geom.stage_id,
        "tensor": spec.name,
        "source": {
            "dtype": "BF16",
            "shape": list(spec.shape),
            "sha256": _digest_hex(weight_digest) if any(weight_digest) else None,
            "nbytes": int(spec.nbytes if source_nbytes is None else source_nbytes),
        },
        "layout": {
            "stride": STRIDE,
            "lanes": geom.lanes,
            "chunks": geom.chunks,
            "tile_rows": geom.chunks,
            "row_order": "tile-major,chunk-minor",
            "fold": "temporal_fold" if geom.stage == "patch" else None,
        },
        "quant": {
            "kind": "int16_pow2_per_row",
            "coeff_dtype": "<i2",
            "exponent_dtype": "<i2",
            "max_abs": POWER2_MAX,
            "rounding": "round-half-to-even",
            "scale": "2^-exponent",
        },
        "slots": geom.slots,
        "ring_degree": geom.ring_degree,
        "channels": geom.channels,
        "rows": geom.rows,
        "row_coeffs": geom.row_coeffs,
        "row_bytes": geom.row_bytes,
        "tiles": geom.tiles,
        "chunks": geom.chunks,
        "tiles_per_block": geom.tiles_per_block,
        "rows_per_block": geom.rows_per_block,
        "n_blocks": geom.n_blocks,
        "block_alignment": geom.block_alignment,
        "created_by": created_by,
    }


def _write_compact_file(
    f: BinaryIO,
    store: Any,
    geom: CompactGeometry,
    *,
    weight_digest: bytes,
    source_nbytes: int | None,
    created_by: str,
    progress: Callable[[str], None] | None = None,
) -> dict:
    meta = _meta_skeleton(geom, weight_digest=weight_digest, source_nbytes=source_nbytes, created_by=created_by)
    meta_offset, index_offset, data_offset, block_plan, file_size = _block_layout(geom)
    # extend the file to its final size; gaps stay zero
    f.seek(0)
    f.truncate(data_offset)
    # iterate the same public tiles the existing coeff16 path uses
    pending_exp: list[int] = []
    pending_poly: list[np.ndarray] = []
    index: list[tuple[int, int, int, int, int]] = []
    hasher = hashlib.sha256()
    exponents_seen: list[int] = []
    max_abs_coeff = 0
    block_idx = 0
    row_count = 0
    total_tiles = 0

    def flush() -> None:
        nonlocal block_idx, pending_exp, pending_poly, max_abs_coeff
        offset, nrows, nbytes = block_plan[block_idx]
        if len(pending_exp) != nrows:
            raise ValueError(f"internal block row mismatch at block {block_idx}: {len(pending_exp)} != {nrows}")
        exp_arr = np.asarray(pending_exp, dtype="<i2")
        poly_arr = np.stack(pending_poly).astype("<i2", copy=False)
        if poly_arr.shape != (nrows, geom.row_coeffs):
            raise ValueError(f"poly shape {poly_arr.shape} != {(nrows, geom.row_coeffs)}")
        payload = exp_arr.tobytes() + poly_arr.tobytes()
        if len(payload) != nbytes:
            raise ValueError("payload size mismatch")
        crc = zlib.crc32(payload) & 0xFFFFFFFF
        hasher.update(payload)
        f.seek(offset)
        f.write(payload)
        pad = _align(nbytes, geom.block_alignment) - nbytes
        if pad:
            f.write(b"\0" * pad)
        index.append((offset, nrows, crc, nbytes, 0))
        max_abs_coeff = max(max_abs_coeff, int(np.max(np.abs(poly_arr.astype(np.int32)))) if poly_arr.size else 0)
        pending_exp = []
        pending_poly = []
        block_idx += 1

    for values in tiles(store, geom.slots, geom.channels):
        rec = compress(values)
        if len(rec) != geom.chunks:
            raise ValueError(f"tile yielded {len(rec)} rows, expected {geom.chunks}")
        total_tiles += 1
        for r in rec:
            exp = int(r["exponent"])
            poly = np.asarray(r["poly"], dtype="<i2")
            pending_exp.append(exp)
            pending_poly.append(poly)
            exponents_seen.append(exp)
            row_count += 1
            if len(pending_exp) == geom.rows_per_block:
                flush()
        if progress and total_tiles % 8 == 0:
            progress(f"[compact] {geom.stage}: tile {total_tiles}/{geom.tiles}, rows {row_count}/{geom.rows}")
    if pending_exp:
        flush()
    if row_count != geom.rows or total_tiles != geom.tiles or block_idx != geom.n_blocks:
        raise ValueError(
            f"build mismatch: rows {row_count}/{geom.rows}, tiles {total_tiles}/{geom.tiles}, blocks {block_idx}/{geom.n_blocks}")
    payload_hex = hasher.hexdigest()
    hist = Counter(exponents_seen)
    meta["exponents"] = {
        "min": int(min(exponents_seen)) if exponents_seen else None,
        "max": int(max(exponents_seen)) if exponents_seen else None,
        "histogram": {str(k): int(v) for k, v in sorted(hist.items())},
    }
    meta["max_abs_coefficient"] = int(max_abs_coeff)
    meta["payload_sha256"] = payload_hex
    meta["weight_sha256"] = _digest_hex(weight_digest) if any(weight_digest) else None
    meta_bytes = json.dumps(meta, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    if len(meta_bytes) > META_REGION:
        raise ValueError(f"metadata is {len(meta_bytes)} bytes, region is {META_REGION}")
    f.seek(meta_offset)
    f.write(meta_bytes)
    f.write(b"\0" * (META_REGION - len(meta_bytes)))
    f.seek(index_offset)
    for entry in index:
        f.write(INDEX_STRUCT.pack(*entry))
    flags = 1  # bit 0: per-row power-of-two exponent container
    header = HEADER_STRUCT.pack(
        MAGIC,
        VERSION,
        HEADER_SIZE,
        flags,
        geom.slots,
        geom.channels,
        geom.rows,
        geom.row_coeffs,
        geom.rows_per_block,
        geom.n_blocks,
        geom.chunks,
        geom.stage_id,
        weight_digest,
        bytes.fromhex(payload_hex),
        data_offset,
        index_offset,
        meta_offset,
        len(meta_bytes),
        INDEX_ENTRY_SIZE,
        int(SPECS[geom.stage].nbytes if source_nbytes is None else source_nbytes),
        b"\0" * 104,
    )
    f.seek(0)
    f.write(header)
    f.flush()
    return {
        "path": None,
        "size": file_size,
        "meta": meta,
        "geometry": geom.to_dict(),
        "index": [
            {"offset": o, "nrows": n, "crc32": c, "nbytes": nb} for o, n, c, nb, _r in index
        ],
        "payload_sha256": payload_hex,
        "weight_sha256": meta["weight_sha256"],
        "data_offset": data_offset,
        "index_offset": index_offset,
        "meta_offset": meta_offset,
        "meta_len": len(meta_bytes),
    }


def write_compact(
    dst: str | os.PathLike | BinaryIO,
    store: Any,
    *,
    stage: str | None = None,
    slots: int = DEFAULT_SLOTS,
    channels: int | None = None,
    tiles_per_block: int = 1,
    block_alignment: int = DEFAULT_ALIGNMENT,
    weight_digest: bytes | str | None = None,
    source_nbytes: int | None = None,
    created_by: str = "route_a.streaming",
    progress: Callable[[str], None] | None = None,
) -> dict:
    """Write a compact coefficient store from a ``WeightRows``-like source.

    ``store`` must expose ``stage`` and ``get(first, count)``; the public
    ``projection.tiles`` generator is used, so the rows are bit-identical to
    ``coefficients.compile_stream`` for the same ``(stage, slots, channels)``.
    ``dst`` may be a path (atomic write) or a seekable binary stream.
    """
    src_stage = getattr(store, "stage", stage)
    if src_stage is None:
        raise ValueError("stage is required")
    if stage is not None and stage != src_stage:
        raise ValueError(f"store stage {src_stage!r} != requested {stage!r}")
    stage = src_stage
    geom = compact_geometry(stage, slots, channels, tiles_per_block=tiles_per_block, block_alignment=block_alignment)
    digest = _digest_bytes(weight_digest)
    if isinstance(dst, (str, os.PathLike)):
        target = Path(dst)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(f".{target.name}.tmp.{os.getpid()}")
        try:
            with open(tmp, "wb") as f:
                summary = _write_compact_file(
                    f, store, geom, weight_digest=digest, source_nbytes=source_nbytes,
                    created_by=created_by, progress=progress)
                f.flush()
                os.fsync(f.fileno())
            if tmp.stat().st_size != summary["size"]:
                raise IOError(f"written size {tmp.stat().st_size} != planned {summary['size']}")
            os.replace(tmp, target)
        finally:
            tmp.unlink(missing_ok=True)
        summary["path"] = str(target)
        return summary
    if not hasattr(dst, "seek") or not hasattr(dst, "write"):
        raise TypeError("dst must be a path or a seekable binary stream")
    summary = _write_compact_file(
        dst, store, geom, weight_digest=digest, source_nbytes=source_nbytes,
        created_by=created_by, progress=progress)
    return summary


def ensure_compact_store(
    path: str | os.PathLike,
    store: Any,
    *,
    stage: str | None = None,
    slots: int = DEFAULT_SLOTS,
    channels: int | None = None,
    tiles_per_block: int = 1,
    block_alignment: int = DEFAULT_ALIGNMENT,
    weight_digest: bytes | str | None = None,
    source_nbytes: int | None = None,
    overwrite: bool = False,
    progress: Callable[[str], None] | None = None,
) -> dict:
    """Reuse a validated compact store or build it (atomic)."""
    target = Path(path)
    src_stage = getattr(store, "stage", stage)
    if src_stage is None:
        raise ValueError("stage is required")
    geom = compact_geometry(src_stage, slots, channels, tiles_per_block=tiles_per_block, block_alignment=block_alignment)
    digest = _digest_bytes(weight_digest)
    if target.exists() and not overwrite:
        opened = CompactStore(target)
        try:
            meta = opened.meta
            ok = (
                meta.get("stage") == geom.stage
                and meta.get("slots") == geom.slots
                and meta.get("channels") == geom.channels
                and meta.get("tiles_per_block") == geom.tiles_per_block
                and meta.get("block_alignment") == geom.block_alignment
                and meta.get("rows") == geom.rows
            )
            if any(digest) and meta.get("weight_sha256") != digest.hex():
                ok = False
            if not ok:
                raise ValueError(
                    f"existing compact store {target} does not match the requested geometry or weight digest; "
                    "pass overwrite=True or choose another path")
            return {
                "path": str(target),
                "size": opened.size,
                "meta": meta,
                "geometry": opened.geom.to_dict(),
                "payload_sha256": opened.payload_sha256,
                "weight_sha256": meta.get("weight_sha256"),
                "reused": True,
            }
        finally:
            opened.close()
    summary = write_compact(
        target, store, stage=src_stage, slots=slots, channels=channels,
        tiles_per_block=tiles_per_block, block_alignment=block_alignment,
        weight_digest=weight_digest, source_nbytes=source_nbytes, progress=progress)
    summary["reused"] = False
    return summary


# ── reader ────────────────────────────────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class BlockInfo:
    index: int
    offset: int
    nrows: int
    nbytes: int
    crc32: int
    start_row: int


@dataclass
class Block:
    """One compact block viewed in a caller-owned buffer."""

    index: int
    start_row: int
    nrows: int
    exponents: np.ndarray   # int16 (nrows,)
    coeffs: np.ndarray      # int16 (nrows, row_coeffs)
    crc32: int
    nbytes: int

    def expand(self, dtype: Any = np.float64) -> np.ndarray:
        return expand_rows(self.coeffs, self.exponents, dtype)


@dataclass
class StoreStats:
    blocks_memory: int = 0
    blocks_mmap: int = 0
    blocks_disk: int = 0
    bytes_memory: int = 0
    bytes_mmap: int = 0
    bytes_disk: int = 0
    crc_checks: int = 0

    def reset(self) -> None:
        for name in self.__dataclass_fields__:
            setattr(self, name, 0)

    @property
    def bytes_total(self) -> int:
        return self.bytes_memory + self.bytes_mmap + self.bytes_disk


def _pread_into(fd: int, mv: memoryview, offset: int, nbytes: int) -> None:
    """Read exactly ``nbytes`` at ``offset`` into ``mv[:nbytes]`` (POSIX pread, fallback read)."""
    got = 0
    if hasattr(os, "preadv"):
        while got < nbytes:
            try:
                r = os.preadv(fd, [mv[got:nbytes]], offset + got)
            except OSError:
                break
            if r <= 0:
                raise IOError("short preadv read")
            got += r
        if got == nbytes:
            return
        raise IOError(f"short preadv read: {got}/{nbytes}")
    if hasattr(os, "pread"):
        data = os.pread(fd, nbytes, offset)
        if len(data) != nbytes:
            raise IOError(f"short pread read: {len(data)}/{nbytes}")
        mv[:nbytes] = data
        return
    raise OSError("os.pread/preadv unavailable")


class CompactStore:
    """Read-only view of a compact coefficient store.

    ``path`` keeps a file descriptor for ``pread`` and optionally an mmap for
    zero-seek sequential access.  ``data=bytes`` gives an in-memory store for
    tests.  Every read copies into the caller's buffer so memmaps never outlive
    the store (important on Windows, where a mapped file cannot be deleted).
    """

    def __init__(
        self,
        path: str | os.PathLike | None = None,
        *,
        data: bytes | bytearray | memoryview | None = None,
        use_mmap: bool = True,
        verify_payload: bool = False,
    ) -> None:
        if (path is None) == (data is None):
            raise ValueError("provide exactly one of path or data")
        self._closed = False
        self._lock = threading.Lock()
        self._file: BinaryIO | None = None
        self._mm: mmap.mmap | None = None
        self._mem: bytes | None = None
        self.path: Path | None = None
        self.stats = StoreStats()
        if data is not None:
            self._mem = bytes(data)
            self.size = len(self._mem)
        else:
            self.path = Path(path)
            self.size = self.path.stat().st_size
            if self.size < HEADER_SIZE:
                raise CorruptionError("file too small for a compact header")
            self._file = open(self.path, "rb")
            if use_mmap:
                try:
                    self._mm = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
                except (OSError, ValueError) as exc:
                    raise CorruptionError(f"cannot mmap {self.path}: {exc}") from exc
        try:
            self._parse()
            if verify_payload:
                if not self.verify_payload():
                    raise CorruptionError("payload sha256 mismatch")
                self.stats.reset()
        except BaseException:
            self.close()
            raise

    # raw access (headers, meta, index; not counted as payload reads)
    def _raw_at(self, offset: int, n: int) -> bytes:
        if offset < 0 or n < 0 or offset + n > self.size:
            raise CorruptionError(f"range [{offset}, {offset + n}) outside file of {self.size} bytes")
        if self._mem is not None:
            return self._mem[offset:offset + n]
        if self._mm is not None:
            return self._mm[offset:offset + n]
        assert self._file is not None
        with self._lock:
            self._file.seek(offset)
            data = self._file.read(n)
        if len(data) != n:
            raise IOError(f"short read: {len(data)}/{n}")
        return data

    def _read_into_buffer(self, src: str, mv: memoryview, info: BlockInfo, memory: bytes | None) -> None:
        n = info.nbytes
        if src == "memory":
            mem = self._mem if memory is None else memory
            if mem is None:
                raise ValueError("source='memory' needs an in-memory store or memory=...")
            if info.offset + n > len(mem):
                raise CorruptionError("block outside memory buffer")
            mv[:n] = mem[info.offset:info.offset + n]
            self.stats.blocks_memory += 1
            self.stats.bytes_memory += n
        elif src == "mmap":
            if self._mm is None:
                raise ValueError("this store has no mmap (opened with use_mmap=False or from bytes)")
            mv[:n] = self._mm[info.offset:info.offset + n]
            self.stats.blocks_mmap += 1
            self.stats.bytes_mmap += n
        elif src == "pread":
            if self._file is None:
                raise ValueError("source='pread' needs a file-backed store")
            with self._lock:
                fd = self._file.fileno()
                try:
                    _pread_into(fd, mv, info.offset, n)
                except OSError:
                    # Windows / no pread: seek + read under the lock
                    self._file.seek(info.offset)
                    data = self._file.read(n)
                    if len(data) != n:
                        raise IOError(f"short read: {len(data)}/{n}")
                    mv[:n] = data
            self.stats.blocks_disk += 1
            self.stats.bytes_disk += n
        else:
            raise ValueError(f"unknown source {src!r}")

    def _resolve_source(self, source: str | None, memory: bytes | None) -> str:
        if source in (None, "auto"):
            if memory is not None or self._mem is not None:
                return "memory"
            if self._mm is not None:
                return "mmap"
            if self._file is not None:
                return "pread"
            raise ValueError("no readable source")
        if source not in ("memory", "mmap", "pread"):
            raise ValueError(f"unknown source {source!r}")
        return source

    def read_block_into(
        self,
        index: int,
        buffer: Any,
        *,
        source: str | None = None,
        memory: bytes | None = None,
        verify_crc: bool = True,
    ) -> Block:
        """Read block ``index`` into ``buffer`` (bytearray or uint8 array) and view it."""
        if self._closed:
            raise ValueError("store is closed")
        if not 0 <= index < len(self.blocks_info):
            raise IndexError(f"block {index} out of range")
        info = self.blocks_info[index]
        mv = _writable_mv(buffer)
        if len(mv) < info.nbytes:
            raise ValueError(f"buffer holds {len(mv)} bytes, block needs {info.nbytes}")
        src = self._resolve_source(source, memory)
        self._read_into_buffer(src, mv, info, memory)
        if verify_crc:
            crc = zlib.crc32(mv[:info.nbytes]) & 0xFFFFFFFF
            self.stats.crc_checks += 1
            if crc != info.crc32:
                raise CorruptionError(f"block {index} CRC mismatch: {crc:#010x} != {info.crc32:#010x}")
        nrows, coeffs = info.nrows, self.geom.row_coeffs
        exps = np.frombuffer(buffer, dtype="<i2", count=nrows, offset=0)
        poly = np.frombuffer(buffer, dtype="<i2", count=nrows * coeffs, offset=2 * nrows).reshape(nrows, coeffs)
        return Block(
            index=index, start_row=info.start_row, nrows=nrows,
            exponents=exps, coeffs=poly, crc32=info.crc32, nbytes=info.nbytes)

    def read_block(
        self,
        index: int,
        *,
        source: str | None = None,
        memory: bytes | None = None,
        verify_crc: bool = True,
    ) -> Block:
        """Allocate a buffer for one block and return its view."""
        info = self.blocks_info[index]
        buf = bytearray(info.nbytes)
        return self.read_block_into(index, buf, source=source, memory=memory, verify_crc=verify_crc)

    def iter_blocks(self, *, source: str | None = None, memory: bytes | None = None,
                    verify_crc: bool = True) -> Iterator[Block]:
        for index in range(len(self.blocks_info)):
            yield self.read_block(index, source=source, memory=memory, verify_crc=verify_crc)

    def preload_bytes(self) -> bytes:
        """The whole file as host bytes (for host-streaming experiments)."""
        if self._mem is not None:
            return self._mem
        if self.path is None:
            raise ValueError("no path")
        return self.path.read_bytes()

    def verify_payload(self) -> bool:
        """Check the payload sha256 and every block CRC by reading all blocks."""
        if self._closed:
            raise ValueError("store is closed")
        hasher = hashlib.sha256()
        try:
            for index, info in enumerate(self.blocks_info):
                buf = bytearray(info.nbytes)
                self.read_block_into(index, buf, verify_crc=True)
                hasher.update(memoryview(buf)[:info.nbytes])
                del buf
        except CorruptionError:
            return False
        return hasher.hexdigest() == self.payload_sha256

    def _parse(self) -> None:
        raw = self._raw_at(0, HEADER_SIZE)
        (
            magic, version, header_size, flags, slots, channels, rows, row_coeffs, block_rows,
            n_blocks, n_chunks, stage_id, weight_sha256, payload_sha256, data_offset, index_offset,
            meta_offset, meta_len, index_entry_size, source_nbytes, _reserved,
        ) = HEADER_STRUCT.unpack(raw)
        if magic != MAGIC:
            raise CorruptionError(f"bad magic {magic!r}")
        if version != VERSION or header_size != HEADER_SIZE:
            raise CorruptionError(f"unsupported version {version}/{header_size}")
        if stage_id not in STAGE_NAMES:
            raise CorruptionError(f"unknown stage id {stage_id}")
        if index_entry_size != INDEX_ENTRY_SIZE:
            raise CorruptionError(f"unexpected index entry size {index_entry_size}")
        if not (META_OFFSET <= meta_offset and meta_offset + meta_len <= index_offset <= data_offset <= self.size):
            raise CorruptionError("descriptor/index/data offsets are inconsistent")
        meta_raw = self._raw_at(meta_offset, meta_len)
        try:
            meta = json.loads(meta_raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise CorruptionError(f"bad metadata JSON: {exc}") from exc
        stage = meta.get("stage")
        if stage != STAGE_NAMES[stage_id]:
            raise CorruptionError(f"stage mismatch: header {STAGE_NAMES[stage_id]!r}, meta {stage!r}")
        if meta.get("format") != FORMAT_NAME or meta.get("version") != VERSION:
            raise CorruptionError("unsupported metadata format/version")
        # structural consistency between header and descriptor
        for key, want in (("slots", slots), ("channels", channels), ("rows", rows),
                          ("row_coeffs", row_coeffs), ("rows_per_block", block_rows),
                          ("chunks", n_chunks), ("n_blocks", n_blocks)):
            if meta.get(key) != want:
                raise CorruptionError(f"header/meta mismatch on {key}: {want} vs {meta.get(key)!r}")
        if row_coeffs != 2 * slots or block_rows % n_chunks:
            raise CorruptionError("inconsistent row/block geometry")
        idx_raw = self._raw_at(index_offset, n_blocks * INDEX_ENTRY_SIZE)
        blocks_info: list[BlockInfo] = []
        start_row = 0
        pos = data_offset
        for b in range(n_blocks):
            off, nrows, crc, nbytes, _r = INDEX_STRUCT.unpack_from(idx_raw, b * INDEX_ENTRY_SIZE)
            if nrows < 1 or nbytes != nrows * meta["row_bytes"]:
                raise CorruptionError(f"bad index entry {b}")
            if off != pos:
                raise CorruptionError(f"block {b} offset {off} != planned {pos}")
            if start_row + nrows > rows:
                raise CorruptionError("index rows overflow")
            blocks_info.append(BlockInfo(index=b, offset=off, nrows=nrows, nbytes=nbytes,
                                         crc32=crc, start_row=start_row))
            start_row += nrows
            pos = off + _align(nbytes, meta["block_alignment"])
        if start_row != rows:
            raise CorruptionError(f"index covers {start_row} rows, header says {rows}")
        if pos > self.size:
            raise CorruptionError("data region exceeds file size")
        self.header = {
            "flags": flags, "slots": slots, "channels": channels, "rows": rows,
            "row_coeffs": row_coeffs, "rows_per_block": block_rows, "n_blocks": n_blocks,
            "chunks": n_chunks, "stage_id": stage_id, "data_offset": data_offset,
            "index_offset": index_offset, "meta_offset": meta_offset, "meta_len": meta_len,
            "source_nbytes": source_nbytes,
        }
        self.weight_sha256 = weight_sha256.hex() if any(weight_sha256) else None
        self.payload_sha256 = payload_sha256.hex()
        self.meta = meta
        self.geom = CompactGeometry(
            stage=stage, slots=slots, channels=channels, lanes=meta["layout"]["lanes"],
            chunks=n_chunks, rows=rows, row_coeffs=row_coeffs, row_bytes=meta["row_bytes"],
            tiles=meta["tiles"], tiles_per_block=meta["tiles_per_block"],
            rows_per_block=block_rows, n_blocks=n_blocks,
            block_alignment=meta["block_alignment"])
        self.blocks_info = blocks_info
        self.data_offset = data_offset
        self.index_offset = index_offset
        self.meta_offset = meta_offset
        if self.geom.compact_payload_bytes + 0 != sum(b.nbytes for b in blocks_info):
            raise CorruptionError("sum of block payloads != rows * row_bytes")

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        mm, f = self._mm, self._file
        self._mm = None
        self._file = None
        if mm is not None:
            try:
                mm.close()
            except BufferError:
                pass
        if f is not None:
            try:
                f.close()
            except OSError:
                pass

    def __enter__(self) -> "CompactStore":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def __del__(self) -> None:  # pragma: no cover - interpreter shutdown
        try:
            self.close()
        except Exception:
            pass


# ── expansion, cache keys, audit ──────────────────────────────────────────────────────────────────────────────────
def expand_rows(coeffs: np.ndarray, exponents: np.ndarray, dtype: Any = np.float64) -> np.ndarray:
    """Rows ``coeff * 2^-exponent`` (exact for float64; exact for float32 on int16 inputs)."""
    c = np.asarray(coeffs)
    e = np.asarray(exponents, dtype=np.int32)
    if c.ndim != 2 or e.ndim != 1 or c.shape[0] != e.shape[0]:
        raise ValueError("expected coeffs (nrows, N) and exponents (nrows,)")
    out = np.ldexp(c.astype(np.float64, copy=False), -e[:, None])
    return out if np.dtype(dtype) == np.float64 else out.astype(dtype)


def to_level_int_rows(
    coeffs: np.ndarray,
    exponents: np.ndarray,
    scale: float,
    *,
    rounding: str = "half_even",
    limit_bits: int = 62,
) -> np.ndarray:
    """Exact level-specific integer coefficients: ``round(coeff * 2^-exp * scale)``.

    ``scale`` is the level's CKKS scaling factor (``Fhe`` level scale).  With a
    power-of-two scale this is an exact shift; with Perseus' hybrid scaling it
    is a double multiply + round.  ``rounding='half_even'`` matches Perseus'
    device kernel (``__double2ll_rn``) and host ``coeffrows.rs`` (``round_ties_even``);
    ``'half_away'`` matches Rust ``f64::round`` used by ``encode_coeff_rows``.
    """
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("scale must be finite and positive")
    x = expand_rows(coeffs, exponents, np.float64) * float(scale)
    if not np.isfinite(x).all():
        raise OverflowError("non-finite level-scaled coefficients")
    if rounding == "half_even":
        r = np.rint(x)
    elif rounding == "half_away":
        r = np.sign(x) * np.floor(np.abs(x) + 0.5)
    else:
        raise ValueError(f"unknown rounding {rounding!r}")
    limit = float(1 << limit_bits)
    if r.size and float(np.max(np.abs(r))) >= limit:
        raise OverflowError(f"level-scaled coefficient reaches 2^{limit_bits}")
    return r.astype(np.int64)


def to_rns_rows(ints: np.ndarray, primes: Sequence[int], *, word_bytes: int = 4) -> np.ndarray:
    """Residues of signed int64 rows modulo each limb prime, shape (nrows, nlimbs, N).

    Simulation / audit helper: it materializes the RNS representation that the
    device kernel builds on the fly.  ``word_bytes`` 4 is Perseus n32
    (uint32 words), 8 is n64.  Primes must fit signed int64.
    """
    if word_bytes not in (4, 8):
        raise ValueError("word_bytes must be 4 or 8")
    if not primes:
        raise ValueError("primes must be non-empty")
    ints = np.asarray(ints, dtype=np.int64)
    if ints.ndim != 2:
        raise ValueError("expected 2-D int rows")
    dtype = np.uint32 if word_bytes == 4 else np.uint64
    out = np.empty((ints.shape[0], len(primes), ints.shape[1]), dtype=dtype)
    for l, p in enumerate(primes):
        p = int(p)
        if p <= 0 or p >= (1 << 63):
            raise ValueError(f"unsupported prime {p}")
        out[:, l, :] = (ints % p).astype(dtype)
    return out


def chain_limbs(level: int, chain: dict | None = None) -> int:
    """Live limbs of a ciphertext at ``level`` on a uniform Perseus chain."""
    c = dict(DEFAULT_CHAIN if chain is None else chain)
    n_q = int(c["n_q"])
    unit = int(c.get("unit", 2))
    if int(c.get("singles", 0)):
        raise NotImplementedError("single-prime virtual chains are not modelled")
    level = int(level)
    if level < 0 or level >= n_q or level % unit:
        raise ValueError(f"level {level} is off the n32 grid or past the chain ({n_q} primes)")
    return n_q - level


def chain_spec(level: int, chain: dict | None = None) -> dict:
    c = dict(DEFAULT_CHAIN if chain is None else chain)
    limbs = chain_limbs(level, c)
    return {
        "preset": c.get("preset", "n32"),
        "n_q": int(c["n_q"]),
        "unit": int(c.get("unit", 2)),
        "word_bytes": int(c.get("word_bytes", 4)),
        "level": int(level),
        "limbs": limbs,
    }


def cache_key(
    meta: dict,
    *,
    level: int | None = None,
    chain: dict | None = None,
    ring: dict | None = None,
    layout: dict | None = None,
    quant: dict | None = None,
    extra: dict | None = None,
) -> str:
    """Cache identity required by DSH §3: weight digest, layer, layout, quant scale, ring, level.

    The compact payload digest is included so two builds of the same checkpoint
    with different rounding/container versions cannot collide.  ``layer`` is
    the stage/tensor identity in route_a's two-projection harness; for a full
    model pass the layer name through ``extra`` (or ``meta['layer']``).
    """
    obj = {
        "format": meta.get("format"),
        "version": meta.get("version"),
        "weight_sha256": (meta.get("source") or {}).get("sha256") or meta.get("weight_sha256"),
        "payload_sha256": meta.get("payload_sha256"),
        "layer": meta.get("layer") or (meta.get("stage"), meta.get("tensor")),
        "stage": meta.get("stage"),
        "tensor": meta.get("tensor"),
        "layout": layout if layout is not None else meta.get("layout"),
        "quant": quant if quant is not None else meta.get("quant"),
        "slots": meta.get("slots"),
        "rows": meta.get("rows"),
        "row_coeffs": meta.get("row_coeffs"),
        "level": None if level is None else int(level),
        "chain": chain,
        "ring": ring,
        "extra": extra,
    }
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


@dataclass
class Payload:
    """Materialized rows for one block plus their byte accounting."""

    kind: str
    rows: np.ndarray | None
    nbytes: int
    nrows: int
    row_coeffs: int
    level: int
    cache_key: str | None = None
    primes: tuple[int, ...] | None = None
    word_bytes: int = 4
    limbs: int | None = None

    def release(self) -> None:
        self.rows = None

    @property
    def alive(self) -> bool:
        return self.rows is not None


class LevelMaterializer:
    """Turn compact blocks into the level's working representation.

    Kinds:
      * ``coeff64``: normalized float64 coefficient rows (``mult_coeff_sum`` input);
      * ``coeff32``: normalized float32 rows (Perseus planned ``stream_weights`` format);
      * ``ints``: int64 rows at ``scale`` (input for ``store_int_pts`` / device rounding);
      * ``rns``: residues per limb (simulation of the materialized RNS payload).
    """

    KINDS = ("coeff64", "coeff32", "ints", "rns")

    def __init__(
        self,
        store: CompactStore,
        *,
        kind: str = "coeff64",
        level: int = 0,
        scale: float | None = None,
        primes: Sequence[int] | None = None,
        word_bytes: int = 4,
        rounding: str = "half_even",
        chain: dict | None = None,
        ring: dict | None = None,
        extra: dict | None = None,
    ) -> None:
        if kind not in self.KINDS:
            raise ValueError(f"kind must be one of {self.KINDS}")
        self.store = store
        self.kind = kind
        self.level = int(level)
        self.scale = scale
        self.primes = tuple(int(p) for p in primes) if primes is not None else None
        self.word_bytes = int(word_bytes)
        self.rounding = rounding
        self.chain = chain
        self.ring = ring
        self.extra = extra
        self.expanded_blocks = 0
        self.expanded_bytes = 0
        self.peak_live_bytes = 0
        self._live: dict[int, int] = {}

    def limbs_for(self, level: int | None = None) -> int | None:
        lv = self.level if level is None else int(level)
        if self.chain is None:
            return None
        return chain_limbs(lv, self.chain)

    def key_for(self, level: int | None = None) -> str:
        lv = self.level if level is None else int(level)
        chain = None
        if self.chain is not None:
            try:
                chain = chain_spec(lv, self.chain)
            except ValueError:
                chain = dict(self.chain, level=lv)
        return cache_key(self.store.meta, level=lv, chain=chain, ring=self.ring,
                         extra=self.extra)

    def expand(self, block: Block, level: int | None = None) -> Payload:
        lv = self.level if level is None else int(level)
        nrows = block.nrows
        if self.kind == "coeff64":
            rows = expand_rows(block.coeffs, block.exponents, np.float64)
            nbytes = rows.nbytes
            out = Payload(self.kind, rows, nbytes, nrows, block.coeffs.shape[1], lv,
                          cache_key=self.key_for(lv))
        elif self.kind == "coeff32":
            rows = expand_rows(block.coeffs, block.exponents, np.float32)
            nbytes = rows.nbytes
            out = Payload(self.kind, rows, nbytes, nrows, block.coeffs.shape[1], lv,
                          cache_key=self.key_for(lv))
        elif self.kind == "ints":
            if self.scale is None:
                raise ValueError("kind='ints' needs scale (the level's CKKS scaling factor)")
            rows = to_level_int_rows(block.coeffs, block.exponents, self.scale, rounding=self.rounding)
            out = Payload(self.kind, rows, rows.nbytes, nrows, block.coeffs.shape[1], lv,
                          cache_key=self.key_for(lv), word_bytes=self.word_bytes,
                          limbs=self.limbs_for(lv))
        else:  # rns
            if self.scale is None:
                raise ValueError("kind='rns' needs scale (the level's CKKS scaling factor)")
            if not self.primes:
                raise ValueError("kind='rns' needs primes")
            ints = to_level_int_rows(block.coeffs, block.exponents, self.scale, rounding=self.rounding)
            residues = to_rns_rows(ints, self.primes, word_bytes=self.word_bytes)
            out = Payload(self.kind, residues, residues.nbytes, nrows, block.coeffs.shape[1], lv,
                          cache_key=self.key_for(lv), primes=self.primes,
                          word_bytes=self.word_bytes, limbs=len(self.primes))
        self.expanded_blocks += 1
        self.expanded_bytes += out.nbytes
        self._live[id(out)] = out.nbytes
        self.peak_live_bytes = max(self.peak_live_bytes, sum(self._live.values()))
        return out

    def release(self, payload: Payload) -> None:
        n = self._live.pop(id(payload), None)
        payload.release()
        if n is None and payload.nbytes:
            # released by another materializer path; still nothing live here
            pass


def audit_scales(
    store: Any,
    slots: int = DEFAULT_SLOTS,
    channels: int | None = None,
    *,
    fixed_exponents: Sequence[int] | None = None,
) -> dict:
    """CKKStream's storage-scale audit on real weights.

    For each packed polynomial row: ``rho = sqrt(2/N * sum |m|^2)`` and the
    per-row exponent chosen by ``coefficients.compress``.  The accuracy lower
    bound is CKKStream Eq. 2 at BF16 resolution ``2^-8/sqrt(3)``; the fixed
    exponent tier is feasible up to ``min(per-row exponents)``.  Also reports
    the exact per-row and fixed-exponent quantization RMSE (decode error).
    """
    from .coefficients import coefficients  # local import: audit is an offline diagnostic
    spec = SPECS[store.stage]
    channels = spec.out if channels is None else int(channels)
    n_rows = 0
    N = 2 * int(slots)
    rho: list[np.ndarray] = []
    per_row_exp: list[np.ndarray] = []
    rms_err: list[np.ndarray] = []
    rms_sig: list[np.ndarray] = []
    for values in tiles(store, slots, channels):
        v = np.asarray(values, dtype=np.float64)
        rho.append(np.sqrt(2.0 / N * np.sum(v * v, axis=1)))
        rec = compress(v)
        exps = rec["exponent"].astype(np.int64)
        per_row_exp.append(exps)
        approx = decode(expand_rows(rec["poly"], rec["exponent"].astype(np.int32))).real
        diff = approx - v
        rms_err.append(np.sqrt(np.mean(diff * diff, axis=1)))
        rms_sig.append(np.sqrt(np.mean(v * v, axis=1)))
        n_rows += len(rec)
    rho_all = np.concatenate(rho)
    exp_all = np.concatenate(per_row_exp)
    err_all = np.concatenate(rms_err)
    sig_all = np.concatenate(rms_sig)
    positive = rho_all[rho_all > 0]
    rho_min = float(positive.min()) if positive.size else 0.0
    tau_bf16 = 2.0 ** -8 / math.sqrt(3.0)
    l_acc = int(math.ceil(math.log2(math.sqrt(N / 12.0) / (tau_bf16 * rho_min)))) if rho_min > 0 else None
    l_range_fixed = int(exp_all.min()) if exp_all.size else None
    fixed_list = [int(e) for e in (fixed_exponents if fixed_exponents is not None
                                   else ([l_range_fixed] if l_range_fixed is not None else []))]
    # fixed-exponent quantization errors: recompute coefficients per tile
    fixed_results = []
    acc: dict[int, dict] = {e: {"clip_rows": 0, "err": [], "sig": []} for e in fixed_list}
    for values in tiles(store, slots, channels):
        v = np.asarray(values, dtype=np.float64)
        c = coefficients(v)
        for ell in fixed_list:
            q = np.rint(np.ldexp(c, ell))
            clipped = np.max(np.abs(q), axis=1) > POWER2_MAX
            acc[ell]["clip_rows"] += int(np.sum(clipped))
            approx = decode(np.ldexp(q, -ell)).real
            d = approx - v
            acc[ell]["err"].append(np.sqrt(np.mean(d * d, axis=1)))
            acc[ell]["sig"].append(np.sqrt(np.mean(v * v, axis=1)))
    for ell in fixed_list:
        err = np.concatenate(acc[ell]["err"])
        sig = np.concatenate(acc[ell]["sig"])
        fixed_results.append({
            "exponent": ell,
            "feasible": acc[ell]["clip_rows"] == 0,
            "clip_rows": acc[ell]["clip_rows"],
            "quant_rmse_mean": float(err.mean()) if err.size else None,
            "quant_rel_rms": float(np.sqrt(np.mean(err ** 2)) / np.sqrt(np.mean(sig ** 2))) if err.size else None,
        })
    return {
        "stage": store.stage,
        "slots": int(slots),
        "N": N,
        "channels": channels,
        "rows": n_rows,
        "rho_min": rho_min,
        "rho_median": float(np.median(rho_all)) if rho_all.size else None,
        "tau_bf16": tau_bf16,
        "l_acc": l_acc,
        "l_range_fixed": l_range_fixed,
        "per_row_exponent_min": int(exp_all.min()) if exp_all.size else None,
        "per_row_exponent_max": int(exp_all.max()) if exp_all.size else None,
        "per_row_exponent_histogram": {str(k): int(v) for k, v in sorted(Counter(exp_all.tolist()).items())},
        "per_row_quant_rmse_mean": float(err_all.mean()) if err_all.size else None,
        "per_row_quant_rmse_max": float(err_all.max()) if err_all.size else None,
        "per_row_quant_rel_rms": float(np.sqrt(np.mean(err_all ** 2)) / np.sqrt(np.mean(sig_all ** 2))) if err_all.size else None,
        "fixed_exponents": fixed_results,
        "note": "l_acc applies CKKStream Eq. 2 at BF16 resolution; per-row exponents are the deployed container.",
    }


# ── estimators ─────────────────────────────────────────────────────────────────────────────────────────────────────
def estimate_projection(
    stage: str,
    *,
    slots: int = DEFAULT_SLOTS,
    channels: int | None = None,
    chain: dict | None = None,
    levels: Sequence[int] = (0, 12, 24, 36, 46),
    tiles_per_block: int = 1,
    block_alignment: int = DEFAULT_ALIGNMENT,
    actual_store_bytes: int | None = None,
) -> dict:
    """Theoretical storage, peak memory and I/O table for one projection shape.

    Everything here is a calculation from the layout and the chain, not a
    measurement (except ``actual_store_bytes`` if a real ``.ckkc`` is passed).
    """
    geom = compact_geometry(stage, slots, channels, tiles_per_block=tiles_per_block, block_alignment=block_alignment)
    spec = SPECS[stage]
    chain = dict(DEFAULT_CHAIN if chain is None else chain)
    N = 2 * slots
    word_bytes = int(chain.get("word_bytes", 4))
    payload_bytes = geom.compact_payload_bytes
    container = container_bytes(geom)
    geom_4096 = compact_geometry(stage, LEGACY_SLOTS, channels, tiles_per_block=tiles_per_block,
                                 block_alignment=block_alignment)
    # compatibility with the existing coeff16 file: exact compressed stream length (no container)
    coeff16_4096 = geom_4096.rows * (2 + 2 * (2 * LEGACY_SLOTS))
    coeff16_this_slots = geom.rows * geom.row_bytes
    row_table = []
    for level in levels:
        limbs = chain_limbs(level, chain)
        rns_bytes = geom.rows * limbs * N * word_bytes
        frame_rows = min(geom.rows_per_block, geom.rows)
        frame_int16 = frame_rows * geom.row_bytes
        frame_f32 = frame_rows * N * 4
        frame_f64 = frame_rows * N * 8
        expanded_scratch_actual_terms = geom.chunks * limbs * N * word_bytes
        expanded_scratch_perseus = COEFF_MAXT * limbs * N * word_bytes
        row_table.append({
            "level": int(level),
            "limbs": limbs,
            "rns_bytes_total": rns_bytes,
            "compact_ratio": (rns_bytes / container) if container else None,
            "resident_rns_peak_bytes": rns_bytes,
            "resident_host_f64_peak_bytes": geom.rows * N * 8,
            "streaming_device_frame_int16_double_bytes": 2 * frame_int16,
            "streaming_device_frame_f32_double_bytes": 2 * frame_f32,
            "streaming_device_frame_f64_double_bytes": 2 * frame_f64,
            "device_expand_scratch_terms_x_limbs_bytes": expanded_scratch_actual_terms,
            "device_expand_scratch_perseus_coeff_maxt_bytes": expanded_scratch_perseus,
            "eager_host_expanded_upload_bytes": rns_bytes,
            "device_int16_patch_upload_bytes": payload_bytes,
            "planned_f32_frame_upload_bytes": geom.rows * N * 4,
            "pcie_ratio_host_expanded_over_int16": (rns_bytes / payload_bytes) if payload_bytes else None,
        })
    return {
        "stage": stage,
        "tensor": spec.name,
        "slots": slots,
        "N": N,
        "channels": geom.channels,
        "rows": geom.rows,
        "row_coeffs": geom.row_coeffs,
        "row_bytes": geom.row_bytes,
        "tiles": geom.tiles,
        "chunks": geom.chunks,
        "tiles_per_block": geom.tiles_per_block,
        "n_blocks": geom.n_blocks,
        "bf16_file_bytes": spec.nbytes,
        "effective_weights": (geom.channels * 588) if stage == "patch" else (geom.channels * spec.width),
        "int8_file_bytes": spec.out * spec.qtype.itemsize,
        "coeff16_file_bytes_slots4096": coeff16_4096,
        "coeff16_file_bytes_this_slots": coeff16_this_slots,
        "compact_payload_bytes": payload_bytes,
        "compact_container_bytes": container,
        "compact_file_bytes_estimate": container,
        "compact_file_bytes_actual": actual_store_bytes,
        "compact_overhead_bytes": container - payload_bytes,
        "compact_vs_bf16": (container / spec.nbytes) if spec.nbytes else None,
        "compact_vs_coeff16_this_slots": (container / coeff16_this_slots) if coeff16_this_slots else None,
        "host_preload_bytes": container,
        "host_double_buffer_int16_bytes": 2 * min(geom.rows_per_block, geom.rows) * geom.row_bytes,
        "legacy_sequential_peak": {
            "host_f64_tile_bytes": geom.chunks * N * 8,
            "coeff16_mmap_bytes": coeff16_this_slots,
        },
        "levels": row_table,
        "assumptions": {
            "word_bytes": word_bytes,
            "n_q": int(chain["n_q"]),
            "unit": int(chain.get("unit", 2)),
            "coeff_min_bits": 16,
            "perseus_coeff_maxt": COEFF_MAXT,
            "perseus_coeff_maxl": COEFF_MAXL,
            "note": "RNS bytes are level-specific plaintext rows (limbs x N x word); "
                    "device scratch for the current planned CoeffRowsDevice is COEFF_MAXT x limbs x N x word.",
        },
    }


# ── memory and host buffers ───────────────────────────────────────────────────────────────────────────────────────
def process_memory() -> dict:
    """Best-effort current/peak RSS for this process (bytes); None when unavailable."""
    out = {"rss_bytes": None, "peak_rss_bytes": None, "source": None}
    try:
        if sys.platform.startswith("linux"):
            try:
                with open("/proc/self/status", "r", encoding="ascii") as fh:
                    vals = {}
                    for line in fh:
                        if line.startswith(("VmRSS:", "VmHWM:")):
                            key, rest = line.split(":", 1)
                            vals[key] = int(rest.strip().split()[0]) * 1024
                if "VmRSS" in vals:
                    out["rss_bytes"] = vals["VmRSS"]
                    out["peak_rss_bytes"] = vals.get("VmHWM")
                    out["source"] = "/proc/self/status"
            except OSError:
                pass
        if out["rss_bytes"] is None:
            try:
                import psutil
                mi = psutil.Process(os.getpid()).memory_info()
                out["rss_bytes"] = int(mi.rss)
                peak = getattr(mi, "peak_wset", None) or getattr(mi, "peak_rss", None)
                out["peak_rss_bytes"] = int(peak) if peak is not None else None
                out["source"] = "psutil"
            except Exception:
                pass
        if out["rss_bytes"] is None and os.name == "nt":
            try:
                import ctypes
                from ctypes import wintypes

                class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                    _fields_ = [
                        ("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
                    ]

                counters = PROCESS_MEMORY_COUNTERS()
                counters.cb = ctypes.sizeof(counters)
                handle = ctypes.windll.kernel32.GetCurrentProcess()
                if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
                    out["rss_bytes"] = int(counters.WorkingSetSize)
                    out["peak_rss_bytes"] = int(counters.PeakWorkingSetSize)
                    out["source"] = "GetProcessMemoryInfo"
            except Exception:
                pass
    except Exception:
        pass
    return out


class HostBuffer:
    """A host staging buffer; page-locked via torch when available and requested."""

    def __init__(self, nbytes: int, *, pinned: bool = False) -> None:
        if nbytes < 0:
            raise ValueError("negative buffer size")
        self.nbytes = int(nbytes)
        self.pinned = False
        self._torch = None
        self._buf: Any = None
        if pinned:
            try:
                import torch
                if torch.cuda.is_available():
                    self._torch = torch.empty(self.nbytes, dtype=torch.uint8, pin_memory=True)
                    self._buf = self._torch.numpy()
                    self.pinned = True
            except Exception:
                self._torch = None
        if self._buf is None:
            self._buf = bytearray(self.nbytes)

    @property
    def buffer(self) -> Any:
        return self._buf

    def __len__(self) -> int:
        return self.nbytes


class GpuMemorySampler:
    """Sample ``nvidia-smi`` memory.used in a background thread (optional, measured)."""

    def __init__(self, device: int | str | None = None, interval: float = 0.05) -> None:
        if device is None:
            visible = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
            device = visible.split(",")[0].strip() or "0"
        self.device = str(device)
        self.interval = float(interval)
        self.enabled = False
        self.samples_mib: list[float] = []
        self.error: str | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._bin = None
        try:
            import shutil
            self._bin = shutil.which("nvidia-smi")
        except Exception:
            self._bin = None

    def sample_once(self) -> float | None:
        if not self._bin:
            return None
        try:
            out = subprocess.run(
                [self._bin, "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", self.device],
                capture_output=True, text=True, timeout=2.0, check=False)
            if out.returncode != 0 or not out.stdout.strip():
                self.error = (out.stderr or "nvidia-smi failed").strip()[:200]
                return None
            return float(out.stdout.strip().splitlines()[0].strip())
        except Exception as exc:
            self.error = str(exc)[:200]
            return None

    def start(self) -> bool:
        first = self.sample_once()
        if first is None:
            return False
        self.enabled = True
        self.samples_mib = [first]
        self._stop.clear()

        def loop() -> None:
            while not self._stop.wait(self.interval):
                v = self.sample_once()
                if v is not None:
                    self.samples_mib.append(v)

        self._thread = threading.Thread(target=loop, name="nvml-sampler", daemon=True)
        self._thread.start()
        return True

    def stop(self) -> dict:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        s = sorted(self.samples_mib)
        return {
            "enabled": self.enabled,
            "device": self.device,
            "samples": len(s),
            "baseline_mib": s[0] if s else None,
            "peak_mib": s[-1] if s else None,
            "median_mib": s[len(s) // 2] if s else None,
            "delta_mib": (s[-1] - s[0]) if s else None,
            "note": "nvidia-smi memory.used sampled by the harness; includes session + process context",
            "error": self.error,
        }


# ── consumers ──────────────────────────────────────────────────────────────────────────────────────────────────────
def _as_rows(payload: Payload) -> np.ndarray:
    if payload.rows is None:
        raise RuntimeError("payload was already released")
    return np.asarray(payload.rows)


class SlotLinearConsumer:
    """CPU plaintext stand-in for the encrypted projection.

    Decodes each coefficient row back to slots and evaluates the same layout as
    route_a's ``reference``/``quant_reference``: for a tile of ``channels``
    output rows, ``w = decode(rows).reshape(chunks, lanes, 1024).transpose(1,0,2)``
    then ``x @ w[:count, :x.shape[1]].T``.  It is the real end-to-end check of
    data ordering and the consumer half of the CPU overlap experiment; it is
    **not** a CKKS op and its time is not a GPU latency.
    """

    def __init__(self, stage: str, slots: int, channels: int, x: np.ndarray, bias: np.ndarray | None = None) -> None:
        self.stage = stage
        self.slots = int(slots)
        self.channels = int(channels)
        self.n_lanes = lanes(self.slots)
        self.n_chunks = chunks(stage)
        self.x = np.asarray(x, dtype=np.float64)
        self.bias = None if bias is None else np.asarray(bias, dtype=np.float64)
        self.out = np.empty((len(self.x), self.channels), dtype=np.float64)
        self.tiles = 0
        self.rows = 0
        self._seen: set[int] = set()

    def consume(self, block_index: int, start_row: int, n_tiles: int, level: int, payload: Payload) -> None:
        rows = _as_rows(payload)
        if rows.ndim != 2 or rows.shape[0] != n_tiles * self.n_chunks:
            raise ValueError(f"payload rows {rows.shape} do not match {n_tiles} tiles x {self.n_chunks}")
        first_tile = start_row // self.n_chunks
        for t in range(n_tiles):
            tile_idx = first_tile + t
            if tile_idx in self._seen:
                raise ValueError(f"tile {tile_idx} consumed twice")
            self._seen.add(tile_idx)
            start = tile_idx * self.n_lanes
            if start >= self.channels:
                continue
            count = min(self.n_lanes, self.channels - start)
            r = rows[t * self.n_chunks:(t + 1) * self.n_chunks]
            decoded = decode(r).real
            w = decoded.reshape(self.n_chunks, self.n_lanes, STRIDE).transpose(1, 0, 2).reshape(self.n_lanes, -1)
            self.out[:, start:start + count] = self.x @ w[:count, :self.x.shape[1]].T
            self.tiles += 1
            self.rows += self.n_chunks

    def finish(self) -> np.ndarray:
        if self.bias is not None:
            self.out += self.bias[:self.channels]
        if self.tiles != (self.channels + self.n_lanes - 1) // self.n_lanes:
            raise RuntimeError(f"consumer handled {self.tiles} tiles, expected {(self.channels + self.n_lanes - 1) // self.n_lanes}")
        return self.out


class SinkConsumer:
    """Minimal consumer for measuring the I/O + expansion pipeline alone."""

    def __init__(self) -> None:
        self.blocks = 0
        self.tiles = 0
        self.rows = 0

    def consume(self, block_index: int, start_row: int, n_tiles: int, level: int, payload: Payload) -> None:
        self.blocks += 1
        self.tiles += n_tiles
        rows = _as_rows(payload)
        self.rows += int(rows.shape[0])
        # touch one element so nothing can be optimised away
        if rows.size:
            _ = int(rows.reshape(-1)[0])

    def finish(self) -> None:
        return None


class PerseusConsumer:
    """Perseus eager adapter: the real GPU path available on the pinned commit.

    Two modes, both taking the compact store's rows after host expansion:

    * ``eager``: ``fhe.mult_coeff_sum(cts, rows64, [])``.  Perseus applies the
      ciphertext level's scaling factor and encodes/NTTs each row itself; this
      is route_a's existing ``coeff16`` GPU path fed from the compact container.
    * ``stored``: ``fhe.store_coeff_pts(name, rows64, level)`` then
      ``fhe.mult_coeff_sum_stored(cts, name)``; the level-specific plaintext is
      materialized in the session's plaintext store and erased right after the
      tile.  With ``resident=True`` all tiles are materialized up front and
      kept until ``finish`` (the "resident" baseline).

    Rows are normalized float64 coefficients (``int16 * 2^-exp``); the level
    scaling factor is applied inside Perseus.  ``bias`` is the full per-channel
    bias vector; the consumer builds the per-tile ``bias_tile`` layout itself.
    With ``resident=True``, ``prepare_resident`` materializes all tiles once;
    ``reset_pass`` starts another forward, ``finish(erase_resident=False)``
    keeps the store, and ``evict_resident`` releases it (``finish`` with the
    default erases automatically).  Device-side int16 expansion is not
    available on this commit: see notes/ckkstream.md for the patch points.
    ``fhe`` is duck-typed so the call sequence is unit-testable with a fake.
    """

    def __init__(
        self,
        fhe: Any,
        *,
        stage: str,
        slots: int,
        channels: int,
        cts: Sequence[Any],
        mode: str = "eager",
        bias: np.ndarray | None = None,
        resident: bool = False,
        name_prefix: str = "medveil",
        bootstrap_attr: str = "total_bootstraps",
    ) -> None:
        if mode not in ("eager", "stored"):
            raise ValueError("mode must be 'eager' or 'stored'")
        if resident and mode != "stored":
            raise ValueError("resident=True needs mode='stored'")
        self.fhe = fhe
        self.stage = stage
        self.slots = int(slots)
        self.channels = int(channels)
        self.cts = list(cts)
        self.mode = mode
        if bias is not None:
            bias = np.asarray(bias, dtype=np.float64).reshape(-1)
            if len(bias) < self.channels:
                raise ValueError(f"bias has {len(bias)} values, expected at least {self.channels}")
            bias = bias[:self.channels]
        self.bias = bias
        self.resident = bool(resident)
        self.name_prefix = name_prefix
        self.n_lanes = lanes(self.slots)
        self.n_chunks = chunks(stage)
        if len(self.cts) != self.n_chunks:
            raise ValueError(f"expected {self.n_chunks} ciphertexts, got {len(self.cts)}")
        self.out = np.empty((1, self.channels), dtype=np.float64)
        self.calls = 0
        self.tiles = 0
        self.materialized_rows = 0
        self.erase_calls = 0
        self.resident_names: list[str] = []
        self.bootstrap_attr = bootstrap_attr
        self._boot0 = getattr(fhe, bootstrap_attr, None)
        self.level = self._plaintext_level()

    def _plaintext_level(self) -> int:
        fn = getattr(self.fhe, "encode_like_level", None)
        if fn is not None:
            try:
                v = fn(self.cts[0])
                return int(v[0] if isinstance(v, (tuple, list)) else v)
            except Exception:
                pass
        lv = getattr(self.cts[0], "level", None)
        return int(lv) if lv is not None else 0

    def _name(self, block_index: int, tile_idx: int) -> str:
        return f"{self.name_prefix}.b{block_index}.t{tile_idx}"

    def _keys(self, name: str, nrows: int) -> list[str]:
        return [f"{name}#{i}" for i in range(nrows)]

    def _sync_level(self) -> None:
        """None; the level is fixed by the ciphertexts for this fresh-input test."""
        return None

    def reset_pass(self) -> None:
        """Start another forward over the same resident plaintexts (no re-materialization)."""
        self.out.fill(0.0)
        self.tiles = 0
        self.calls = 0

    def evict_resident(self) -> int:
        """Erase every resident plaintext from the Perseus store; returns the erased key count."""
        if not self.resident_names:
            return 0
        keys: list[str] = []
        for name in self.resident_names:
            keys += self._keys(name, self.n_chunks)
        n = self.fhe.erase_pts(keys)
        self.erase_calls += 1
        self.resident_names = []
        return int(n)

    def _tile_bias(self, tile_idx: int) -> np.ndarray | None:
        """Per-tile bias slot vector, laid out like ``projection.bias_tile``."""
        if self.bias is None:
            return None
        start = tile_idx * self.n_lanes
        bvec = np.zeros(self.slots, dtype=np.float64)
        if start < self.channels:
            rows = self.bias[start:start + min(self.n_lanes, self.channels - start)]
            bvec[:len(rows) * STRIDE:STRIDE] = rows
        return bvec

    def _finish_tile(self, tile_idx: int, y: Any) -> None:
        y = self.fhe.rotate_and_sum(y, 1, STRIDE)
        if self.bias is not None:
            y = self.fhe.add_pt(y, self._tile_bias(tile_idx))
        vals = np.asarray(self.fhe.decrypt_slots_complex(y)).real
        start = tile_idx * self.n_lanes
        if start < self.channels:
            size = min(self.n_lanes, self.channels - start)
            self.out[0, start:start + size] = vals[::STRIDE][:size]
        self.tiles += 1

    def consume(self, block_index: int, start_row: int, n_tiles: int, level: int, payload: Payload | None) -> None:
        first_tile = start_row // self.n_chunks
        rows = None if payload is None else _as_rows(payload)
        if rows is not None and rows.shape != (n_tiles * self.n_chunks, 2 * self.slots):
            raise ValueError(f"bad coefficient row shape {rows.shape}")
        for t in range(n_tiles):
            tile_idx = first_tile + t
            if self.resident:
                if not self.resident_names:
                    raise RuntimeError("resident consume before prepare_resident")
                y = self.fhe.mult_coeff_sum_stored(self.cts, self._name(block_index, tile_idx))
            elif self.mode == "eager":
                assert rows is not None
                r = rows[t * self.n_chunks:(t + 1) * self.n_chunks]
                y = self.fhe.mult_coeff_sum(self.cts, r, [])
            else:
                assert rows is not None
                r = rows[t * self.n_chunks:(t + 1) * self.n_chunks]
                name = self._name(block_index, tile_idx)
                self.fhe.store_coeff_pts(name, r, int(level))
                try:
                    y = self.fhe.mult_coeff_sum_stored(self.cts, name)
                finally:
                    self.fhe.erase_pts(self._keys(name, len(r)))
                    self.erase_calls += 1
                    self.materialized_rows += len(r)
            self._finish_tile(tile_idx, y)
            self.calls += 1

    def prepare_resident(self, store: CompactStore, *, source: str = "mmap", level: int | None = None,
                         verify_crc: bool = True) -> dict:
        """Materialize every tile at ``level`` (default: the ciphertext level) and keep it."""
        if not self.resident:
            raise RuntimeError("prepare_resident needs resident=True")
        lv = self.level if level is None else int(level)
        t0 = time.perf_counter()
        names: list[str] = []
        rows_total = 0
        bytes_read = 0
        for b in range(store.geom.n_blocks):
            info = store.blocks_info[b]
            block = store.read_block(b, source=source, verify_crc=verify_crc)
            rows = block.expand(np.float64)
            n_tiles = info.nrows // self.n_chunks
            first_tile = info.start_row // self.n_chunks
            for t in range(n_tiles):
                tile_idx = first_tile + t
                name = self._name(b, tile_idx)
                r = rows[t * self.n_chunks:(t + 1) * self.n_chunks]
                self.fhe.store_coeff_pts(name, r, lv)
                names.append(name)
                rows_total += len(r)
            bytes_read += info.nbytes
        self.resident_names = names
        self.materialized_rows += rows_total
        return {
            "rows": rows_total,
            "tiles": len(names),
            "compact_bytes_read": bytes_read,
            "materialize_s": time.perf_counter() - t0,
            "level": lv,
        }

    def finish(self, *, erase_resident: bool = True) -> np.ndarray:
        if self.resident and self.resident_names and erase_resident:
            self.evict_resident()
        if self.tiles != (self.channels + self.n_lanes - 1) // self.n_lanes:
            raise RuntimeError(f"consumer handled {self.tiles} tiles, expected {(self.channels + self.n_lanes - 1) // self.n_lanes}")
        return self.out

    def accounting(self) -> dict:
        boot1 = getattr(self.fhe, self.bootstrap_attr, None)
        delta = None
        if self._boot0 is not None and boot1 is not None:
            delta = int(boot1) - int(self._boot0)
        return {
            "mode": self.mode,
            "resident": self.resident,
            "level": self.level,
            "calls": self.calls,
            "tiles": self.tiles,
            "materialized_rows": self.materialized_rows,
            "erase_calls": self.erase_calls,
            "bootstrap_delta": delta,
        }


# ── scheduler ─────────────────────────────────────────────────────────────────────────────────────────────────────
class StreamScheduler:
    """CKKStream-style host double buffer and prefetch over compact blocks.

    Modes:
      * ``resident``: expand every block up front and keep it; consumer only runs;
      * ``host``: preload the compact file into host bytes once, then double
        buffer compact blocks from host memory while the consumer runs;
      * ``nvme``: double buffer compact blocks read with ``pread`` from disk.

    With ``prefetch=True`` a producer thread reads and expands block ``b+1``
    while the consumer processes block ``b`` (``buffers`` slots, default 2).
    With ``prefetch=False`` the same steps run inline (the no-overlap baseline).
    Each payload is released as soon as its block is consumed; the counters
    report read bytes, expanded bytes, live payload bytes, buffer memory,
    timings, stall time and the state trace when requested.
    """

    MODES = ("resident", "host", "nvme")

    def __init__(
        self,
        store: CompactStore,
        consumer: Any,
        *,
        mode: str = "nvme",
        buffers: int = 2,
        prefetch: bool = True,
        materializer: LevelMaterializer | None = None,
        level: int | Callable[[int], int] = 0,
        source: str | None = None,
        verify_crc: bool = True,
        pinned: bool = False,
        trace: bool = False,
        progress: Callable[[str], None] | None = None,
    ) -> None:
        if mode not in self.MODES:
            raise ValueError(f"mode must be one of {self.MODES}")
        if buffers < 1:
            raise ValueError("buffers must be >= 1")
        self.store = store
        self.consumer = consumer
        self.mode = mode
        self.buffers = int(buffers)
        self.prefetch = bool(prefetch)
        self.level = level
        self.verify_crc = bool(verify_crc)
        self.pinned = bool(pinned)
        self.trace_on = bool(trace)
        self.progress = progress
        self.materializer = materializer or LevelMaterializer(store, kind="coeff64", level=0)
        self.source = source
        self.trace: list[dict] = []

    def _level_of(self, block_index: int) -> int:
        return int(self.level(block_index)) if callable(self.level) else int(self.level)

    def _trace(self, kind: str, slot: int, block: int | None) -> None:
        if self.trace_on:
            self.trace.append({
                "t": time.perf_counter(), "event": kind, "slot": slot, "block": block,
                "state": self._slot_state(slot) if hasattr(self, "_slots") else None,
            })

    def _slot_state(self, slot: int) -> str | None:
        try:
            return self._slots[slot]["state"]
        except Exception:
            return None

    def _base_stats(self) -> dict:
        geom = self.store.geom
        return {
            "mode": self.mode,
            "buffers": self.buffers,
            "prefetch": self.prefetch,
            "pinned": self.pinned,
            "source": self.source,
            "n_blocks": geom.n_blocks,
            "n_tiles": geom.tiles,
            "n_rows": geom.rows,
            "channels": geom.channels,
            "slots": geom.slots,
            "materializer": self.materializer.kind,
            "compact_payload_bytes": geom.compact_payload_bytes,
            "store_file_bytes": self.store.size,
            "timing": {},
            "io": {},
            "memory": {},
            "levels": {},
        }

    def _payload_memory(self) -> dict:
        return {"rss": process_memory()}

    def run(self) -> dict:
        if self.mode == "resident":
            return self._run_resident()
        if self.prefetch and self.buffers >= 2:
            return self._run_threaded()
        return self._run_inline()

    # -- resident ---------------------------------------------------------------------------------------------------
    def _run_resident(self) -> dict:
        stats = self._base_stats()
        geom = self.store.geom
        t_total = time.perf_counter()
        preload_bytes = 0
        preload_s = 0.0
        memory: bytes | None = None
        source = self.source
        if self.mode == "host" or source == "memory":
            memory = self.store.preload_bytes()
            preload_bytes = len(memory)
            source = "memory"
        elif source is None:
            source = "mmap" if self.store._mm is not None else ("memory" if self.store._mem is not None else "pread")
        stats_before = asdict(self.store.stats)
        rss0 = process_memory()
        t0 = time.perf_counter()
        payloads: list[tuple[int, int, int, int, Payload]] = []
        read_s = 0.0
        expand_s = 0.0
        for b in range(geom.n_blocks):
            info = self.store.blocks_info[b]
            buf = bytearray(info.nbytes)
            tr0 = time.perf_counter()
            block = self.store.read_block_into(b, buf, source=source, memory=memory, verify_crc=self.verify_crc)
            tr1 = time.perf_counter()
            lv = self._level_of(b)
            payload = self.materializer.expand(block, lv)
            tr2 = time.perf_counter()
            read_s += tr1 - tr0
            expand_s += tr2 - tr1
            n_tiles = info.nrows // geom.chunks
            payloads.append((b, info.start_row, n_tiles, lv, payload))
            if self.progress:
                self.progress(f"[{self.mode}] resident expand block {b + 1}/{geom.n_blocks}")
            del block
        setup_s = time.perf_counter() - t0
        resident_bytes = sum(p.nbytes for *_x, p in payloads)
        peak_rss = process_memory()
        t1 = time.perf_counter()
        consume_s = 0.0
        for b, start_row, n_tiles, lv, payload in payloads:
            tc0 = time.perf_counter()
            self.consumer.consume(b, start_row, n_tiles, lv, payload)
            consume_s += time.perf_counter() - tc0
            self.materializer.release(payload)
        total_s = time.perf_counter() - t_total
        stats_after = asdict(self.store.stats)
        rss1 = process_memory()
        stats["timing"] = {
            "total_s": total_s,
            "setup_s": setup_s,
            "preload_s": preload_s,
            "read_s": read_s,
            "expand_s": expand_s,
            "consume_s": consume_s,
            "wait_s": 0.0,
            "stall_fraction": 0.0,
            "cold_start_s": None,
            "producer_busy_s": read_s + expand_s,
            "overlap_gain_s": 0.0,
        }
        stats["io"] = {
            "preload_bytes": preload_bytes,
            "disk_read_bytes": stats_after["bytes_disk"] - stats_before["bytes_disk"],
            "host_read_bytes": stats_after["bytes_memory"] - stats_before["bytes_memory"],
            "mmap_bytes": stats_after["bytes_mmap"] - stats_before["bytes_mmap"],
            "expanded_bytes": self.materializer.expanded_bytes,
            "released_bytes": self.materializer.expanded_bytes,
            "live_payload_bytes_end": 0,
        }
        stats["memory"] = {
            "resident_tier": "host_expanded_rows",
            "resident_bytes": resident_bytes,
            "host_buffer_bytes": 0,
            "pinned_bytes": 0,
            "raw_buffer_bytes": 0,
            "peak_live_payload_bytes": self.materializer.peak_live_bytes,
            "rss_before": rss0,
            "rss_after": rss1,
            "peak_rss": peak_rss,
        }
        stats["materializer_stats"] = {
            "expanded_blocks": self.materializer.expanded_blocks,
            "expanded_bytes": self.materializer.expanded_bytes,
            "peak_live_bytes": self.materializer.peak_live_bytes,
        }
        stats["levels"] = self._level_summary(payloads)
        stats["consumed_blocks"] = len(payloads)
        stats["trace"] = self.trace if self.trace_on else None
        return stats

    # -- inline (no overlap) ----------------------------------------------------------------------------------------
    def _run_inline(self) -> dict:
        stats = self._base_stats()
        geom = self.store.geom
        t_total = time.perf_counter()
        preload_bytes = 0
        preload_s = 0.0
        memory: bytes | None = None
        source = self.source
        if self.mode == "host":
            tp0 = time.perf_counter()
            memory = self.store.preload_bytes()
            preload_s = time.perf_counter() - tp0
            preload_bytes = len(memory)
            source = "memory"
        elif source is None:
            source = "pread" if self.mode == "nvme" else ("mmap" if self.store._mm is not None else "pread")
        max_payload = max(info.nbytes for info in self.store.blocks_info)
        slots = [{"state": "empty", "block": None, "raw": HostBuffer(max_payload, pinned=self.pinned),
                  "payload": None} for _ in range(max(1, self.buffers))]
        self._slots = slots
        stats_before = asdict(self.store.stats)
        rss0 = process_memory()
        read_s = expand_s = consume_s = 0.0
        live = 0
        peak_live = 0
        released = 0
        level_rows: dict[int, dict] = {}
        cold_start = None
        for b in range(geom.n_blocks):
            info = self.store.blocks_info[b]
            slot = slots[0]
            slot["state"] = "loading"
            slot["block"] = b
            self._trace("loading", 0, b)
            raw = slot["raw"].buffer
            tr0 = time.perf_counter()
            block = self.store.read_block_into(b, raw, source=source, memory=memory, verify_crc=self.verify_crc)
            tr1 = time.perf_counter()
            lv = self._level_of(b)
            payload = self.materializer.expand(block, lv)
            tr2 = time.perf_counter()
            read_s += tr1 - tr0
            expand_s += tr2 - tr1
            slot["state"] = "ready"
            self._trace("ready", 0, b)
            n_tiles = info.nrows // geom.chunks
            if cold_start is None:
                cold_start = tr2 - t_total
            tc0 = time.perf_counter()
            self.consumer.consume(b, info.start_row, n_tiles, lv, payload)
            consume_s += time.perf_counter() - tc0
            live += payload.nbytes
            peak_live = max(peak_live, live)
            level_rows.setdefault(lv, {"blocks": 0, "rows": 0, "tiles": 0, "payload_bytes": 0})
            level_rows[lv]["blocks"] += 1
            level_rows[lv]["rows"] += info.nrows
            level_rows[lv]["tiles"] += n_tiles
            level_rows[lv]["payload_bytes"] += payload.nbytes
            slot["state"] = "in_use"
            self._trace("in_use", 0, b)
            self.materializer.release(payload)
            released += payload.nbytes
            live -= payload.nbytes
            slot["state"] = "empty"
            slot["block"] = None
            self._trace("empty", 0, b)
            if self.progress:
                self.progress(f"[{self.mode} serial] block {b + 1}/{geom.n_blocks}")
            del block
        total_s = time.perf_counter() - t_total
        stats_after = asdict(self.store.stats)
        rss1 = process_memory()
        stats["timing"] = {
            "total_s": total_s,
            "setup_s": preload_s,
            "preload_s": preload_s,
            "read_s": read_s,
            "expand_s": expand_s,
            "consume_s": consume_s,
            "wait_s": 0.0,
            "stall_fraction": 0.0,
            "cold_start_s": cold_start,
            "producer_busy_s": read_s + expand_s,
            "overlap_gain_s": 0.0,
        }
        stats["io"] = {
            "preload_bytes": preload_bytes,
            "disk_read_bytes": stats_after["bytes_disk"] - stats_before["bytes_disk"],
            "host_read_bytes": stats_after["bytes_memory"] - stats_before["bytes_memory"],
            "mmap_bytes": stats_after["bytes_mmap"] - stats_before["bytes_mmap"],
            "expanded_bytes": self.materializer.expanded_bytes,
            "released_bytes": released,
            "live_payload_bytes_end": live,
        }
        stats["memory"] = {
            "resident_tier": "streaming",
            "resident_bytes": 0,
            "host_buffer_bytes": sum(len(s["raw"]) for s in slots),
            "pinned_bytes": sum(len(s["raw"]) for s in slots if s["raw"].pinned),
            "raw_buffer_bytes": sum(len(s["raw"]) for s in slots),
            "peak_live_payload_bytes": peak_live,
            "rss_before": rss0,
            "rss_after": rss1,
            "peak_rss": process_memory(),
        }
        stats["materializer_stats"] = {
            "expanded_blocks": self.materializer.expanded_blocks,
            "expanded_bytes": self.materializer.expanded_bytes,
            "peak_live_bytes": self.materializer.peak_live_bytes,
        }
        stats["levels"] = level_rows
        stats["consumed_blocks"] = self.store.geom.n_blocks
        stats["trace"] = self.trace if self.trace_on else None
        return stats

    # -- producer/consumer double buffer ----------------------------------------------------------------------------
    def _run_threaded(self) -> dict:
        stats = self._base_stats()
        geom = self.store.geom
        t_total = time.perf_counter()
        preload_bytes = 0
        preload_s = 0.0
        memory: bytes | None = None
        source = self.source
        if self.mode == "host":
            tp0 = time.perf_counter()
            memory = self.store.preload_bytes()
            preload_s = time.perf_counter() - tp0
            preload_bytes = len(memory)
            source = "memory"
        elif source is None:
            source = "pread" if self.mode == "nvme" else ("mmap" if self.store._mm is not None else "pread")
        max_payload = max(info.nbytes for info in self.store.blocks_info)
        self._slots = [
            {"state": "empty", "block": None, "payload": None,
             "raw": HostBuffer(max_payload, pinned=self.pinned),
             "ready_t": 0.0, "read_s": 0.0, "expand_s": 0.0}
            for _ in range(self.buffers)
        ]
        slots = self._slots
        cv = threading.Condition()
        shared = {"stop": False, "error": None, "done": False}
        stats_before = asdict(self.store.stats)
        rss0 = process_memory()
        shared_times = {"read_s": 0.0, "expand_s": 0.0, "cold_start_s": None}

        def _trace_locked(kind: str, slot: int, block: int) -> None:
            if self.trace_on:
                self.trace.append({"t": time.perf_counter(), "event": kind, "slot": slot,
                                   "block": block, "state": slots[slot]["state"]})

        def producer() -> None:
            try:
                for b in range(geom.n_blocks):
                    with cv:
                        while not any(s["state"] == "empty" for s in slots):
                            if shared["stop"]:
                                return
                            cv.wait(timeout=0.1)
                        if shared["stop"]:
                            return
                        si = next(i for i, s in enumerate(slots) if s["state"] == "empty")
                        slots[si]["state"] = "loading"
                        slots[si]["block"] = b
                        _trace_locked("loading", si, b)
                    raw = slots[si]["raw"].buffer
                    tr0 = time.perf_counter()
                    block = self.store.read_block_into(b, raw, source=source, memory=memory, verify_crc=self.verify_crc)
                    tr1 = time.perf_counter()
                    lv = self._level_of(b)
                    payload = self.materializer.expand(block, lv)
                    tr2 = time.perf_counter()
                    del block
                    with cv:
                        slots[si]["payload"] = payload
                        slots[si]["ready_t"] = tr2
                        slots[si]["read_s"] = tr1 - tr0
                        slots[si]["expand_s"] = tr2 - tr1
                        slots[si]["state"] = "ready"
                        shared_times["read_s"] += tr1 - tr0
                        shared_times["expand_s"] += tr2 - tr1
                        if shared_times["cold_start_s"] is None:
                            shared_times["cold_start_s"] = tr2 - t_total
                        _trace_locked("ready", si, b)
                        cv.notify_all()
                    if self.progress:
                        self.progress(f"[{self.mode}] prefetched block {b + 1}/{geom.n_blocks}")
                with cv:
                    shared["done"] = True
                    cv.notify_all()
            except BaseException as exc:  # noqa: BLE001 - propagated to the consumer thread
                with cv:
                    shared["error"] = exc
                    shared["done"] = True
                    cv.notify_all()

        thread = threading.Thread(target=producer, name=f"stream-producer-{self.mode}", daemon=True)
        read_s = expand_s = consume_s = wait_s = 0.0
        live = 0
        peak_live = 0
        released = 0
        level_rows: dict[int, dict] = {}
        consumed = 0
        try:
            thread.start()
            for b in range(geom.n_blocks):
                info = self.store.blocks_info[b]
                t_wait = time.perf_counter()
                with cv:
                    while True:
                        if shared["error"] is not None:
                            raise shared["error"]
                        si = next((i for i, s in enumerate(slots) if s["state"] == "ready" and s["block"] == b), None)
                        if si is not None:
                            break
                        if shared["done"]:
                            raise RuntimeError(f"producer finished without block {b}")
                        cv.wait(timeout=0.1)
                    slot = slots[si]
                    slot["state"] = "in_use"
                    payload = slot["payload"]
                    assert payload is not None
                    _trace_locked("in_use", si, b)
                    wait_s += time.perf_counter() - t_wait
                lv = self._level_of(b)
                n_tiles = info.nrows // geom.chunks
                tc0 = time.perf_counter()
                self.consumer.consume(b, info.start_row, n_tiles, lv, payload)
                consume_s += time.perf_counter() - tc0
                live += payload.nbytes
                peak_live = max(peak_live, live)
                level_rows.setdefault(lv, {"blocks": 0, "rows": 0, "tiles": 0, "payload_bytes": 0})
                level_rows[lv]["blocks"] += 1
                level_rows[lv]["rows"] += info.nrows
                level_rows[lv]["tiles"] += n_tiles
                level_rows[lv]["payload_bytes"] += payload.nbytes
                consumed += 1
                # release the payload only after the consumer is done with it
                self.materializer.release(payload)
                released += payload.nbytes
                live -= payload.nbytes
                with cv:
                    slot["payload"] = None
                    slot["block"] = None
                    slot["state"] = "empty"
                    _trace_locked("empty", si, b)
                    cv.notify_all()
        finally:
            with cv:
                shared["stop"] = True
                cv.notify_all()
            thread.join(timeout=10.0)
            if thread.is_alive():  # pragma: no cover
                raise RuntimeError("producer thread did not stop")
        total_s = time.perf_counter() - t_total
        stats_after = asdict(self.store.stats)
        rss1 = process_memory()
        producer_busy = shared_times["read_s"] + shared_times["expand_s"]
        stats["timing"] = {
            "total_s": total_s,
            "setup_s": preload_s,
            "preload_s": preload_s,
            "read_s": shared_times["read_s"],
            "expand_s": shared_times["expand_s"],
            "consume_s": consume_s,
            "wait_s": wait_s,
            "stall_fraction": (wait_s / total_s) if total_s > 0 else 0.0,
            "cold_start_s": shared_times["cold_start_s"],
            "producer_busy_s": producer_busy,
            "overlap_gain_s": (producer_busy + consume_s + preload_s) - total_s,
        }
        stats["io"] = {
            "preload_bytes": preload_bytes,
            "disk_read_bytes": stats_after["bytes_disk"] - stats_before["bytes_disk"],
            "host_read_bytes": stats_after["bytes_memory"] - stats_before["bytes_memory"],
            "mmap_bytes": stats_after["bytes_mmap"] - stats_before["bytes_mmap"],
            "expanded_bytes": self.materializer.expanded_bytes,
            "released_bytes": released,
            "live_payload_bytes_end": live,
        }
        stats["memory"] = {
            "resident_tier": "streaming",
            "resident_bytes": 0,
            "host_buffer_bytes": sum(len(s["raw"]) for s in slots),
            "pinned_bytes": sum(len(s["raw"]) for s in slots if s["raw"].pinned),
            "raw_buffer_bytes": sum(len(s["raw"]) for s in slots),
            "peak_live_payload_bytes": peak_live,
            "rss_before": rss0,
            "rss_after": rss1,
            "peak_rss": process_memory(),
        }
        stats["materializer_stats"] = {
            "expanded_blocks": self.materializer.expanded_blocks,
            "expanded_bytes": self.materializer.expanded_bytes,
            "peak_live_bytes": self.materializer.peak_live_bytes,
        }
        stats["levels"] = level_rows
        stats["trace"] = self.trace if self.trace_on else None
        stats["consumed_blocks"] = consumed
        return stats

    def _level_summary(self, payloads: list[tuple[int, int, int, int, Payload]]) -> dict:
        out: dict[int, dict] = {}
        for _b, _start, n_tiles, lv, payload in payloads:
            e = out.setdefault(lv, {"blocks": 0, "rows": 0, "tiles": 0, "payload_bytes": 0})
            e["blocks"] += 1
            e["rows"] += payload.nrows
            e["tiles"] += n_tiles
            e["payload_bytes"] += payload.nbytes
        return out
