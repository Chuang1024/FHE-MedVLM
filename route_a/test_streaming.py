"""Offline tests for the CKKStream-style compact coefficient module.

No checkpoint, CUDA, OpenFHE or Perseus binding is required.  Files are created
under ``route_a/.cache`` (gitignored, inside the workspace) so the Windows DSH
sandbox never depends on the system temp directory.  Perseus' eager API is
exercised through a duck-typed fake that mirrors the pinned commit's call
sequence (``mult_coeff_sum``, ``store_coeff_pts`` / ``mult_coeff_sum_stored`` /
``erase_pts``, ``rotate_and_sum``, ``add_pt``).
"""
from __future__ import annotations

import gc
import io
import json
import os
import struct
import tempfile
import threading
import time
import unittest
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from . import streaming as S
from .coefficients import compile_stream, decode, quant_reference, row_type
from .projection import STEPS, STRIDE, bias_tile, chunks, encode_input, lanes, reference, tiles
from .weights import SPECS

CACHE = Path(__file__).resolve().parent / ".cache"


@contextmanager
def workdir():
    CACHE.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=CACHE, prefix="stream-test-") as d:
        yield Path(d)


class Fixture:
    """Same shape as the real WeightRows, small channel count."""

    def __init__(self, stage: str, channels: int = 7, seed: int = 11):
        self.stage = stage
        rng = np.random.default_rng(seed)
        self.w = rng.normal(0, 0.01, (channels, SPECS[stage].width))
        self.bias = rng.standard_normal(channels) if stage == "k0" else None

    def get(self, start: int, count: int):
        return self.w[start:start + count]


class FullSynthetic:
    """Full output-channel fixture (1280 x 1176 / 1024 x 5120) at low cost."""

    def __init__(self, stage: str, channels: int, seed: int = 77):
        self.stage = stage
        rng = np.random.default_rng(seed)
        self.w = rng.normal(0, 0.01, (channels, SPECS[stage].width)).astype(np.float32)
        self.bias = rng.standard_normal(channels) if stage == "k0" else None

    def get(self, start: int, count: int):
        return self.w[start:start + count]


def setup_case(stage: str, channels: int = 7, slots: int = 2048, seed: int = 11):
    f = Fixture(stage, channels, seed)
    x = np.random.default_rng(12 + seed).normal(size=588 if stage == "patch" else 5120)[None, :]
    return f, x


def legacy_reference(f: Fixture, x: np.ndarray, slots: int, channels: int, directory: Path):
    path = directory / f"{f.stage}.coeff16"
    compile_stream(path, f, slots, channels)
    return quant_reference(path, x, f, slots, channels), path


# ── fakes used only to exercise bench_streaming.perseus plumbing without a GPU ─────────────────────────────────────
class _FakeCt:
    __slots__ = ("values", "level")

    def __init__(self, values, level=0):
        self.values = np.asarray(values, dtype=np.complex128).copy()
        self.level = int(level)


class _FakeFhe:
    """Duck-typed pinned eager surface: same arithmetic/layout as the fake in the consumer test."""

    def __init__(self, slots: int):
        self.slots = int(slots)
        self.total_bootstraps = 0
        self.calls: list[tuple] = []
        self.stored: dict[str, np.ndarray] = {}
        self.store_calls: list[tuple] = []
        self.erase_calls: list[tuple] = []

    # metadata surface used by the bench / consumer
    @property
    def unit(self) -> int:
        return 2

    @property
    def logN(self) -> int:
        return int(np.log2(self.slots)) + 1

    def level_limit(self) -> int:
        return 46

    def bottom_level(self) -> int:
        return 52

    def encode_like_level(self, ct):
        return (ct.level, 1)

    def encrypt(self, values, level=0, deg=1):
        v = np.asarray(values, dtype=np.complex128).reshape(-1)
        if len(v) > self.slots:
            raise ValueError("too many values")
        out = np.zeros(self.slots, dtype=np.complex128)
        out[:len(v)] = v
        return _FakeCt(out, level)

    @staticmethod
    def _rows(rows):
        a = np.ascontiguousarray(rows, dtype=np.float64)
        if a.ndim != 2:
            raise ValueError("rows must be 2-D")
        return decode(a).real

    def _sum(self, cts, rows):
        w = self._rows(rows)
        if len(cts) != len(w):
            raise ValueError("ct/row mismatch")
        out = np.zeros(self.slots, dtype=np.complex128)
        for ct, row in zip(cts, w):
            out += ct.values * row
        return _FakeCt(out, cts[0].level)

    def mult_coeff_sum(self, cts, rows, tags):
        self.calls.append(("eager", len(cts), tuple(np.asarray(rows).shape)))
        return self._sum(cts, rows)

    def store_coeff_pts(self, name, rows, level):
        a = np.ascontiguousarray(rows, dtype=np.float64)
        self.calls.append(("store", name, a.shape, int(level)))
        self.store_calls.append((name, int(level), a.shape[0]))
        for i, row in enumerate(a):
            key = f"{name}#{i}"
            if key in self.stored:
                raise KeyError(f"duplicate store key {key}")
            self.stored[key] = row.copy()
        return a.shape[0]

    def mult_coeff_sum_stored(self, cts, name):
        rows = []
        for i in range(len(cts)):
            key = f"{name}#{i}"
            if key not in self.stored:
                raise KeyError(key)
            rows.append(self.stored[key])
        self.calls.append(("stored", name, len(rows)))
        return self._sum(cts, np.stack(rows))

    def erase_pts(self, keys):
        self.calls.append(("erase", tuple(keys)))
        self.erase_calls.append(tuple(keys))
        n = 0
        for key in keys:
            if key in self.stored:
                del self.stored[key]
                n += 1
        return n

    def rotate_and_sum(self, y, start, stop):
        z = y.values.copy()
        g = start
        while g < stop:
            z = z + np.roll(z, -g)
            g *= 2
        return _FakeCt(z, y.level)

    def add_pt(self, y, bias):
        return _FakeCt(y.values + np.asarray(bias, dtype=np.float64), y.level)

    def decrypt_slots_complex(self, y):
        return y.values


class _FakeConfig:
    def __getitem__(self, name: str):
        if name == "chain.preset":
            return "n32"
        raise KeyError(name)


class _FakeSession:
    def __init__(self, pc, pool, pt_slots):
        self.pc = pc
        self.pool = pool
        self.pt_slots = pt_slots
        self.fhe = _FakeFhe(pc.slots)
        self.mem_report = "fake session"
        self.origin = "generated keys (fake)"

    def complete_setup(self):
        return self

    def arena_usage(self):
        return (0, 0)

    def setup_seconds(self):
        return (0.0, 0.0)

    def n_keys(self):
        return 0

    def close(self):
        pass


class _FakePc:
    chain = "n32"

    class Config:
        @staticmethod
        def preset(name):
            return _FakeConfig()

    class KeySource:
        @staticmethod
        def generate(steps, seed=None):
            return {"steps": list(steps), "seed": seed}

    def __init__(self, slots: int = 2048):
        self.slots = int(slots)
        self.sessions: list[_FakeSession] = []

    def Session(self, cfg, keys, pool=256, pt_slots=256, encode_threads=4, **kwargs):
        sess = _FakeSession(self, pool, pt_slots)
        self.sessions.append(sess)
        return sess

    @staticmethod
    def chain_limbs(preset=None):
        return 54

    @staticmethod
    def top_limb(level):
        return 53 - int(level)


def write_synthetic_bf16_store(directory: Path) -> None:
    """Full-size BF16 files for the bench's --no-verify path (values are synthetic)."""
    rng = np.random.default_rng(99)
    for stage in ("patch", "k0"):
        spec = SPECS[stage]
        w = rng.normal(0, 0.01, (spec.out, spec.width)).astype(np.float32)
        bias = rng.standard_normal(spec.out).astype(np.float32) if spec.has_bias else None

        def bf16(a):
            u = np.asarray(a, dtype="<f4").view("<u4").astype(np.uint64)
            u = u + 0x7FFF + ((u >> 16) & 1)
            return (u >> 16).astype("<u2")

        parts = []
        if bias is not None:
            parts.append(bf16(bias).tobytes())
        parts.append(bf16(w).tobytes())
        data = b"".join(parts)
        if len(data) != spec.nbytes:
            raise AssertionError((len(data), spec.nbytes))
        (directory / f"{stage}.bf16").write_bytes(data)


class StreamingTest(unittest.TestCase):
    # ── geometry and estimators ──────────────────────────────────────────────────────────────────────────────────
    def test_full_shape_geometry_and_estimates(self):
        for stage, expected_rows, expected_blocks, payload, container in (
            ("patch", 40, 40, 5_242_960, 5_271_552),
            ("k0", 160, 32, 20_971_840, 20_996_096),
        ):
            with self.subTest(stage=stage):
                g = S.compact_geometry(stage, S.DEFAULT_SLOTS)
                self.assertEqual(g.rows, expected_rows)
                self.assertEqual(g.n_blocks, expected_blocks)
                self.assertEqual(g.compact_payload_bytes, payload)
                self.assertEqual(S.container_bytes(g), container)
                self.assertEqual(S.compact_geometry(stage, S.LEGACY_SLOTS).rows,
                                 320 if stage == "patch" else 1280)
                est = S.estimate_projection(stage, actual_store_bytes=container)
                self.assertEqual(est["compact_file_bytes_estimate"], container)
                self.assertEqual(est["compact_file_bytes_actual"], container)
                self.assertEqual(est["compact_payload_bytes"], payload)
                self.assertEqual(est["compact_overhead_bytes"], container - payload)
                # existing coeff16 files from the README (4096 slots)
                self.assertEqual(est["coeff16_file_bytes_slots4096"],
                                 5_243_520 if stage == "patch" else 20_974_080)
                self.assertEqual(est["coeff16_file_bytes_this_slots"],
                                 5_242_960 if stage == "patch" else 20_971_840)
                by_level = {r["level"]: r for r in est["levels"]}
                self.assertEqual(by_level[0]["limbs"], 54)
                self.assertEqual(by_level[46]["limbs"], 8)
                rns0 = expected_rows * 54 * 2 * S.DEFAULT_SLOTS * 4
                self.assertEqual(by_level[0]["resident_rns_peak_bytes"], rns0)
                self.assertEqual(by_level[0]["device_int16_patch_upload_bytes"], payload)
                self.assertEqual(by_level[0]["eager_host_expanded_upload_bytes"], rns0)
                self.assertAlmostEqual(by_level[0]["pcie_ratio_host_expanded_over_int16"], rns0 / payload)
                self.assertGreater(est["compact_vs_coeff16_this_slots"], 1.0)
                self.assertLess(est["compact_vs_coeff16_this_slots"], 1.01)
                self.assertGreater(est["compact_vs_bf16"], 1.0)
        with self.assertRaises(ValueError):
            S.compact_geometry("patch", 1000)
        with self.assertRaises(ValueError):
            S.compact_geometry("patch", 4096, 0)
        with self.assertRaises(ValueError):
            S.compact_geometry("patch", 4096, 1281)
        with self.assertRaises(ValueError):
            S.compact_geometry("patch", 4096, 7, tiles_per_block=0)

    def test_chain_helpers(self):
        self.assertEqual(S.chain_limbs(0), 54)
        self.assertEqual(S.chain_limbs(24), 30)
        self.assertEqual(S.chain_limbs(46), 8)
        self.assertEqual(S.chain_spec(24)["limbs"], 30)
        with self.assertRaises(ValueError):
            S.chain_limbs(53)
        with self.assertRaises(ValueError):
            S.chain_limbs(25)  # off the unit-2 grid

    # ── container compatibility, mmap/pread, corruption ──────────────────────────────────────────────────────────
    def test_store_compat_sources_and_corruption(self):
        for stage in ("patch", "k0"):
            channels, slots = 7, 2048
            with self.subTest(stage=stage), workdir() as d:
                f, x = setup_case(stage, channels, slots)
                path = d / f"{stage}.ckkc"
                summary = S.write_compact(path, f, slots=slots, channels=channels, weight_digest=None)
                self.assertEqual(summary["size"], S.container_bytes(S.compact_geometry(stage, slots, channels)))
                self.assertEqual(path.stat().st_size, summary["size"])
                self.assertEqual(summary["meta"]["rows"], 4 if stage == "patch" else 20)
                # bit-identical to the legacy coeff16 stream (same compress/expand quantisation)
                legacy = d / "legacy"
                compile_stream(legacy, f, slots, channels)
                # read the legacy file in one go: no memmap kept open, so Windows temp cleanup is safe
                legacy_bytes = legacy.read_bytes()
                records = np.frombuffer(legacy_bytes, dtype=row_type(slots),
                                        count=summary["meta"]["rows"])
                store = S.CompactStore(path)
                try:
                    self.assertEqual(store.payload_sha256, summary["payload_sha256"])
                    self.assertTrue(store.verify_payload())
                    # all rows in tile-major/chunk-minor order
                    rows = [b for b in store.iter_blocks(source="mmap")]
                    self.assertEqual(sum(b.nrows for b in rows), len(records))
                    for band in rows:
                        for j in range(band.nrows):
                            r = band.start_row + j
                            np.testing.assert_array_equal(band.exponents[j], records[r]["exponent"])
                            np.testing.assert_array_equal(band.coeffs[j], records[r]["poly"])
                        del band
                    del rows
                    # each source path reads and counts exactly the payload bytes
                    for source, counter in (("mmap", "bytes_mmap"), ("pread", "bytes_disk")):
                        before = getattr(store.stats, counter)
                        block = store.read_block(0, source=source)
                        self.assertEqual(block.expand().shape, (block.nrows, 2 * slots))
                        self.assertEqual(getattr(store.stats, counter) - before, block.nbytes)
                        del block
                    # read into a numpy buffer as a pinned staging buffer would be
                    buf = np.zeros(store.blocks_info[0].nbytes, dtype=np.uint8)
                    block = store.read_block_into(0, buf, source="mmap")
                    np.testing.assert_array_equal(block.coeffs[0], records[0]["poly"])
                    del block, buf, records, legacy_bytes
                    # in-memory container is byte-identical to the file
                    bio = io.BytesIO()
                    S.write_compact(bio, f, slots=slots, channels=channels)
                    raw = bio.getvalue()
                    self.assertEqual(raw, path.read_bytes())
                    mem = S.CompactStore(data=raw)
                    self.assertEqual(mem.blocks_info[0].nbytes, store.blocks_info[0].nbytes)
                    b0 = mem.read_block(0)
                    self.assertEqual(b0.nrows, store.blocks_info[0].nrows)
                    self.assertEqual(mem.stats.bytes_memory, b0.nbytes)
                    del b0
                    mem.close()
                finally:
                    store.close()
                    del store
                gc.collect()
                # corruption is caught by the block CRC and the payload digest
                good = path.read_bytes()
                entry = summary["index"][0]
                bad = bytearray(good)
                bad[entry["offset"] + 3] ^= 0xFF
                bad_path = d / "bad.ckkc"
                bad_path.write_bytes(bytes(bad))
                bad_store = S.CompactStore(bad_path)
                try:
                    with self.assertRaises(S.CorruptionError):
                        bad_store.read_block(0, verify_crc=True, source="pread")
                    self.assertFalse(bad_store.verify_payload())
                finally:
                    bad_store.close()
                    del bad_store
                # bad magic / truncation are refused on open
                for mutated in (b"X" + good[1:], good[:200]):
                    p = d / "mutated.ckkc"
                    p.write_bytes(mutated)
                    with self.assertRaises(S.CorruptionError):
                        S.CompactStore(p)
                # reuse / rebuild semantics
                reused = S.ensure_compact_store(path, f, slots=slots, channels=channels)
                self.assertTrue(reused["reused"])
                self.assertEqual(reused["size"], summary["size"])
                with self.assertRaises(ValueError):
                    S.ensure_compact_store(path, f, slots=slots, channels=6)
                rebuilt = S.ensure_compact_store(path, f, slots=slots, channels=channels, overwrite=True)
                self.assertFalse(rebuilt["reused"])
                gc.collect()

    # ── exact expansion, RNS residues, cache identity, audit ─────────────────────────────────────────────────────
    def test_expansion_rounding_rns_and_cache_key(self):
        coeffs = np.array([[0, 1, -1, 3, 16384, -16384, 32767, -32768]], dtype=np.int16)
        exps = np.array([2], dtype=np.int16)
        got = S.expand_rows(coeffs, exps)
        np.testing.assert_allclose(got, np.ldexp(coeffs.astype(np.float64), -2), rtol=0, atol=0)
        # exact in float32 for int16 inputs too
        np.testing.assert_array_equal(S.expand_rows(coeffs, exps, np.float32), got.astype(np.float32))
        # half-even vs half-away on exact ties
        ties = np.array([[1, 3, -1, -3, 5, -5]], dtype=np.int16)
        x = S.expand_rows(ties, np.array([0], dtype=np.int16)) * 0.5
        even = S.to_level_int_rows(ties, np.array([0], dtype=np.int16), 0.5, rounding="half_even")
        away = S.to_level_int_rows(ties, np.array([0], dtype=np.int16), 0.5, rounding="half_away")
        np.testing.assert_array_equal(even, np.rint(x).astype(np.int64))
        np.testing.assert_array_equal(even, np.array([[0, 2, 0, -2, 2, -2]]))
        np.testing.assert_array_equal(away, np.array([[1, 2, -1, -2, 3, -3]]))
        # arbitrary scale equals an independent Python computation
        scale = 1.234567890123
        got_int = S.to_level_int_rows(coeffs, exps, scale)
        want = np.rint(np.ldexp(coeffs.astype(np.float64), -2) * scale).astype(np.int64)
        np.testing.assert_array_equal(got_int, want)
        with self.assertRaises(OverflowError):
            S.to_level_int_rows(np.array([[32767]], dtype=np.int16), np.array([0], dtype=np.int16), 2.0 ** 50)
        with self.assertRaises(ValueError):
            S.to_level_int_rows(coeffs, exps, -1.0)
        # RNS residues match Python modulo, per limb, both word sizes
        primes = [17, 97, 65537]
        rns = S.to_rns_rows(got_int, primes, word_bytes=4)
        self.assertEqual(rns.dtype, np.uint32)
        self.assertEqual(rns.shape, (1, 3, 8))
        for l, p in enumerate(primes):
            np.testing.assert_array_equal(rns[0, l], (got_int[0] % p).astype(np.uint32))
        rns64 = S.to_rns_rows(got_int, primes, word_bytes=8)
        self.assertEqual(rns64.dtype, np.uint64)
        with self.assertRaises(ValueError):
            S.to_rns_rows(got_int, [], word_bytes=4)
        with self.assertRaises(ValueError):
            S.to_rns_rows(got_int, [0], word_bytes=4)

        channels, slots = 7, 2048
        with workdir() as d:
            f, _ = setup_case("k0", channels, slots)
            path = d / "k0.ckkc"
            S.write_compact(path, f, slots=slots, channels=channels, weight_digest=SPECS["k0"].digest)
            store = S.CompactStore(path)
            try:
                meta = store.meta
                base = S.cache_key(meta, level=24, chain=S.chain_spec(24))
                self.assertEqual(base, S.cache_key(meta, level=24, chain=S.chain_spec(24)))
                variants = {
                    "level": S.cache_key(meta, level=36, chain=S.chain_spec(36)),
                    "ring": S.cache_key(meta, level=24, chain=S.chain_spec(24),
                                        ring={"frames": 2, "tiles_per_block": 1}),
                    "chain": S.cache_key(meta, level=24, chain=S.chain_spec(24, {"n_q": 53, "unit": 2})),
                    "quant": S.cache_key(meta, level=24, chain=S.chain_spec(24),
                                         quant={"kind": "int8_block"}),
                    "layout": S.cache_key(meta, level=24, chain=S.chain_spec(24),
                                          layout={"lanes": 1}),
                    "extra_layer": S.cache_key(meta, level=24, chain=S.chain_spec(24),
                                               extra={"layer": "model.layers.1.self_attn.k_proj"}),
                }
                for name, key in variants.items():
                    self.assertNotEqual(base, key, name)
                # weight digest and payload digest are part of the identity
                m2 = json.loads(json.dumps(meta))
                m2["source"]["sha256"] = "0" * 64
                self.assertNotEqual(base, S.cache_key(m2, level=24, chain=S.chain_spec(24)))
                m3 = json.loads(json.dumps(meta))
                m3["payload_sha256"] = "f" * 64
                self.assertNotEqual(base, S.cache_key(m3, level=24, chain=S.chain_spec(24)))
                self.assertEqual(meta["source"]["sha256"], SPECS["k0"].digest)
                # materializers: byte volumes and release
                for kind, extra in (("coeff64", {}), ("coeff32", {}),
                                    ("ints", {"scale": 2.0 ** 40}),
                                    ("rns", {"scale": 2.0 ** 40, "primes": primes})):
                    m = S.LevelMaterializer(store, kind=kind, level=24, chain=S.chain_spec(24), **extra)
                    block = store.read_block(0)
                    payload = m.expand(block, 24)
                    n = block.nrows * 2 * slots
                    want_bytes = n * (8 if kind in ("coeff64", "ints") else 4) if kind != "rns" else n * 3 * 4
                    self.assertEqual(payload.nbytes, want_bytes, kind)
                    self.assertEqual(payload.nrows, block.nrows)
                    self.assertEqual(payload.level, 24)
                    self.assertEqual(payload.cache_key, base)
                    self.assertTrue(payload.alive)
                    m.release(payload)
                    self.assertFalse(payload.alive)
                    self.assertEqual(m.peak_live_bytes, want_bytes)
                    del block
                with self.assertRaises(ValueError):
                    S.LevelMaterializer(store, kind="ints", level=24).expand(store.read_block(0))
                with self.assertRaises(ValueError):
                    S.LevelMaterializer(store, kind="rns", level=24, scale=1.0).expand(store.read_block(0))
            finally:
                store.close()
                del store
            gc.collect()

    def test_audit_scales(self):
        for stage in ("patch", "k0"):
            with self.subTest(stage=stage), workdir() as d:
                channels, slots = 7, 2048
                f, _ = setup_case(stage, channels, slots)
                # 11 per block? channels=7, lanes=2 -> 4 tiles; audit reads the public tiles
                audit = S.audit_scales(f, slots, channels)
                self.assertEqual(audit["N"], 2 * slots)
                self.assertEqual(audit["rows"], 4 if stage == "patch" else 20)
                self.assertGreater(audit["rho_min"], 0)
                self.assertIsNotNone(audit["l_acc"])
                self.assertGreaterEqual(audit["per_row_exponent_min"], 0)
                self.assertLessEqual(audit["per_row_exponent_min"], audit["per_row_exponent_max"])
                self.assertEqual(audit["l_range_fixed"], audit["per_row_exponent_min"])
                fixed = audit["fixed_exponents"][0]
                self.assertTrue(fixed["feasible"])
                self.assertEqual(fixed["exponent"], audit["l_range_fixed"])
                self.assertLess(audit["per_row_quant_rel_rms"], 1e-3)
                self.assertEqual(sum(audit["per_row_exponent_histogram"].values()), audit["rows"])
                del f
                gc.collect()

    # ── scheduler strategies and counters ────────────────────────────────────────────────────────────────────────
    def test_cpu_strategies_match_and_counters(self):
        for stage in ("patch", "k0"):
            channels, slots = 7, 2048
            with self.subTest(stage=stage), workdir() as d:
                f, x = setup_case(stage, channels, slots)
                expected, legacy = legacy_reference(f, x, slots, channels, d)
                path = d / f"{stage}.ckkc"
                S.write_compact(path, f, slots=slots, channels=channels)
                nbytes_payload = S.compact_geometry(stage, slots, channels).compact_payload_bytes
                rows = S.compact_geometry(stage, slots, channels).rows
                expanded = rows * 2 * slots * 8
                results = {}
                for prefetch in (True, False):
                    for mode in ("resident", "host", "nvme"):
                        store = S.CompactStore(path)
                        try:
                            if mode == "resident":
                                consumer = S.SlotLinearConsumer(stage, slots, channels, x, f.bias)
                                sched = S.StreamScheduler(
                                    store, consumer, mode="resident", prefetch=prefetch,
                                    materializer=S.LevelMaterializer(store, kind="coeff64", level=24), level=24)
                            else:
                                consumer = S.SlotLinearConsumer(stage, slots, channels, x, f.bias)
                                sched = S.StreamScheduler(
                                    store, consumer, mode=mode, prefetch=prefetch, buffers=2,
                                    pinned=False, verify_crc=True,
                                    materializer=S.LevelMaterializer(store, kind="coeff64", level=24), level=24)
                            stats = sched.run()
                            got = consumer.finish()
                            del consumer
                            results[(mode, prefetch)] = got
                            np.testing.assert_allclose(got, expected, rtol=0, atol=1e-10,
                                                       err_msg=f"{stage} {mode} prefetch={prefetch}")
                            # 15-bit coefficient quantisation is far below this loose BF16 tolerance
                            ref = reference(x, f, channels)
                            if stage == "patch":
                                np.testing.assert_allclose(got, ref, rtol=1e-4, atol=0.01)
                            else:
                                np.testing.assert_allclose(got, ref, rtol=1e-4, atol=0.05)
                            self.assertEqual(stats["n_blocks"], S.compact_geometry(stage, slots, channels).n_blocks)
                            self.assertEqual(sum(v["rows"] for v in stats["levels"].values()), rows)
                            self.assertEqual(stats["io"]["expanded_bytes"], expanded)
                            self.assertEqual(stats["io"]["released_bytes"], expanded)
                            self.assertEqual(stats["io"]["live_payload_bytes_end"], 0)
                            self.assertEqual(stats["materializer_stats"]["expanded_bytes"], expanded)
                            self.assertGreater(stats["timing"]["total_s"], 0)
                            if mode == "resident":
                                self.assertEqual(stats["memory"]["resident_bytes"], expanded)
                                self.assertEqual(stats["timing"]["wait_s"], 0.0)
                                self.assertEqual(stats["timing"]["consume_s"] > 0, True)
                                setup_bytes = (stats["io"]["disk_read_bytes"] + stats["io"]["host_read_bytes"]
                                               + stats["io"]["mmap_bytes"])
                                self.assertEqual(setup_bytes, nbytes_payload)
                                self.assertEqual(stats["io"]["preload_bytes"], 0)
                            elif mode == "host":
                                self.assertEqual(stats["io"]["preload_bytes"], path.stat().st_size)
                                self.assertEqual(stats["io"]["host_read_bytes"], nbytes_payload)
                                self.assertEqual(stats["io"]["disk_read_bytes"], 0)
                                self.assertEqual(stats["io"]["mmap_bytes"], 0)
                                self.assertEqual(stats["memory"]["host_buffer_bytes"], 2 * max(
                                    b.nbytes for b in store.blocks_info))
                                self.assertEqual(stats["memory"]["pinned_bytes"], 0)
                            else:
                                self.assertEqual(stats["io"]["preload_bytes"], 0)
                                self.assertEqual(stats["io"]["disk_read_bytes"], nbytes_payload)
                                self.assertEqual(stats["io"]["host_read_bytes"], 0)
                                self.assertEqual(stats["io"]["mmap_bytes"], 0)
                                self.assertEqual(stats["memory"]["host_buffer_bytes"], 2 * max(
                                    b.nbytes for b in store.blocks_info))
                            if not prefetch:
                                self.assertEqual(stats["timing"]["wait_s"], 0.0)
                                self.assertEqual(stats["timing"]["overlap_gain_s"], 0.0)
                            else:
                                self.assertGreaterEqual(stats["timing"]["stall_fraction"], 0.0)
                                self.assertLessEqual(stats["timing"]["stall_fraction"], 1.0)
                            if mode != "resident":
                                self.assertEqual(stats["consumed_blocks"], stats["n_blocks"])
                            del stats
                        finally:
                            store.close()
                            del store
                        gc.collect()
                for key, got in results.items():
                    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-10, err_msg=str(key))
                del expected, results
                gc.collect()

    def test_scheduler_trace_overlap_serial_and_exception(self):
        stage, channels, slots = "patch", 15, 2048   # lanes=2 -> 8 tiles/blocks
        with workdir() as d:
            f, _ = setup_case(stage, channels, slots, seed=33)
            path = d / "patch.ckkc"
            S.write_compact(path, f, slots=slots, channels=channels)
            g = S.compact_geometry(stage, slots, channels)
            payload_total = g.compact_payload_bytes
            probe = S.CompactStore(path)
            max_block = max(b.nbytes for b in probe.blocks_info)
            probe.close()
            del probe

            class Slow(S.SinkConsumer):
                def __init__(self, delay):
                    super().__init__()
                    self.delay = delay

                def consume(self, block_index, start_row, n_tiles, level, payload):
                    time.sleep(self.delay)
                    super().consume(block_index, start_row, n_tiles, level, payload)

            store = S.CompactStore(path)
            try:
                slow = Slow(0.03)
                sched = S.StreamScheduler(store, slow, mode="host", buffers=2, prefetch=True,
                                          pinned=False, trace=True)
                stats = sched.run()
                trace = stats["trace"]
                self.assertIsNotNone(trace)
                # replay the slot state machine
                self.assertEqual(slow.blocks, g.n_blocks)
                active = {"loading": 0, "ready": 0, "in_use": 0}
                slot_state = {i: "empty" for i in range(2)}
                per_block = {b: [] for b in range(g.n_blocks)}
                for ev in trace:
                    key = ev["event"]
                    si = ev["slot"]
                    per_block[ev["block"]].append(key)
                    if key == "loading":
                        self.assertEqual(slot_state[si], "empty")
                        slot_state[si] = "loading"
                        active["loading"] += 1
                    elif key == "ready":
                        self.assertEqual(slot_state[si], "loading")
                        slot_state[si] = "ready"
                        active["loading"] -= 1
                        active["ready"] += 1
                    elif key == "in_use":
                        self.assertEqual(slot_state[si], "ready")
                        slot_state[si] = "in_use"
                        active["ready"] -= 1
                        active["in_use"] += 1
                    else:
                        self.assertEqual(key, "empty")
                        self.assertEqual(slot_state[si], "in_use")
                        slot_state[si] = "empty"
                        active["in_use"] -= 1
                    self.assertLessEqual(sum(active.values()), 2)
                self.assertEqual(sum(active.values()), 0)
                for b, events in per_block.items():
                    self.assertEqual(events, ["loading", "ready", "in_use", "empty"], b)
                # at least one block was prefetched while the previous one was still being consumed
                ready_t = {ev["block"]: ev["t"] for ev in trace if ev["event"] == "ready"}
                empty_t = {ev["block"]: ev["t"] for ev in trace if ev["event"] == "empty"}
                self.assertTrue(any(ready_t[b + 1] < empty_t[b] for b in range(g.n_blocks - 1)))
                self.assertEqual(stats["io"]["host_read_bytes"], payload_total)
                self.assertEqual(stats["io"]["live_payload_bytes_end"], 0)
                self.assertEqual(stats["consumed_blocks"], g.n_blocks)
                max_expanded = max(b.nrows for b in store.blocks_info) * 2 * slots * 8
                self.assertLessEqual(stats["materializer_stats"]["peak_live_bytes"], 2 * max_expanded)
                self.assertGreaterEqual(stats["materializer_stats"]["peak_live_bytes"], max_expanded)
                # serial baseline: no overlap, and empty(b) precedes loading(b+1)
                slow2 = Slow(0.005)
                sched2 = S.StreamScheduler(store, slow2, mode="host", buffers=2, prefetch=False,
                                           pinned=False, trace=True)
                stats2 = sched2.run()
                events = stats2["trace"]
                order = [(ev["event"], ev["block"]) for ev in events]
                for b in range(g.n_blocks - 1):
                    self.assertLess(order.index(("empty", b)), order.index(("loading", b + 1)))
                self.assertEqual(stats2["timing"]["wait_s"], 0.0)
                self.assertEqual(stats2["timing"]["overlap_gain_s"], 0.0)
                del slow, slow2, stats, stats2, trace, events, order
                gc.collect()
                # a consumer failure stops the producer and propagates
                class Boom(S.SinkConsumer):
                    def consume(self, block_index, start_row, n_tiles, level, payload):
                        if block_index == 1:
                            raise RuntimeError("boom")
                        super().consume(block_index, start_row, n_tiles, level, payload)

                sched3 = S.StreamScheduler(store, Boom(), mode="host", buffers=2, prefetch=True)
                with self.assertRaises(RuntimeError):
                    sched3.run()
            finally:
                store.close()
                del store
            gc.collect()

    # ── Perseus adapter against a fake of the pinned eager API ───────────────────────────────────────────────────
    def test_perseus_consumer_against_fake_eager_api(self):
        class FakeCt:
            __slots__ = ("values", "level")

            def __init__(self, values, level=0):
                self.values = np.asarray(values, dtype=np.complex128).copy()
                self.level = int(level)

        class FakeFhe:
            """Call sequence of the pinned Perseus eager surface (duck-typed)."""

            def __init__(self, slots):
                self.slots = int(slots)
                self.total_bootstraps = 0
                self.calls = []
                self.stored = {}
                self.store_calls = []
                self.erase_calls = []

            def encode_like_level(self, ct):
                return (ct.level, 1)

            @staticmethod
            def _rows(rows):
                a = np.ascontiguousarray(rows, dtype=np.float64)
                if a.ndim != 2:
                    raise ValueError("rows must be 2-D")
                return decode(a).real

            def _sum(self, cts, rows):
                w = self._rows(rows)
                if len(cts) != len(w):
                    raise ValueError("ct/row mismatch")
                out = np.zeros(self.slots, dtype=np.complex128)
                for ct, row in zip(cts, w):
                    out += ct.values * row
                return FakeCt(out, cts[0].level)

            def mult_coeff_sum(self, cts, rows, tags):
                self.calls.append(("eager", len(cts), tuple(np.asarray(rows).shape)))
                return self._sum(cts, rows)

            def store_coeff_pts(self, name, rows, level):
                a = np.ascontiguousarray(rows, dtype=np.float64)
                self.calls.append(("store", name, a.shape, int(level)))
                self.store_calls.append((name, int(level), a.shape[0]))
                for i, row in enumerate(a):
                    key = f"{name}#{i}"
                    if key in self.stored:
                        raise KeyError(f"duplicate store key {key}")
                    self.stored[key] = row.copy()
                return a.shape[0]

            def mult_coeff_sum_stored(self, cts, name):
                rows = []
                for i in range(len(cts)):
                    key = f"{name}#{i}"
                    if key not in self.stored:
                        raise KeyError(key)
                    rows.append(self.stored[key])
                self.calls.append(("stored", name, len(rows)))
                return self._sum(cts, np.stack(rows))

            def erase_pts(self, keys):
                self.calls.append(("erase", tuple(keys)))
                self.erase_calls.append(tuple(keys))
                n = 0
                for key in keys:
                    if key in self.stored:
                        del self.stored[key]
                        n += 1
                return n

            def rotate_and_sum(self, y, start, stop):
                z = y.values.copy()
                g = start
                while g < stop:
                    z = z + np.roll(z, -g)
                    g *= 2
                return FakeCt(z, y.level)

            def add_pt(self, y, bias):
                return FakeCt(y.values + np.asarray(bias, dtype=np.float64), y.level)

            def decrypt_slots_complex(self, y):
                return y.values

        for stage in ("patch", "k0"):
            channels, slots = 7, 2048
            with self.subTest(stage=stage), workdir() as d:
                f, x = setup_case(stage, channels, slots, seed=21)
                expected, _legacy = legacy_reference(f, x, slots, channels, d)
                path = d / f"{stage}.ckkc"
                S.write_compact(path, f, slots=slots, channels=channels)
                bias = f.bias[:channels] if stage == "k0" else None
                xrow = x[0]
                cts = [FakeCt(part.astype(np.complex128), 0) for part in encode_input(xrow, slots)]
                self.assertEqual(len(cts), chunks(stage))
                g = S.compact_geometry(stage, slots, channels)
                # eager through the real scheduler
                fake = FakeFhe(slots)
                consumer = S.PerseusConsumer(fake, stage=stage, slots=slots, channels=channels,
                                             cts=cts, mode="eager", bias=bias)
                self.assertEqual(consumer.level, 0)
                store = S.CompactStore(path)
                try:
                    sched = S.StreamScheduler(store, consumer, mode="host", buffers=2, prefetch=True,
                                              level=consumer.level)
                    stats = sched.run()
                    got = consumer.finish()
                    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-10)
                    self.assertEqual(consumer.calls, g.tiles)
                    self.assertEqual(consumer.tiles, g.tiles)
                    self.assertEqual(consumer.accounting()["calls"], g.tiles)
                    self.assertEqual(consumer.accounting()["bootstrap_delta"], 0)
                    self.assertEqual(stats["io"]["expanded_bytes"], g.rows * 2 * slots * 8)
                    self.assertTrue(all(c[0] == "eager" for c in fake.calls))
                    self.assertEqual(len(fake.calls), g.tiles)
                    # stored: materialize per tile and erase it
                    fake2 = FakeFhe(slots)
                    consumer2 = S.PerseusConsumer(fake2, stage=stage, slots=slots, channels=channels,
                                                  cts=cts, mode="stored", bias=bias)
                    sched2 = S.StreamScheduler(store, consumer2, mode="host", buffers=2, prefetch=True,
                                               level=consumer2.level)
                    sched2.run()
                    got2 = consumer2.finish()
                    np.testing.assert_allclose(got2, expected, rtol=0, atol=1e-10)
                    self.assertEqual(consumer2.calls, g.tiles)
                    self.assertEqual(consumer2.erase_calls, g.tiles)
                    self.assertEqual(fake2.stored, {})
                    self.assertEqual(consumer2.materialized_rows, g.rows)
                    self.assertEqual(len([c for c in fake2.calls if c[0] == "store"]), g.tiles)
                    self.assertEqual(len([c for c in fake2.calls if c[0] == "stored"]), g.tiles)
                    self.assertTrue(all(c[1] == 0 for c in fake2.store_calls))
                    self.assertEqual(fake2.total_bootstraps, 0)
                    # resident: materialize every tile once, consume stored plaintexts, evict at finish
                    fake3 = FakeFhe(slots)
                    consumer3 = S.PerseusConsumer(fake3, stage=stage, slots=slots, channels=channels,
                                                  cts=cts, mode="stored", bias=bias, resident=True)
                    prep = consumer3.prepare_resident(store, source="mmap")
                    self.assertEqual(prep["rows"], g.rows)
                    self.assertEqual(prep["tiles"], g.tiles)
                    self.assertEqual(len(fake3.stored), g.rows)
                    for b in range(g.n_blocks):
                        info = store.blocks_info[b]
                        consumer3.consume(b, info.start_row, info.nrows // g.chunks,
                                          consumer3.level, None)
                    got3 = consumer3.finish(erase_resident=False)
                    np.testing.assert_allclose(got3, expected, rtol=0, atol=1e-10)
                    self.assertEqual(len(fake3.stored), g.rows)
                    self.assertEqual(consumer3.erase_calls, 0)
                    # a second pass over the same resident plaintexts (decode loop warm-up)
                    consumer3.reset_pass()
                    for b in range(g.n_blocks):
                        info = store.blocks_info[b]
                        consumer3.consume(b, info.start_row, info.nrows // g.chunks,
                                          consumer3.level, None)
                    got3b = consumer3.finish(erase_resident=False)
                    np.testing.assert_allclose(got3b, expected, rtol=0, atol=1e-10)
                    self.assertEqual(len(fake3.stored), g.rows)
                    evicted = consumer3.evict_resident()
                    self.assertEqual(evicted, g.rows)
                    self.assertEqual(fake3.stored, {})
                    self.assertEqual(consumer3.erase_calls, 1)
                    self.assertEqual(consumer3.calls, g.tiles)
                    self.assertEqual(consumer3.materialized_rows, g.rows)
                    self.assertEqual(fake3.total_bootstraps, 0)
                    self.assertEqual(len([c for c in fake3.calls if c[0] == "store"]), g.tiles)
                    self.assertEqual(len([c for c in fake3.calls if c[0] == "stored"]), 2 * g.tiles)
                    # contract checks
                    with self.assertRaises(ValueError):
                        S.PerseusConsumer(fake, stage=stage, slots=slots, channels=channels,
                                          cts=cts[:-1], mode="eager")
                    with self.assertRaises(ValueError):
                        S.PerseusConsumer(fake, stage=stage, slots=slots, channels=channels,
                                          cts=cts, mode="eager", resident=True)
                    with self.assertRaises(RuntimeError):
                        S.PerseusConsumer(fake, stage=stage, slots=slots, channels=channels,
                                          cts=cts, mode="stored", resident=True).consume(
                            0, 0, 1, 0, None)
                    del sched, sched2, consumer, consumer2, consumer3, fake, fake2, fake3
                    gc.collect()
                finally:
                    store.close()
                    del store
                    gc.collect()

    # ── benchmark perseus plumbing (fake Perseus module, no GPU) ─────────────────────────────────────────────────
    def test_bench_perseus_plumbing_with_fake_pc(self):
        from . import bench_streaming as bench
        with workdir() as d:
            store = d / "store"
            store.mkdir()
            write_synthetic_bf16_store(store)
            work = d / "work"
            argv = [
                "perseus", "--stage", "both", "--store", str(store), "--work", str(work),
                "--slots", "2048", "--channels", "7",
                "--strategies", "eager,stored,resident,coeff16_current",
                "--reps", "1", "--warmup", "0", "--source", "nvme",
                "--no-verify", "--quiet",
            ]
            args = bench.build_parser().parse_args(argv)
            fake_pc = _FakePc(2048)
            original = bench._perseus_imports
            bench._perseus_imports = lambda: fake_pc
            try:
                report = bench.cmd_perseus(args)
            finally:
                bench._perseus_imports = original
                gc.collect()
            self.assertEqual([p["stage"] for p in report["projections"]], ["patch", "k0"])
            for proj in report["projections"]:
                stage = proj["stage"]
                geom = S.compact_geometry(stage, 2048, 7)
                self.assertEqual(proj["slots"], 2048)
                self.assertEqual(proj["channels"], 7)
                self.assertEqual(proj["rows"], geom.rows)
                self.assertEqual(proj["compact_file_bytes"], S.container_bytes(geom))
                self.assertEqual(proj["legacy_file_bytes"], geom.rows * geom.row_bytes)
                self.assertEqual(proj["chain"]["n_q"], 54)
                self.assertEqual(proj["chain"]["radius"], 2048)
                self.assertEqual(set(proj["strategies"]),
                                 {"eager", "stored", "resident", "coeff16_current"})
                for name, r in proj["strategies"].items():
                    with self.subTest(stage=stage, strategy=name):
                        self.assertTrue(r["verification"]["verified"])
                        self.assertLess(r["verification"]["ckks_error_vs_quant_target"]["max_abs"], 1e-9)
                        acct = r["accounting"]
                        self.assertEqual(acct["limbs"], 54)
                        self.assertEqual(acct["upload_bytes_accounted"], geom.rows * 54 * 2 * 2048 * 4)
                        self.assertEqual(acct["device_int16_patch_upload_counterfactual"],
                                         geom.compact_payload_bytes)
                        self.assertFalse(r["cpu_simulation"])
                        self.assertIn("boundary", r)
                eager = proj["strategies"]["eager"]
                stored = proj["strategies"]["stored"]
                resident = proj["strategies"]["resident"]
                legacy = proj["strategies"]["coeff16_current"]
                self.assertEqual(eager["consumer"]["calls"], geom.tiles)
                self.assertEqual(eager["consumer"]["mode"], "eager")
                self.assertEqual(stored["consumer"]["erase_calls"], geom.tiles)
                self.assertEqual(stored["consumer"]["materialized_rows"], geom.rows)
                self.assertEqual(stored["accounting"]["materialized_rows"], geom.rows)
                self.assertEqual(resident["consumer"]["erase_calls"], 1)
                self.assertEqual(resident["accounting"]["materialized_rows"], geom.rows)
                self.assertEqual(resident["session"]["pt_slots"], geom.rows + 8)
                self.assertGreater(resident["timing"]["materialize_s"], 0)
                self.assertGreater(resident["timing"]["steady_median_s"], 0)
                self.assertGreater(resident["timing"]["cold_total_s"], 0)
                self.assertEqual(legacy["legacy_file_bytes"], proj["legacy_file_bytes"])
                self.assertEqual(legacy["consumer"]["calls"], geom.tiles)
                self.assertIn("gpu_memory", eager)
                self.assertIn("session", eager)
            self.assertGreaterEqual(len(fake_pc.sessions), 4)
            self.assertTrue(any(s.pt_slots == 16 for s in fake_pc.sessions))
            self.assertTrue(any(s.pt_slots == S.compact_geometry("k0", 2048, 7).rows + 8
                                for s in fake_pc.sessions))
            gc.collect()

    # ── process memory helper ────────────────────────────────────────────────────────────────────────────────────
    def test_process_memory_and_host_buffer(self):
        mem = S.process_memory()
        self.assertIsNotNone(mem["rss_bytes"])
        self.assertGreater(mem["rss_bytes"], 1024)
        if mem["peak_rss_bytes"] is not None:
            self.assertGreaterEqual(mem["peak_rss_bytes"], mem["rss_bytes"])
        buf = S.HostBuffer(64, pinned=False)
        self.assertFalse(buf.pinned)
        self.assertEqual(len(buf), 64)
        mv = memoryview(buf.buffer).cast("B")
        mv[:4] = b"abcd"
        self.assertEqual(bytes(mv[:4]), b"abcd")
        # pinned=True falls back cleanly without CUDA/torch; never raises
        buf2 = S.HostBuffer(32, pinned=True)
        self.assertEqual(len(buf2), 32)
        self.assertIsInstance(buf2.pinned, bool)

    # ── full output-channel shapes (synthetic weights) ───────────────────────────────────────────────────────────
    def test_full_shapes_synthetic(self):
        for stage, channels, want_payload in (
            ("patch", 1280, 5_243_520),
            ("k0", 1024, 20_974_080),
        ):
            with self.subTest(stage=stage), workdir() as d:
                f = FullSynthetic(stage, channels)
                path = d / f"{stage}.ckkc"
                summary = S.write_compact(path, f, slots=S.LEGACY_SLOTS, channels=channels,
                                          weight_digest=SPECS[stage].digest)
                geom = S.compact_geometry(stage, S.LEGACY_SLOTS, channels)
                self.assertEqual(geom.rows, 320 if stage == "patch" else 1280)
                self.assertEqual(geom.compact_payload_bytes, want_payload)
                self.assertEqual(summary["size"], S.container_bytes(geom))
                self.assertEqual(path.stat().st_size, summary["size"])
                self.assertEqual(summary["meta"]["rows"], geom.rows)
                self.assertEqual(summary["meta"]["weight_sha256"], SPECS[stage].digest)
                store = S.CompactStore(path)
                try:
                    self.assertEqual(store.geom.rows, geom.rows)
                    self.assertTrue(store.verify_payload())
                    self.assertEqual(store.weight_sha256, SPECS[stage].digest)
                    # IO + accounting through the real scheduler on a full shape (sink consumer)
                    content = d / "full.ckkc"
                    S.ensure_compact_store(content, f, slots=S.LEGACY_SLOTS, channels=channels,
                                           weight_digest=SPECS[stage].digest)
                    self.assertTrue(S.ensure_compact_store(content, f, slots=S.LEGACY_SLOTS,
                                                           channels=channels,
                                                           weight_digest=SPECS[stage].digest)["reused"])
                    est = S.estimate_projection(stage, slots=S.LEGACY_SLOTS, channels=channels,
                                                actual_store_bytes=summary["size"])
                    self.assertEqual(est["compact_container_bytes"], summary["size"])
                    self.assertEqual(est["coeff16_file_bytes_slots4096"], want_payload)
                    self.assertEqual(est["coeff16_file_bytes_this_slots"], want_payload)
                    # estimate's 32768-slot view is the Perseus deployment target
                    est32 = S.estimate_projection(stage)
                    self.assertEqual(est32["rows"], 40 if stage == "patch" else 160)
                    self.assertEqual(est32["compact_payload_bytes"],
                                     5_242_960 if stage == "patch" else 20_971_840)
                finally:
                    store.close()
                    del store
                gc.collect()
                # legacy coeff16 file is exactly the payload bytes at 4096 slots (README figures)
                del f
                gc.collect()

    # ── block container layout invariants ────────────────────────────────────────────────────────────────────────
    def test_container_layout_invariants(self):
        for stage in ("patch", "k0"):
            for tiles_per_block in (1, 2, 4):
                with self.subTest(stage=stage, tiles_per_block=tiles_per_block):
                    g = S.compact_geometry(stage, 2048, channels=7, tiles_per_block=tiles_per_block)
                    self.assertEqual(g.n_blocks, -(-g.tiles // tiles_per_block))
                    self.assertEqual(g.rows, g.tiles * g.chunks)
                    self.assertEqual(S.container_bytes(g) % 512, 0)
                    self.assertGreaterEqual(S.container_bytes(g), g.compact_payload_bytes)
                    self.assertLess(S.container_bytes(g), g.compact_payload_bytes + g.n_blocks * 4096 + 8192)
        with workdir() as d:
            f, _ = setup_case("k0", 7, 2048)
            for tpb in (1, 2, 4):
                p = d / f"k0-{tpb}.ckkc"
                s = S.write_compact(p, f, slots=2048, channels=7, tiles_per_block=tpb)
                self.assertEqual(s["size"], S.container_bytes(S.compact_geometry("k0", 2048, 7, tiles_per_block=tpb)))
                st = S.CompactStore(p)
                try:
                    self.assertEqual(st.geom.tiles_per_block, tpb)
                    self.assertEqual(st.geom.n_blocks, len(st.blocks_info))
                    self.assertEqual(sum(b.nrows for b in st.blocks_info), st.geom.rows)
                    # partial last block is possible when tiles % tpb != 0
                    if st.geom.tiles % tpb:
                        self.assertLess(st.blocks_info[-1].nrows, st.geom.rows_per_block)
                    self.assertTrue(st.verify_payload())
                finally:
                    st.close()
                    del st
            gc.collect()


if __name__ == "__main__":
    unittest.main()
