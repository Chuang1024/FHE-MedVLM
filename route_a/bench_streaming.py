"""Benchmark entry for the CKKStream-style compact coefficient streaming.

Subcommands
-----------
    estimates    theoretical compact / expanded / RNS footprints and I/O (no weights needed)
    audit        CKKStream storage-scale audit + actual compact / coeff16 sizes on real weights
    build        build (or validate) the compact stores for patch and k0
    cpu          offline host scheduler: resident vs host streaming vs NVMe streaming vs legacy coeff16
    perseus      real GPU eager Perseus runs on the pinned commit (lead's server; uses ``perseus._pc``)

Examples
--------
    python -m route_a.bench_streaming estimates
    python -m route_a.bench_streaming audit --store "$STORE_DIR"
    python -m route_a.bench_streaming cpu --store "$STORE_DIR" --isolate
    python -m route_a.bench_streaming perseus --store "$STORE_DIR" --source nvme

The CPU subcommand is a CPU-simulation benchmark: its timings are not GPU
latencies.  The Perseus subcommand runs the real eager GPU operator with a
generated-key debug session (the server decrypts its own test output only to
verify it) and reports NVML memory separately from the layout-accounted bytes.
No private data, keys or weights are written into the repository; everything
goes under ``--work`` (default ``route_a/.cache/streaming``, gitignored).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from . import streaming as S
from .coefficients import compile_stream, quant_reference, stream as legacy_stream
from .projection import STEPS, STRIDE, bias_tile, chunks, encode_input, lanes, make_rgb, patches, reference
from .weights import SPECS, WeightRows

DEFAULT_WORK = Path(__file__).resolve().parent / ".cache" / "streaming"


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def errors(got: np.ndarray, want: np.ndarray) -> dict:
    got = np.asarray(got, dtype=np.float64)
    want = np.asarray(want, dtype=np.float64)
    diff = got - want
    return {"max_abs": float(np.max(np.abs(diff))), "rmse": float(np.sqrt(np.mean(diff ** 2)))}


def median(values: list[float]) -> float | None:
    return float(statistics.median(values)) if values else None


def timing_summary(values: list[float]) -> dict:
    return {
        "values": [float(v) for v in values],
        "median": median(values),
        "min": float(min(values)) if values else None,
        "max": float(max(values)) if values else None,
    }


# ── preparation (weights, compact store, legacy coeff16, input, target) ────────────────────────────────────────────
def load_weights(store_dir: Path, stage: str, *, verify: bool = True) -> WeightRows:
    path = store_dir / f"{stage}.bf16"
    if not path.exists():
        raise FileNotFoundError(
            f"missing {path}; build the public weight cache first: "
            f"python -m route_a.weights --source hf --store {store_dir}")
    spec = SPECS[stage]
    if path.stat().st_size != spec.nbytes:
        raise ValueError(f"{path} has {path.stat().st_size} bytes, expected {spec.nbytes}")
    if verify:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != spec.digest:
            raise ValueError(f"{path} sha256 {digest} != {spec.digest}")
    return WeightRows(store_dir, "bf16", stage)


def compact_path(work: Path, stage: str, slots: int, channels: int, tiles_per_block: int, alignment: int) -> Path:
    return work / "compact" / f"{stage}.s{slots}.c{channels}.t{tiles_per_block}.a{alignment}.ckkc"


def legacy_path(work: Path, stage: str, slots: int, channels: int) -> Path:
    return work / "legacy" / f"{stage}.s{slots}.c{channels}.coeff16"


def make_input(args: argparse.Namespace, stage: str) -> np.ndarray:
    if stage == "patch":
        x = patches(make_rgb(args.side, None), args.side)
        if args.patches is not None:
            if not 1 <= args.patches <= len(x):
                raise ValueError("invalid --patches")
            x = x[:args.patches]
        x = x[:args.inputs]
        return x
    if args.inputs != 1:
        raise ValueError("k0 evaluates one hidden vector; --inputs must be 1")
    if args.native:
        from .demo import load_native
        x, _y = load_native(args.native)
        return x
    return np.random.default_rng(321).standard_normal((1, SPECS["k0"].width))


def prepare_stage(
    args: argparse.Namespace,
    stage: str,
    *,
    slots: int,
    channels: int,
    make_target: bool = True,
    build: bool = True,
) -> dict:
    store_dir = Path(args.store)
    work = Path(args.work)
    weights = load_weights(store_dir, stage, verify=not args.no_verify)
    cpath = compact_path(work, stage, slots, channels, args.tiles_per_block, args.alignment)
    lpath = legacy_path(work, stage, slots, channels)
    compact = None
    if build:
        t0 = time.perf_counter()
        compact = S.ensure_compact_store(
            cpath, weights, stage=stage, slots=slots, channels=channels,
            tiles_per_block=args.tiles_per_block, block_alignment=args.alignment,
            weight_digest=SPECS[stage].digest, overwrite=args.rebuild,
            progress=(lambda m: log(m)) if args.verbose else None)
        compact["build_or_open_s"] = time.perf_counter() - t0
    legacy_s = 0.0
    if make_target:
        if not lpath.exists() or args.rebuild:
            t0 = time.perf_counter()
            if args.verbose:
                log(f"[legacy] writing {lpath} ...")
            lpath.parent.mkdir(parents=True, exist_ok=True)
            compile_stream(lpath, weights, slots, channels)
            legacy_s = time.perf_counter() - t0
        x = make_input(args, stage)
        target = quant_reference(lpath, x, weights, slots, channels)
        base = reference(x, weights, channels)
    else:
        x = target = base = None
    return {
        "stage": stage,
        "slots": slots,
        "channels": channels,
        "x": x,
        "weights": weights,
        "store_dir": store_dir,
        "compact_path": cpath,
        "legacy_path": lpath,
        "compact": compact,
        "compact_size": cpath.stat().st_size,
        "legacy_size": lpath.stat().st_size if lpath.exists() else 0,
        "legacy_s": legacy_s,
        "target": target,
        "base": base,
        "geometry": S.compact_geometry(stage, slots, channels, tiles_per_block=args.tiles_per_block,
                                       block_alignment=args.alignment),
        "tiles_per_block": args.tiles_per_block,
        "alignment": args.alignment,
    }


# ── estimates ─────────────────────────────────────────────────────────────────────────────────────────────────────
def cmd_estimates(args: argparse.Namespace) -> dict:
    stages = ["patch", "k0"] if args.stage == "both" else [args.stage]
    out = {"command": "estimates", "slots": args.slots, "chain": S.DEFAULT_CHAIN, "projections": []}
    for stage in stages:
        channels = SPECS[stage].out if args.channels <= 0 else args.channels
        est = S.estimate_projection(
            stage, slots=args.slots, channels=channels, chain=S.DEFAULT_CHAIN,
            levels=tuple(args.levels), tiles_per_block=args.tiles_per_block,
            block_alignment=args.alignment)
        # the README's CPU coeff16 figures, kept as an explicit cross-check
        est["readme_coeff16_bytes"] = 5_243_520 if stage == "patch" else 20_974_080
        est["readme_note"] = (
            "README coeff16 files were produced at 4096 slots; the Perseus n32 target is 32768 slots. "
            "The payload length is slot-invariant except for the per-row 2-byte exponent.")
        out["projections"].append(est)
    out["boundaries"] = {
        "compact_file_bytes": "computed from the container layout (header 256 B, meta page, index, blocks aligned to --alignment)",
        "rns_bytes": "level-specific plaintext rows = limbs x N x word_bytes (n32 word=4); not measured",
        "device_scratch": "Perseus pinned commit CoeffRowsDevice scratch = COEFF_MAXT(32) x limbs x N x word; "
                          "a terms/limbs-chunked CKKStream kernel would need chunks x limbs x N x word",
        "pcie_upload": "host-expanded eager path uploads limbs x N x word per row; a device int16-expansion "
                       "patch would upload only the compact row (2N+2 bytes)",
        "not_measured": "these are layout calculations, not GPU measurements",
    }
    return out


# ── audit / build ─────────────────────────────────────────────────────────────────────────────────────────────────
def cmd_audit(args: argparse.Namespace) -> dict:
    stages = ["patch", "k0"] if args.stage == "both" else [args.stage]
    slots = args.slots
    channels = None if args.channels <= 0 else args.channels
    out = {"command": "audit", "slots": slots, "projections": []}
    for stage in stages:
        ch = SPECS[stage].out if channels is None else channels
        weights = load_weights(Path(args.store), stage, verify=not args.no_verify)
        audit = S.audit_scales(weights, slots, ch)
        work = Path(args.work)
        cpath = compact_path(work, stage, slots, ch, args.tiles_per_block, args.alignment)
        t0 = time.perf_counter()
        compact = S.ensure_compact_store(
            cpath, weights, stage=stage, slots=slots, channels=ch,
            tiles_per_block=args.tiles_per_block, block_alignment=args.alignment,
            weight_digest=SPECS[stage].digest, overwrite=args.rebuild,
            progress=(lambda m: log(m)) if args.verbose else None)
        build_s = time.perf_counter() - t0
        lpath = legacy_path(work, stage, slots, ch)
        if not lpath.exists() or args.rebuild:
            lpath.parent.mkdir(parents=True, exist_ok=True)
            compile_stream(lpath, weights, slots, ch)
        geom = S.compact_geometry(stage, slots, ch, tiles_per_block=args.tiles_per_block,
                                  block_alignment=args.alignment)
        out["projections"].append({
            "stage": stage,
            "tensor": SPECS[stage].name,
            "slots": slots,
            "channels": ch,
            "rows": geom.rows,
            "bf16_file_bytes": SPECS[stage].nbytes,
            "coeff16_file_bytes_actual": lpath.stat().st_size,
            "coeff16_file_bytes_formula": geom.rows * geom.row_bytes,
            "compact_payload_bytes": geom.compact_payload_bytes,
            "compact_container_bytes_estimated": S.container_bytes(geom),
            "compact_file_bytes_actual": cpath.stat().st_size,
            "compact_meta": {k: compact["meta"].get(k) for k in
                             ("quant", "layout", "exponents", "max_abs_coefficient", "payload_sha256", "weight_sha256")},
            "compact_build_or_open_s": build_s,
            "audit": audit,
        })
        del weights
        gc.collect()
    return out


def cmd_build(args: argparse.Namespace) -> dict:
    stages = ["patch", "k0"] if args.stage == "both" else [args.stage]
    out = {"command": "build", "slots": args.slots, "projections": []}
    for stage in stages:
        ch = SPECS[stage].out if args.channels <= 0 else args.channels
        p = prepare_stage(args, stage, slots=args.slots, channels=ch, make_target=False, build=True)
        out["projections"].append({
            "stage": stage,
            "compact_path": str(p["compact_path"]),
            "compact_size": p["compact_size"],
            "legacy_path": str(p["legacy_path"]),
            "legacy_size": p["legacy_size"],
            "meta": p["compact"]["meta"],
            "geometry": p["compact"]["geometry"],
            "reused": p["compact"].get("reused"),
            "build_or_open_s": p["compact"].get("build_or_open_s"),
        })
        del p
        gc.collect()
    return out


# ── CPU strategies ───────────────────────────────────────────────────────────────────────────────────────────────
def _drop_cache(path: Path) -> bool:
    """Best-effort page-cache drop on Linux; reports whether it was attempted."""
    if not hasattr(os, "posix_fadvise") or not hasattr(os, "POSIX_FADV_DONTNEED"):
        return False
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
        return True
    except OSError:
        return False


def _run_cpu_once(stage: str, slots: int, channels: int, x: np.ndarray, bias: np.ndarray | None,
                  cpath: Path, strategy: str, prefetch: bool, args: argparse.Namespace) -> tuple[np.ndarray, dict]:
    store = S.CompactStore(cpath)
    try:
        g = store.geom
        if strategy == "coeff16_current":
            legacy = legacy_path(Path(args.work), stage, slots, channels)
            consumer = S.SlotLinearConsumer(stage, slots, channels, x, bias)
            t0 = time.perf_counter()
            read_s = expand_s = consume_s = 0.0
            for tile_idx, tile in enumerate(legacy_stream(legacy, stage, slots, channels)):
                tr0 = time.perf_counter()
                rows = np.asarray(tile, dtype=np.float64)
                tr1 = time.perf_counter()
                level = args.level
                payload = S.Payload("coeff64", rows, rows.nbytes, rows.shape[0], rows.shape[1], level)
                tc0 = time.perf_counter()
                consumer.consume(tile_idx, tile_idx * chunks(stage), 1, level, payload)
                tc1 = time.perf_counter()
                read_s += tr1 - tr0
                expand_s += 0.0
                consume_s += tc1 - tc0
            total_s = time.perf_counter() - t0
            got = consumer.finish()
            size = legacy.stat().st_size
            stats = {
                "mode": "coeff16_current",
                "buffers": 1,
                "prefetch": False,
                "pinned": False,
                "source": "mmap",
                "n_blocks": g.n_blocks,
                "n_tiles": g.tiles,
                "n_rows": g.rows,
                "compact_payload_bytes": g.compact_payload_bytes,
                "store_file_bytes": size,
                "timing": {
                    "total_s": total_s, "setup_s": 0.0, "read_s": read_s, "expand_s": expand_s,
                    "consume_s": consume_s, "wait_s": 0.0, "stall_fraction": 0.0,
                    "cold_start_s": None, "producer_busy_s": read_s, "overlap_gain_s": 0.0,
                },
                "io": {
                    "preload_bytes": 0, "disk_read_bytes": 0, "host_read_bytes": 0,
                    "mmap_bytes": size, "expanded_bytes": g.rows * 2 * slots * 8,
                    "released_bytes": g.rows * 2 * slots * 8, "live_payload_bytes_end": 0,
                },
                "memory": {
                    "resident_tier": "legacy_mmap", "resident_bytes": 0, "host_buffer_bytes": 0,
                    "pinned_bytes": 0, "raw_buffer_bytes": 0,
                    "peak_live_payload_bytes": g.chunks * 2 * slots * 8,
                    "rss_before": None, "rss_after": S.process_memory(), "peak_rss": None,
                },
                "materializer_stats": {"expanded_blocks": g.tiles, "expanded_bytes": g.rows * 2 * slots * 8,
                                       "peak_live_bytes": g.chunks * 2 * slots * 8},
                "levels": {args.level: {"blocks": g.n_blocks, "rows": g.rows, "tiles": g.tiles,
                                        "payload_bytes": g.rows * 2 * slots * 8}},
                "consumed_blocks": g.n_blocks,
                "trace": None,
                "legacy_bytes_read_logical": size,
            }
            return got, stats
        consumer = S.SlotLinearConsumer(stage, slots, channels, x, bias)
        materializer = S.LevelMaterializer(
            store, kind="coeff64", level=args.level,
            chain=S.chain_spec(args.level), ring={"frames": 2, "tiles_per_block": args.tiles_per_block})
        if strategy == "resident":
            sched = S.StreamScheduler(store, consumer, mode="resident", prefetch=prefetch,
                                      materializer=materializer, level=args.level, pinned=False,
                                      verify_crc=not args.no_crc)
        elif strategy == "host":
            sched = S.StreamScheduler(store, consumer, mode="host", buffers=2, prefetch=prefetch,
                                      materializer=materializer, level=args.level, pinned=False,
                                      verify_crc=not args.no_crc)
        elif strategy in ("nvme", "nvme_serial"):
            sched = S.StreamScheduler(store, consumer, mode="nvme", buffers=2,
                                      prefetch=(prefetch and strategy != "nvme_serial"),
                                      materializer=materializer, level=args.level, pinned=False,
                                      verify_crc=not args.no_crc)
        else:
            raise ValueError(f"unknown CPU strategy {strategy!r}")
        stats = sched.run()
        got = consumer.finish()
        return got, stats
    finally:
        store.close()
        del store
        gc.collect()


def _cpu_verify(got: np.ndarray, prep: dict, label: str) -> dict:
    x = prep["x"]
    target = prep["target"]
    base = prep["base"]
    if not np.isfinite(got).all():
        raise ArithmeticError(f"{label}: non-finite projection output")
    ck = errors(got, target)
    if not np.allclose(got, target, atol=1e-4, rtol=1e-4):
        raise ArithmeticError(f"{label}: CPU projection mismatch: {ck}")
    return {
        "verified": True,
        "ckks_like_error_vs_quant_target": ck,
        "quant_error_vs_bf16": errors(target, base),
        "total_error_vs_bf16": errors(got, base),
        "target": "route_a.coefficients.quant_reference on the legacy coeff16 container (same payload)",
        "note": "CPU simulation: the target checks layout/quantisation, not CKKS noise.",
    }


def run_cpu_strategy(args: argparse.Namespace, prep: dict, strategy: str) -> dict:
    stage = prep["stage"]
    slots = prep["slots"]
    channels = prep["channels"]
    x = prep["x"]
    cache = 0.0
    if args.cold and strategy in ("nvme", "nvme_serial", "coeff16_current"):
        cache = 1.0  # marker; actual attempted below
        _drop_cache(prep["compact_path"] if strategy != "coeff16_current" else prep["legacy_path"])
    bias = prep["weights"].bias[:channels] if prep["weights"].bias is not None else None
    runs = []
    stats_last = None
    got_last = None
    warmup = args.warmup
    total_runs = warmup + args.reps
    for run_idx in range(total_runs):
        if args.cold and strategy in ("nvme", "nvme_serial", "coeff16_current"):
            _drop_cache(prep["compact_path"] if strategy != "coeff16_current" else prep["legacy_path"])
        if strategy == "coeff16_current":
            prefetch = False
        else:
            prefetch = strategy in ("resident", "host", "nvme")
        got, stats = _run_cpu_once(stage, slots, channels, x, bias, prep["compact_path"],
                                   strategy, prefetch, args)
        verify = _cpu_verify(got, prep, f"{stage}/{strategy}")
        if run_idx >= warmup:
            runs.append({"total_s": stats["timing"]["total_s"], "timing": stats["timing"],
                         "verify": verify})
            stats_last = stats
            got_last = got
        del got
        gc.collect()
    if stats_last is None:
        raise RuntimeError("no measured run")
    mem = S.process_memory()
    result = {
        "stage": stage,
        "strategy": strategy,
        "slots": slots,
        "channels": channels,
        "inputs": len(x),
        "compact_payload_bytes": prep["geometry"].compact_payload_bytes,
        "compact_file_bytes": prep["compact_size"],
        "legacy_file_bytes": prep["legacy_size"],
        "bf16_file_bytes": SPECS[stage].nbytes,
        "timing": {
            "runs": runs,
            "total_s_median": median([r["total_s"] for r in runs]),
            "total_s_all": [r["total_s"] for r in runs],
            "warmup_runs": warmup,
        },
        "stats_last": stats_last,
        "memory_measured": {
            "rss_bytes": mem["rss_bytes"],
            "peak_rss_bytes": mem["peak_rss_bytes"],
            "source": mem["source"],
            "scope": "process (includes interpreter, weight memmap and both stores)"
                     if not args.only_strategy else "isolated child process",
        },
        "cold_cache": {"requested": bool(args.cold), "attempted": bool(args.cold), "note": "Linux posix_fadvise(DONTNEED); no-op elsewhere"},
        "verification": runs[-1]["verify"],
        "cpu_simulation": True,
    }
    if stats_last is not None:
        result["timing"]["stats_total_s_median"] = median([r["timing"]["total_s"] for r in runs])
        result["io"] = stats_last["io"]
        result["levels"] = stats_last["levels"]
        result["trace"] = None
    return result


# ── Perseus eager GPU path ───────────────────────────────────────────────────────────────────────────────────────
def _perseus_imports():
    from perseus import _pc
    return _pc


def _perseus_slots_and_chain(_pc, cfg, fhe) -> dict:
    n_q = int(_pc.chain_limbs(cfg["chain.preset"])) if hasattr(cfg, "__getitem__") else int(_pc.chain_limbs(None))
    try:
        top = int(_pc.top_limb(0))
    except Exception:
        top = n_q - 1
    return {"n_q": n_q, "word_bytes": 4 if n_q == 54 else 8, "top_max": top,
            "radius": int(fhe.slots), "N": 2 * int(fhe.slots),
            "level_limit": int(fhe.level_limit()), "bottom_level": int(fhe.bottom_level()),
            "unit": int(fhe.unit), "logN": int(fhe.logN)}


def _open_perseus_session(_pc, pool: int, pt_slots: int, encode_threads: int, seed: int | None = None,
                          gpu_sampler: S.GpuMemorySampler | None = None) -> tuple[dict, object]:
    cfg = _pc.Config.preset("n32_gpt2_decode")
    keys = _pc.KeySource.generate(STEPS, seed=seed) if seed is not None else _pc.KeySource.generate(STEPS)
    if gpu_sampler is not None:
        gpu_sampler.start()
    t0 = time.perf_counter()
    sess = _pc.Session(cfg, keys, pool=pool, pt_slots=pt_slots, encode_threads=encode_threads).complete_setup()
    setup_s = time.perf_counter() - t0
    mem_sample = gpu_sampler.stop() if gpu_sampler is not None else None
    try:
        mem_report = sess.mem_report
    except Exception:
        mem_report = None
    try:
        arena = list(sess.arena_usage())
    except Exception:
        arena = None
    try:
        setup_seconds = list(sess.setup_seconds())
    except Exception:
        setup_seconds = None
    try:
        n_keys = int(sess.n_keys())
    except Exception:
        n_keys = None
    info = {
        "preset": "n32_gpt2_decode", "pool": pool, "pt_slots": pt_slots,
        "encode_threads": encode_threads, "setup_s": setup_s, "mem_report": mem_report,
        "arena_usage": arena, "setup_seconds": setup_seconds, "n_keys": n_keys,
        "slots": int(sess.fhe.slots), "mem_sample": mem_sample,
        "origin": "generated keys, debug session (server holds the secret only to verify its test output)",
    }
    return info, sess


def _perseus_encrypt(fhe, xrow: np.ndarray, slots: int) -> tuple[list, float]:
    parts = list(encode_input(xrow, slots))
    t0 = time.perf_counter()
    cts = [fhe.encrypt(part.astype(np.complex128), 0, 1) for part in parts]
    return cts, time.perf_counter() - t0


def _perseus_limbs(_pc, chain: dict, level: int) -> int:
    try:
        return int(_pc.top_limb(int(level))) + 1
    except Exception:
        return int(chain["n_q"]) - int(level)


def _perseus_accounting(chain: dict, geom, level: int, materialized_rows: int, strategy: str) -> dict:
    try:
        limbs = S.chain_limbs(level, chain)
    except ValueError:
        limbs = max(1, int(chain["n_q"]) - int(level))
    N = geom.ring_degree
    word = int(chain["word_bytes"])
    upload = materialized_rows * limbs * N * word
    return {
        "level": int(level),
        "limbs": limbs,
        "N": N,
        "word_bytes": word,
        "materialized_rows": materialized_rows,
        "upload_bytes_accounted": upload,
        "upload_accounting": "layout-accounted host->device bytes for host-encoded (top+1)*N*word rows; "
                             "not a PCIe counter",
        "device_plaintext_bytes_accounted": upload,
        "compact_payload_bytes": geom.compact_payload_bytes,
        "device_int16_patch_upload_counterfactual": geom.compact_payload_bytes,
        "note": "The real GPU path expands coefficients on the host / inside Perseus; device-side int16 "
                "expansion (CKKStream) is not in the pinned commit and would cut upload by ~2*limbs.",
    }


def _perseus_verify(got: np.ndarray, target: np.ndarray, base: np.ndarray, label: str) -> dict:
    if not np.isfinite(got).all():
        raise ArithmeticError(f"{label}: non-finite CKKS result")
    ck = errors(got, target)
    if not np.allclose(got, target, atol=1e-4, rtol=1e-4):
        raise ArithmeticError(f"{label}: CKKS mismatch: {ck}")
    return {
        "verified": True,
        "ckks_error_vs_quant_target": ck,
        "quant_error_vs_bf16": errors(target, base),
        "total_error_vs_bf16": errors(got, base),
        "target": "quant_reference on the legacy coeff16 container (same quantised payload)",
    }


def _perseus_streaming_run(
    fhe, prep: dict, chain: dict, args: argparse.Namespace, *, strategy: str,
    cts: list, bias: np.ndarray | None, gpu_sampler: S.GpuMemorySampler,
) -> dict:
    stage, slots, channels = prep["stage"], prep["slots"], prep["channels"]
    x = prep["x"]
    compact = S.CompactStore(prep["compact_path"])
    runs = []
    last = None
    try:
        g = compact.geom
        for run_idx in range(args.warmup + args.reps):
            consumer = S.PerseusConsumer(
                fhe, stage=stage, slots=slots, channels=channels, cts=cts, mode=strategy,
                bias=bias, name_prefix=f"medveil.{stage}.{strategy}")
            materializer = S.LevelMaterializer(
                compact, kind="coeff64", level=consumer.level,
                chain=chain, ring={"frames": 2, "tiles_per_block": args.tiles_per_block})
            if args.source == "host":
                sched = S.StreamScheduler(compact, consumer, mode="host", buffers=2, prefetch=True,
                                          materializer=materializer, level=consumer.level,
                                          pinned=args.pinned, verify_crc=not args.no_crc)
            else:
                sched = S.StreamScheduler(compact, consumer, mode="nvme", buffers=2, prefetch=True,
                                          materializer=materializer, level=consumer.level,
                                          pinned=args.pinned, verify_crc=not args.no_crc)
            sampler = S.GpuMemorySampler(interval=0.05)
            sampler.start()
            stats = sched.run()
            got = consumer.finish()
            sample = sampler.stop()
            acct = consumer.accounting()
            verify = _perseus_verify(got, prep["target"], prep["base"], f"{stage}/{strategy}")
            materialized = g.rows if strategy == "eager" else acct["materialized_rows"]
            record = {
                "total_s": stats["timing"]["total_s"],
                "timing": stats["timing"],
                "gpu_memory": sample,
                "stats": stats,
                "accounting": _perseus_accounting(chain, g, consumer.level, materialized, strategy),
                "consumer": acct,
                "verify": verify,
            }
            if run_idx >= args.warmup:
                runs.append(record)
            last = record
            del consumer, sched, got, stats
            gc.collect()
    finally:
        compact.close()
        del compact
    assert last is not None
    return {
        "stage": stage, "strategy": strategy, "device": "perseus-eager",
        "mode": args.source, "slots": slots, "channels": channels,
        "timing": {
            "runs": [{"total_s": r["total_s"], "timing": r["timing"]} for r in runs],
            "total_s_values": [r["total_s"] for r in runs],
            "total_s_median": median([r["total_s"] for r in runs]),
            "warmup_runs": args.warmup,
        },
        "last": last,
        "gpu_memory": last["gpu_memory"],
        "accounting": last["accounting"],
        "consumer": last["consumer"],
        "verification": last["verify"],
        "io": last["stats"]["io"],
        "cpu_simulation": False,
        "boundary": "eager mult_coeff_sum / store_coeff_pts: host-expanded float64 rows; "
                    "no device int16 expansion, no planned StreamRing/CoeffSum fusion",
    }


def _perseus_resident_run(fhe, prep: dict, chain: dict, args: argparse.Namespace, *,
                          cts: list, bias: np.ndarray | None,
                          gpu_sampler: S.GpuMemorySampler) -> dict:
    stage, slots, channels = prep["stage"], prep["slots"], prep["channels"]
    compact = S.CompactStore(prep["compact_path"])
    try:
        g = compact.geom
        consumer = S.PerseusConsumer(
            fhe, stage=stage, slots=slots, channels=channels, cts=cts, mode="stored",
            bias=bias, resident=True, name_prefix=f"medveil.{stage}.resident")
        sampler = S.GpuMemorySampler(interval=0.05)
        sampler.start()
        t0 = time.perf_counter()
        prep_res = consumer.prepare_resident(compact, source="pread")
        materialize_s = time.perf_counter() - t0
        sample_mat = sampler.stop()
        passes = []
        last_got = None
        for run_idx in range(args.warmup + args.reps):
            consumer.reset_pass()
            sampler = S.GpuMemorySampler(interval=0.05)
            sampler.start()
            t0 = time.perf_counter()
            for b in range(g.n_blocks):
                info = compact.blocks_info[b]
                consumer.consume(b, info.start_row, info.nrows // g.chunks, consumer.level, None)
            got = consumer.finish(erase_resident=False)
            total_s = time.perf_counter() - t0
            sample = sampler.stop()
            verify = _perseus_verify(got, prep["target"], prep["base"], f"{stage}/resident")
            rec = {"total_s": total_s, "gpu_memory": sample, "verify": verify}
            if run_idx >= args.warmup:
                passes.append(rec)
            last_got = got
            del got
            gc.collect()
        t0 = time.perf_counter()
        consumer.evict_resident()
        erase_s = time.perf_counter() - t0
        acct = consumer.accounting()
        sample_peak = {"enabled": sample_mat.get("enabled", False) or any(p["gpu_memory"].get("enabled") for p in passes),
                       "runs": [p["gpu_memory"] for p in passes],
                       "peak_mib": max([v for p in passes for v in [p["gpu_memory"].get("peak_mib")] if v is not None] + [0]) or None}
        return {
            "stage": stage, "strategy": "resident", "device": "perseus-eager",
            "mode": "resident_plaintext_store", "slots": slots, "channels": channels,
            "timing": {
                "materialize_s": materialize_s,
                "prepare": prep_res,
                "runs": [{"total_s": p["total_s"]} for p in passes],
                "total_s_values": [p["total_s"] for p in passes],
                "steady_median_s": median([p["total_s"] for p in passes]),
                "cold_total_s": (materialize_s + passes[0]["total_s"]) if passes else None,
                "erase_s": erase_s,
                "warmup_runs": args.warmup,
            },
            "gpu_memory": {"materialize": sample_mat, "passes": [p["gpu_memory"] for p in passes]},
            "accounting": _perseus_accounting(chain, g, consumer.level, acct["materialized_rows"], "resident"),
            "consumer": acct,
            "verification": passes[-1]["verify"] if passes else None,
            "cpu_simulation": False,
            "boundary": "resident level-specific plaintexts in the Perseus PtStore (store_coeff_pts all rows, "
                        "mult_coeff_sum_stored, evict at the end); pt_slots sized for all rows",
        }
    finally:
        compact.close()
        del compact


def _perseus_legacy_run(fhe, prep: dict, chain: dict, args: argparse.Namespace, *,
                        cts: list, bias: np.ndarray | None,
                        gpu_sampler: S.GpuMemorySampler) -> dict:
    stage, slots, channels = prep["stage"], prep["slots"], prep["channels"]
    legacy = prep["legacy_path"]
    runs = []
    last = None
    for run_idx in range(args.warmup + args.reps):
        consumer = S.PerseusConsumer(
            fhe, stage=stage, slots=slots, channels=channels, cts=cts, mode="eager",
            bias=bias, name_prefix=f"medveil.{stage}.legacy")
        sampler = S.GpuMemorySampler(interval=0.05)
        sampler.start()
        t0 = time.perf_counter()
        read_s = expand_s = 0.0
        for tile_idx, tile in enumerate(legacy_stream(legacy, stage, slots, channels)):
            tr0 = time.perf_counter()
            rows = np.asarray(tile, dtype=np.float64)
            tr1 = time.perf_counter()
            payload = S.Payload("coeff64", rows, rows.nbytes, rows.shape[0], rows.shape[1], consumer.level)
            tc0 = time.perf_counter()
            consumer.consume(tile_idx, tile_idx * chunks(stage), 1, consumer.level, payload)
            read_s += tr1 - tr0
            expand_s += 0.0
            consume_s = time.perf_counter() - tc0
        got = consumer.finish()
        total_s = time.perf_counter() - t0
        sample = sampler.stop()
        verify = _perseus_verify(got, prep["target"], prep["base"], f"{stage}/coeff16_current")
        record = {
            "total_s": total_s,
            "timing": {"total_s": total_s, "read_s": read_s, "consume_s": consume_s,
                       "stall_s": None, "note": "sequential legacy coeff16 mmap stream, no prefetch"},
            "gpu_memory": sample,
            "stats": {"legacy_file_bytes": legacy.stat().st_size,
                      "mmap_bytes_logical": legacy.stat().st_size,
                      "expanded_bytes": prep["geometry"].rows * 2 * slots * 8},
            "accounting": _perseus_accounting(chain, prep["geometry"], consumer.level, prep["geometry"].rows,
                                              "coeff16_current"),
            "consumer": consumer.accounting(),
            "verify": verify,
        }
        if run_idx >= args.warmup:
            runs.append(record)
        last = record
        del consumer, got
        gc.collect()
    assert last is not None
    return {
        "stage": stage, "strategy": "coeff16_current", "device": "perseus-eager",
        "mode": "legacy_coeff16_mmap", "slots": slots, "channels": channels,
        "timing": {
            "runs": [{"total_s": r["total_s"]} for r in runs],
            "total_s_values": [r["total_s"] for r in runs],
            "total_s_median": median([r["total_s"] for r in runs]),
            "warmup_runs": args.warmup,
        },
        "last": last,
        "gpu_memory": last["gpu_memory"],
        "accounting": last["accounting"],
        "consumer": last["consumer"],
        "verification": last["verify"],
        "legacy_file_bytes": legacy.stat().st_size,
        "cpu_simulation": False,
        "boundary": "route_a's existing coeff16 path: mmap rows expanded to float64 and passed to mult_coeff_sum; "
                    "no compact block scheduler and no prefetch",
    }


def cmd_perseus(args: argparse.Namespace) -> dict:
    _pc = _perseus_imports()
    work = Path(args.work)
    stages = ["patch", "k0"] if args.stage == "both" else [args.stage]
    requested = [s.strip() for s in args.strategies.split(",") if s.strip()]
    allowed = {"eager", "stored", "resident", "coeff16_current"}
    bad = [s for s in requested if s not in allowed]
    if bad:
        raise ValueError(f"unknown Perseus strategies {bad}; allowed {sorted(allowed)}")
    gpu_sampler = S.GpuMemorySampler(device=args.gpu, interval=args.nvml_interval)
    gpu_sampler.sample_once()
    out = {
        "command": "perseus",
        "perseus_commit": "fdf599841c78d27ac921aef655f67bef02f6ff79",
        "requested_strategies": requested,
        "source": args.source,
        "pinned": bool(args.pinned),
        "warmup": args.warmup,
        "reps": args.reps,
        "projections": [],
        "boundaries": {
            "what_runs": "real eager Perseus GPU ops (mult_coeff_sum / store_coeff_pts + mult_coeff_sum_stored + erase_pts / rotate_and_sum / add_pt)",
            "what_does_not_run": "device-side int16 expansion; planned CoeffSum/StreamRing; true compute/IO overlap inside the GPU graph",
            "timing_scope": "single projection, one input row, debug session with generated keys; session setup excluded from per-run latency",
            "memory": "nvidia-smi memory.used sampled separately from layout-accounted bytes; session arena mem_report included",
            "target": "quant_reference on the legacy coeff16 container; BF16 reference reported separately",
        },
    }
    # stage preparation first: learn the session slots afterwards (or use --slots)
    for stage in stages:
        channels = SPECS[stage].out if args.channels <= 0 else args.channels
        t_prep = time.perf_counter()
        if args.slots > 0:
            slots = args.slots
            probe_slots = slots
        else:
            # discover the Perseus slot count with a tiny throwaway session-free query
            probe_slots = 0
        prep = None
        sess_info = None
        if probe_slots > 0:
            prep = prepare_stage(args, stage, slots=probe_slots, channels=channels)
            xrow = prep["x"][0]
        else:
            # create the streaming session once to learn slots, then build the stores at that slot count
            info0, sess0 = _open_perseus_session(_pc, args.pool, args.pt_slots, args.encode_threads,
                                                seed=args.seed, gpu_sampler=None)
            slots = info0["slots"]
            del sess0
            gc.collect()
            prep = prepare_stage(args, stage, slots=slots, channels=channels)
            xrow = prep["x"][0]
        if len(prep["x"]) != 1:
            raise ValueError("perseus mode evaluates one input row; pass --inputs 1")
        record = {"stage": stage, "prep_s": time.perf_counter() - t_prep, "strategies": {}}
        bias = prep["weights"].bias[:channels] if prep["weights"].bias is not None else None
        geometry = prep["geometry"]
        # sessions: resident needs enough plaintext slots for all rows; streaming needs only the tile
        want_stream = [s for s in requested if s in ("eager", "stored", "coeff16_current")]
        want_resident = "resident" in requested
        if want_stream:
            info, sess = _open_perseus_session(
                _pc, args.pool, args.pt_slots, args.encode_threads, seed=args.seed, gpu_sampler=gpu_sampler)
            record["session_streaming"] = info
            try:
                fhe = sess.fhe
                chain = _perseus_slots_and_chain(_pc, _pc.Config.preset("n32_gpt2_decode"), fhe)
                chain["preset"] = "n32"
                record["chain"] = chain
                if int(fhe.slots) != slots:
                    raise ValueError(f"compact store slots {slots} != Perseus slots {fhe.slots}")
                cts, encrypt_s = _perseus_encrypt(fhe, xrow, slots)
                record["input"] = {"encrypt_s": encrypt_s, "ciphertexts": len(cts), "slots": slots,
                                   "input": "synthetic public vector" if stage == "k0" else f"patches side={args.side}"}
                for strategy in want_stream:
                    log(f"[perseus] {stage}/{strategy} ...")
                    if strategy == "coeff16_current":
                        r = _perseus_legacy_run(fhe, prep, chain, args, cts=cts, bias=bias,
                                                gpu_sampler=gpu_sampler)
                    else:
                        r = _perseus_streaming_run(fhe, prep, chain, args, strategy=strategy,
                                                   cts=cts, bias=bias, gpu_sampler=gpu_sampler)
                    r["session"] = info
                    record["strategies"][strategy] = r
                del cts
                try:
                    sess.close()
                except Exception:
                    pass
            finally:
                del sess
                gc.collect()
        if want_resident:
            rows = geometry.rows
            pt_slots = args.pt_slots_resident if args.pt_slots_resident > 0 else rows + 8
            log(f"[perseus] {stage}/resident (pt_slots={pt_slots}) ...")
            info, sess = _open_perseus_session(
                _pc, args.pool, pt_slots, args.encode_threads, seed=args.seed, gpu_sampler=gpu_sampler)
            try:
                fhe = sess.fhe
                chain = _perseus_slots_and_chain(_pc, _pc.Config.preset("n32_gpt2_decode"), fhe)
                chain["preset"] = "n32"
                if int(fhe.slots) != slots:
                    raise ValueError(f"compact store slots {slots} != Perseus slots {fhe.slots}")
                cts, encrypt_s = _perseus_encrypt(fhe, xrow, slots)
                r = _perseus_resident_run(fhe, prep, chain, args, cts=cts, bias=bias,
                                          gpu_sampler=gpu_sampler)
                r["session"] = info
                r["input"] = {"encrypt_s": encrypt_s, "ciphertexts": len(cts), "slots": slots}
                record["chain"] = chain
                record["strategies"]["resident"] = r
                del cts
                try:
                    sess.close()
                except Exception:
                    pass
            finally:
                del sess
                gc.collect()
        record["compact_file_bytes"] = prep["compact_size"]
        record["legacy_file_bytes"] = prep["legacy_size"]
        record["bf16_file_bytes"] = SPECS[stage].nbytes
        record["rows"] = geometry.rows
        record["channels"] = channels
        record["slots"] = slots
        out["projections"].append(record)
        del prep, geometry, bias
        gc.collect()
    return out


# ── CLI ───────────────────────────────────────────────────────────────────────────────────────────────────────────
def _common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--stage", choices=["patch", "k0", "both"], default="both")
    parser.add_argument("--store", default=os.environ.get("STORE_DIR", ""), help="route_a BF16 store dir (STORE_DIR)")
    parser.add_argument("--work", default=os.environ.get("MEDVEIL_STREAM_WORK", str(DEFAULT_WORK)),
                        help="scratch for compact/legacy stores and benchmark output")
    parser.add_argument("--slots", type=int, default=S.DEFAULT_SLOTS,
                        help="CKKS slots (default 32768 = Perseus n32; 4096 = README coeff16 CPU runs)")
    parser.add_argument("--channels", type=int, default=0, help="0 = full projection (1280 patch / 1024 k0)")
    parser.add_argument("--tiles-per-block", type=int, default=1)
    parser.add_argument("--alignment", type=int, default=S.DEFAULT_ALIGNMENT)
    parser.add_argument("--rebuild", action="store_true", help="rebuild compact/legacy stores")
    parser.add_argument("--no-verify", action="store_true", help="skip the BF16 sha256 check")
    parser.add_argument("--no-crc", action="store_true", help="skip per-block CRC checks in the scheduler")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--json", default="", help="write the JSON report here")
    parser.add_argument("--quiet", action="store_true", help="do not print the human summary")


def _add_io_input(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--inputs", type=int, default=1, help="input rows to evaluate (CPU only; default 1)")
    parser.add_argument("--side", type=int, default=28, help="patch stage image side (default 28 = 4 patches)")
    parser.add_argument("--patches", type=int, default=None)
    parser.add_argument("--native", type=Path, default=None, help="k0 native input npz")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("estimates", help="theoretical footprints and I/O")
    _common(p)
    p.add_argument("--levels", type=int, nargs="+", default=[0, 12, 24, 36, 46])
    p.set_defaults(func=cmd_estimates)
    p = sub.add_parser("audit", help="CKKStream scale audit + actual store sizes")
    _common(p)
    p.set_defaults(func=cmd_audit)
    p = sub.add_parser("build", help="build compact stores")
    _common(p)
    p.set_defaults(func=cmd_build)
    p = sub.add_parser("cpu", help="CPU scheduler benchmark (resident/host/nvme/legacy)")
    _common(p)
    _add_io_input(p)
    p.add_argument("--strategies", default="resident,host,nvme,nvme_serial,coeff16_current")
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--level", type=int, default=0, help="nominal level for cache keys/accounting (CPU)")
    p.add_argument("--cold", action="store_true", help="best-effort page-cache drop (Linux posix_fadvise)")
    p.add_argument("--isolate", action="store_true",
                   help="run each strategy in a fresh child process for clean peak-RSS numbers")
    p.add_argument("--only-strategy", default="", help=argparse.SUPPRESS)
    p.add_argument("--emit-json", action="store_true", help=argparse.SUPPRESS)
    p.set_defaults(func=cmd_cpu)
    p = sub.add_parser("perseus", help="real eager Perseus GPU benchmark (server)")
    _common(p)
    _add_io_input(p)
    p.add_argument("--strategies", default="eager,stored,resident,coeff16_current")
    p.add_argument("--source", choices=["nvme", "host"], default="nvme")
    p.add_argument("--pinned", action="store_true", help="try page-locked host staging buffers via torch")
    p.add_argument("--pool", type=int, default=32)
    p.add_argument("--pt-slots", type=int, default=16, help="plaintext store slots for streaming runs")
    p.add_argument("--pt-slots-resident", type=int, default=0, help="0 = rows + 8")
    p.add_argument("--encode-threads", type=int, default=4)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--gpu", type=int, default=None)
    p.add_argument("--nvml-interval", type=float, default=0.05)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--reps", type=int, default=3)
    p.set_defaults(func=cmd_perseus)
    return ap


def _print_summary(report: dict) -> None:
    cmd = report.get("command")
    if cmd == "estimates":
        for p in report["projections"]:
            print(f"[estimates] {p['stage']}: rows={p['rows']} compact={p['compact_file_bytes_estimate']} B "
                  f"(payload {p['compact_payload_bytes']} B) coeff16(4096)={p['coeff16_file_bytes_slots4096']} B "
                  f"bf16={p['bf16_file_bytes']} B", file=sys.stderr)
            for r in p["levels"]:
                print(f"  level {r['level']:>2} limbs={r['limbs']:>2}: RNS={r['rns_bytes_total']/2**20:8.1f} MiB "
                      f"compact/RNS=1/{r['compact_ratio']:.1f}  resident={r['resident_rns_peak_bytes']/2**20:8.1f} MiB "
                      f"int16-upload={r['device_int16_patch_upload_bytes']/2**20:.2f} MiB "
                      f"host-upload={r['eager_host_expanded_upload_bytes']/2**20:8.1f} MiB", file=sys.stderr)
    elif cmd == "audit":
        for p in report["projections"]:
            a = p["audit"]
            print(f"[audit] {p['stage']}: compact={p['compact_file_bytes_actual']} B coeff16={p['coeff16_file_bytes_actual']} B "
                  f"bf16={p['bf16_file_bytes']} B | rho_min={a['rho_min']:.5g} l_acc={a['l_acc']} "
                  f"l_range_fixed={a['l_range_fixed']} per-row exps={a['per_row_exponent_histogram']} "
                  f"quant_rel={a['per_row_quant_rel_rms']:.2e}", file=sys.stderr)
    elif cmd == "cpu":
        for r in report.get("results", []):
            t = r["timing"]
            print(f"[cpu] {r['stage']:5s}/{r['strategy']:15s}: median={t['total_s_median']*1e3:8.2f} ms "
                  f"io={r.get('io', {})}", file=sys.stderr)
    elif cmd == "perseus":
        for p in report["projections"]:
            for name, r in p["strategies"].items():
                t = r["timing"]
                med = t.get("total_s_median", t.get("steady_median_s"))
                print(f"[perseus] {p['stage']:5s}/{name:15s}: median={med} s gpu={r.get('gpu_memory')}", file=sys.stderr)


def cmd_cpu(args: argparse.Namespace) -> dict:
    work = Path(args.work)
    store_dir = Path(args.store)
    if not args.store:
        raise SystemExit("--store (or STORE_DIR) is required for cpu mode")
    stages = ["patch", "k0"] if args.stage == "both" else [args.stage]
    requested = [s.strip() for s in args.strategies.split(",") if s.strip()]
    allowed = {"resident", "host", "nvme", "nvme_serial", "coeff16_current"}
    bad = [s for s in requested if s not in allowed]
    if bad:
        raise ValueError(f"unknown CPU strategies {bad}; allowed {sorted(allowed)}")
    channels = None if args.channels <= 0 else args.channels
    if args.only_strategy:
        req = [args.only_strategy]
        stages_here = stages
        report = {"command": "cpu", "stage": stages_here[0], "strategy": args.only_strategy,
                  "results": [], "cpu_simulation": True}
        for stage in stages_here:
            ch = SPECS[stage].out if channels is None else channels
            prep = prepare_stage(args, stage, slots=args.slots, channels=ch, make_target=True, build=True)
            r = run_cpu_strategy(args, prep, args.only_strategy)
            report["results"].append(r)
            del prep
            gc.collect()
        if args.emit_json:
            return report
        return report
    report = {
        "command": "cpu", "cpu_simulation": True, "slots": args.slots,
        "strategies": requested, "warmup": args.warmup, "reps": args.reps,
        "cold": bool(args.cold), "isolate": bool(args.isolate),
        "scope": "offline CPU host scheduler; decode+dot consumer stands in for encrypted compute; "
                 "timing is not a GPU latency",
        "results": [],
    }
    if args.isolate:
        for stage in stages:
            ch = SPECS[stage].out if channels is None else channels
            # parent prepares the stores and target once; children reuse them
            prep = prepare_stage(args, stage, slots=args.slots, channels=ch, make_target=True, build=True)
            report["input"] = {"inputs": int(len(prep["x"])), "side": args.side,
                               "patches": args.patches, "target": "quant_reference on legacy coeff16"}
            del prep
            gc.collect()
            for strategy in requested:
                child = [sys.executable, "-m", "route_a.bench_streaming", "cpu",
                         "--stage", stage, "--store", str(store_dir), "--work", str(work),
                         "--slots", str(args.slots), "--channels", str(ch),
                         "--tiles-per-block", str(args.tiles_per_block), "--alignment", str(args.alignment),
                         "--reps", str(args.reps), "--warmup", str(args.warmup),
                         "--level", str(args.level), "--only-strategy", strategy, "--emit-json"]
                if args.inputs != 1:
                    child += ["--inputs", str(args.inputs)]
                if args.side != 28:
                    child += ["--side", str(args.side)]
                if args.patches is not None:
                    child += ["--patches", str(args.patches)]
                if args.native:
                    child += ["--native", str(args.native)]
                if args.cold:
                    child += ["--cold"]
                if args.no_verify:
                    child += ["--no-verify"]
                if args.no_crc:
                    child += ["--no-crc"]
                if args.verbose:
                    child += ["--verbose"]
                env = dict(os.environ)
                env.setdefault("PYTHONPATH", str(Path(__file__).resolve().parent.parent))
                log(f"[cpu] isolated child {stage}/{strategy} ...")
                out = subprocess.run(child, capture_output=True, text=True, env=env)
                if out.returncode != 0:
                    raise RuntimeError(f"child failed ({stage}/{strategy}):\n{out.stderr}\n{out.stdout}")
                try:
                    child_report = json.loads(out.stdout.strip().splitlines()[-1])
                except Exception as exc:
                    raise RuntimeError(f"bad child JSON ({stage}/{strategy}): {out.stdout[-500:]}") from exc
                report["results"].extend(child_report["results"])
        return report
    for stage in stages:
        ch = SPECS[stage].out if channels is None else channels
        prep = prepare_stage(args, stage, slots=args.slots, channels=ch, make_target=True, build=True)
        for strategy in requested:
            log(f"[cpu] {stage}/{strategy} ...")
            r = run_cpu_strategy(args, prep, strategy)
            report["results"].append(r)
        del prep
        gc.collect()
    return report


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if getattr(args, "store", None) == "" and args.command in ("audit", "build", "cpu", "perseus"):
        ap.error(f"{args.command} needs --store (or STORE_DIR)")
    t0 = time.perf_counter()
    report = args.func(args)
    report["wall_s"] = time.perf_counter() - t0
    report["argv"] = sys.argv[1:] if argv is None else argv
    if getattr(args, "emit_json", False):
        print(json.dumps(report, sort_keys=True))
        return 0
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
        log(f"[bench] wrote {args.json}")
    if not args.quiet:
        _print_summary(report)
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
