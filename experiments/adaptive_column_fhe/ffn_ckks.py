"""Perseus CKKS driver for the Lingshu-32B vision-block-0 FFN replay.

Modes
-----
numpy      the exact same circuit on ``NumpyOps`` (plaintext arrays); proves
           the operator schedule and packing before any key exists.
local      client and evaluator in one process (development / diagnostics).
isolated   two processes: the client keeps the secret key and the plaintext
           image activations; the evaluator receives only the public weights,
           the public plan, the evaluation bundle and ciphertext frames, runs
           the whole FFN, and returns ciphertext frames.  The client decrypts
           only the final Y packs.  Both processes share an OS account and a
           filesystem, so this is functional isolation, not a security boundary.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import threading
import time
import traceback
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from . import circuit, fit as fitlib, layout, spec
from .vision_capture import LocalVisionWeights, make_images

REPO = Path(__file__).resolve().parents[2]
DEFAULT_ROT_STEPS = layout.bsgs_schedule(spec.P, spec.B_DEFAULT, spec.M)["rotation_steps"]


def rotation_steps_for_b(b: int):
    """Required rotation keys: BSGS baby/giant steps plus the RMSNorm ladder."""
    sched = layout.bsgs_schedule(spec.P, int(b), spec.M)
    rms = {spec.M << i for i in range(int(spec.P).bit_length() - 1)}  # M..16384
    return sorted(set(sched["rotation_steps"]) | rms)


# ---------------------------------------------------------------------------
# environment / memory helpers
# ---------------------------------------------------------------------------
class GPUSampler:
    """Sample free GPU memory through the CUDA runtime (torch is already in the venv)."""

    def __init__(self, interval=0.25):
        self.interval = interval
        self.stop = threading.Event()
        self.min_free = None
        self.total = None
        self.t = None

    def _run(self):
        import torch
        try:
            while not self.stop.is_set():
                free, total = torch.cuda.mem_get_info()
                if self.min_free is None or free < self.min_free:
                    self.min_free = free
                self.total = total
                time.sleep(self.interval)
        except Exception:
            pass

    def __enter__(self):
        import torch
        if torch.cuda.is_available():
            self.t = threading.Thread(target=self._run, daemon=True)
            self.t.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        if self.t is not None:
            self.t.join(timeout=2)
        return False

    def report(self):
        if self.min_free is None:
            return {"available": False}
        return {"available": True, "total_bytes": int(self.total),
                "min_free_bytes": int(self.min_free),
                "peak_used_bytes": int(self.total - self.min_free)}


def rss_peak_bytes():
    try:
        import resource
        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
    except Exception:
        return None


def sha256_file(path: Path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha256_array(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def git_head():
    try:
        import subprocess
        return subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                                       text=True).strip()
    except Exception:
        return None


def env_versions():
    import numpy
    out = {"python": sys.version.split()[0], "numpy": numpy.__version__}
    try:
        import torch
        out.update({"torch": torch.__version__, "cuda_runtime": torch.version.cuda})
    except Exception:
        pass
    try:
        import transformers
        out["transformers"] = transformers.__version__
    except Exception:
        pass
    try:
        from perseus import _pc
        out["perseus_pc"] = getattr(_pc, "__file__", None)
    except Exception:
        pass
    return out


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------
def load_plan(path: Path):
    return json.loads(Path(path).read_text())


def select_images(man, split, images_arg, limit=None):
    names = list(man["split"][split]) if split != "all" else [m["name"] for m in man["images"]]
    if images_arg:
        wanted = [s.strip() for s in images_arg.split(",") if s.strip()]
        missing = [w for w in wanted if w not in names]
        if missing:
            raise ValueError(f"images not in split {split}: {missing}")
        names = wanted
    if limit:
        names = names[:int(limit)]
    return names


def load_capture(capture_dir: Path, names):
    d = np.load(Path(capture_dir) / "block0.npz")
    man = json.loads((Path(capture_dir) / "manifest.json").read_text())
    index = {str(n): i for i, n in enumerate(d["image_names"])}
    idx = [index[n] for n in names]
    return {
        "X": d["norm2_in"][idx].astype(np.float64),
        "Y_native": d["block_out"][idx].astype(np.float64),
        "F_native": d["down_out"][idx].astype(np.float64),
        "G_native": d["gate_out"][idx].astype(np.float64),
        "U_native": d["up_out"][idx].astype(np.float64),
        "names": names,
        "manifest": man,
        "pixel_values": d["pixel_values"][idx],
    }


def load_ffn_weights(weights_dir: Path):
    wts = LocalVisionWeights(Path(weights_dir))
    return {k: wts.get(v) for k, v in spec.FFN_WEIGHTS.items()}, wts


# ---------------------------------------------------------------------------
# Perseus client/evaluator
# ---------------------------------------------------------------------------
def make_keysource(rot_steps):
    from perseus import _pc
    return _pc.KeySource.generate(list(rot_steps), conj=False, layout="dense")


def make_config():
    from perseus import _pc
    return _pc.Config.preset("n32_gpt2_decode")


def session_kwargs(args):
    return dict(pool=int(args.pool), pt_slots=int(args.pt_slots),
                encode_threads=int(args.encode_threads))


def prime_counts(client):
    v = client.prime_counts
    return [int(x) for x in (v() if callable(v) else v)]


def keygen_client(args, bundle: Path, out_dir: Path, rot_steps=None):
    """Fresh client secret, bundle for the evaluator, and the key manifest string."""
    from perseus import _pc
    cfg = make_config()
    if rot_steps is None:
        rot_steps = rotation_steps_for_b(int(getattr(args, "b", spec.B_DEFAULT)))
    rot_steps = list(rot_steps)
    keys = make_keysource(rot_steps)
    kwargs = session_kwargs(args)
    t0 = time.perf_counter()
    manifest = _pc.Session.key_manifest(cfg, keys, **kwargs)
    manifest_s = time.perf_counter() - t0
    reuse = bool(getattr(args, "reuse_bundle", False))
    if reuse:
        secret_file = Path(args.secret_file)
        secret = _pc.ClientSecret.from_bytes(secret_file.read_bytes())
        client = _pc.Client(secret, chain="n32", complex=True)
        if not bundle.exists():
            raise FileNotFoundError(f"reuse-bundle: missing {bundle}")
        keygen_s = 0.0
        stats = {"bytes": float(bundle.stat().st_size), "keys": 0.0, "reuse": 1.0}
    else:
        secret = _pc.ClientSecret.generate()
        client = _pc.Client(secret, chain="n32", complex=True)
        t0 = time.perf_counter()
        stats = client.keygen(manifest, str(bundle), threads=int(args.key_threads))
        keygen_s = time.perf_counter() - t0
        sec = out_dir / "client_secret.bin"
        sec.write_bytes(secret.to_bytes())
    return {
        "client": client, "keysource": keys, "config": cfg, "kwargs": kwargs,
        "manifest": manifest, "keygen_stats": {k: float(v) for k, v in stats.items()},
        "keygen_s": keygen_s, "manifest_s": manifest_s,
        "bundle_bytes": bundle.stat().st_size,
        "secret_sha256": sha256_file(out_dir / "client_secret.bin") if (out_dir / "client_secret.bin").exists() else None,
        "reused_bundle": reuse,
        "spec": {
            "slots": int(client.slots), "prime_counts": prime_counts(client),
            "params_hash": client.params_hash,
            "rotation_steps": rot_steps, "conj": False,
            "key_source_layout": "dense", "chain": "n32", "preset": "n32_gpt2_decode",
            "config": json.loads(cfg.to_json()),
        },
    }


def open_session(args, bundle: Path, rot_steps=None):
    from perseus import _pc
    cfg = make_config()
    if rot_steps is None:
        rot_steps = rotation_steps_for_b(int(getattr(args, "b", spec.B_DEFAULT)))
    rot_steps = list(rot_steps)
    keys = make_keysource(rot_steps)
    kwargs = session_kwargs(args)
    t0 = time.perf_counter()
    session = _pc.Session.from_bundle(cfg, keys, str(bundle), **kwargs).complete_setup()
    return session, {"setup_s": time.perf_counter() - t0,
                     "setup_seconds": list(session.setup_seconds()),
                     "n_keys": session.n_keys(),
                     "arena_usage": list(session.arena_usage()),
                     "mem_report": session.mem_report,
                     "slots": int(session.fhe.slots),
                     "log_n": int(session.fhe.logN),
                     "level_limit": int(session.fhe.level_limit()),
                     "rot_steps": list(session.fhe.loaded_rot_steps)}


def run_evaluator(args, session, plan, weights, x_frames, collect=False, timers=None,
                  gpu_report=None):
    """Import ciphertext frames, run the FFN circuit, export Y frames."""
    from perseus import _pc
    from perseus.impl.ops import FheOps
    t0 = time.perf_counter()
    cts = [_pc.import_ct(session, fr) for fr in x_frames]
    t_import = time.perf_counter() - t0
    ops_base = FheOps.from_session(session)
    # Use the direct Chebyshev recurrence so the op counts and depth are the
    # ones our plan and unit tests exercise (the BSGS form has the same depth).
    try:
        ops_base.cheb_bsgs = False
    except Exception:
        pass
    ops = circuit.CountingOps(ops_base)
    timers = timers if timers is not None else {}
    t0 = time.perf_counter()
    y_cts, diag = circuit.ffn_circuit(ops, cts, weights, plan, b=int(args.b), m=spec.M,
                                      p=spec.P, T=int(args.T), collect=collect, timers=timers)
    t_compute = time.perf_counter() - t0
    levels = {
        "x": [int(c.level) for c in cts],
        "y": [int(c.level) for c in y_cts],
    }
    t0 = time.perf_counter()
    y_frames = [_pc.export_ct(session, y) for y in y_cts]
    t_export = time.perf_counter() - t0
    result = {
        "t_import_s": t_import, "t_compute_s": t_compute, "t_export_s": t_export,
        "levels": levels, "counts": dict(ops.counts), "timers": timers,
        "y_ct_bytes": [len(f) for f in y_frames],
        "x_ct_bytes": [len(f) for f in x_frames],
    }
    if collect:
        # diagnostics: decrypting is done by the caller (client) in local mode;
        # for isolated diagnostics we export the intermediates as frames too.
        frames = {}
        for name in ("Z", "G", "U", "SiLU", "H"):
            val = diag.get(name)
            if val is None:
                continue
            if name == "Z":
                frames[name] = [_pc.export_ct(session, c) for c in val]
            else:
                frames[name] = [[_pc.export_ct(session, c) for c in row] for row in val]
        result["diag_frames"] = frames
    return y_frames, result


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------
def aggregate_metrics(actual_list, target_list, prefix=""):
    a = np.stack(actual_list)
    t = np.stack(target_list)
    diff = a - t
    rel = float(np.linalg.norm(diff) / max(np.linalg.norm(t), 1e-30))
    rmse = float(np.sqrt(np.mean(diff * diff)))
    maxabs = float(np.max(np.abs(diff)))
    per_img = []
    for i in range(len(actual_list)):
        di = diff[i]
        ti = t[i]
        per_img.append({
            "rel_l2": float(np.linalg.norm(di) / max(np.linalg.norm(ti), 1e-30)),
            "max_abs": float(np.max(np.abs(di))),
            "rmse": float(np.sqrt(np.mean(di * di))),
        })
    return {
        "n_images": len(actual_list),
        "rel_l2": rel, "max_abs": maxabs, "rmse": rmse,
        "max_abs_target": float(np.max(np.abs(t))),
        "nonfinite": int((~np.isfinite(a)).sum()),
        "all_finite": bool(np.isfinite(a).all()),
        "out_of_range_count": int((np.abs(a) > 2.0 * max(1.0, float(np.max(np.abs(t))))).sum()),
        "per_image": per_img,
        "max_per_image_rel_l2": max(x["rel_l2"] for x in per_img),
    }


def evaluate_client(args, plan, weights, cap, decoded):
    """Compare decrypted Y (and F=Y-X) against exact FP64 and native BF16."""
    exact = layout.ffn_exact(cap["X"], weights)
    out = {"images": cap["names"]}
    out["Y_ckks_vs_exact"] = aggregate_metrics(decoded["Y"], exact["Y"])
    out["F_ckks_vs_exact"] = aggregate_metrics(decoded["F"], exact["F"])
    out["Y_native_vs_exact"] = aggregate_metrics(cap["Y_native"], exact["Y"])
    out["F_native_vs_exact"] = aggregate_metrics(cap["F_native"], exact["F"])
    out["Y_ckks_vs_native"] = aggregate_metrics(decoded["Y"], cap["Y_native"])
    if "Z" in decoded and "r" in decoded:
        pass
    return out, exact


# ---------------------------------------------------------------------------
# numpy / local / isolated runners
# ---------------------------------------------------------------------------
def numpy_ops():
    from perseus.impl.ops import NumpyOps
    return NumpyOps()


def decode_packs(packs, c=spec.INPUT):
    return layout.unpack_columns(np.stack(packs), spec.M, spec.P, c)


def run_numpy(args, plan, weights, cap, out):
    ops = circuit.CountingOps(numpy_ops())
    decoded = {"Y": [], "F": []}
    timers_all = {}
    for i, name in enumerate(cap["names"]):
        vecs, _ = layout.pack_columns(cap["X"][i])
        timers = {}
        y_packs, diag = circuit.ffn_circuit(ops, list(vecs), weights, plan,
                                            b=int(args.b), T=int(args.T), timers=timers)
        y = decode_packs(y_packs)
        decoded["Y"].append(y)
        decoded["F"].append(y - cap["X"][i])
        for k, v in timers.items():
            timers_all[k] = timers_all.get(k, 0.0) + v
        print(f"[numpy] {name} done", flush=True)
    metrics, exact = evaluate_client(args, plan, weights, cap, decoded)
    res = {"mode": "numpy", "variant": args.variant, "images": cap["names"],
           "metrics": metrics, "counts": dict(ops.counts),
           "timers": timers_all,
           "plan_sha256": sha256_file(Path(args.plan)),
           "capture_manifest_sha256": sha256_file(Path(args.capture) / "manifest.json")}
    return res


def run_local(args, plan, weights, cap, out):
    from perseus import _pc
    work = Path(args.work) if args.work else out / "work"
    work.mkdir(parents=True, exist_ok=True)
    bundle = work / "eval.pckb"
    setup = keygen_client(args, bundle, out)
    client = setup["client"]
    session, sess_info = open_session(args, bundle)
    decoded = {"Y": [], "F": []}
    all_timers = {}
    per_image = []
    gpu_samples = []
    counts_total = {}
    for i, name in enumerate(cap["names"]):
        x = cap["X"][i]
        vecs, _ = layout.pack_columns(x)
        t0 = time.perf_counter()
        frames = [client.encrypt(v, 0) for v in vecs]
        t_enc = time.perf_counter() - t0
        with GPUSampler() as sampler:
            timers = {}
            y_frames, info = run_evaluator(args, session, plan, weights, frames,
                                           collect=bool(args.collect), timers=timers)
        gpu_samples.append(sampler.report())
        t0 = time.perf_counter()
        y_packs = []
        for fr in y_frames:
            val = client.decrypt(fr)[0]
            y_packs.append(np.asarray(val).real)
        t_dec = time.perf_counter() - t0
        y = decode_packs(y_packs)
        decoded["Y"].append(y)
        decoded["F"].append(y - x)
        for k, v in info["counts"].items():
            counts_total[k] = counts_total.get(k, 0) + int(v)
        for k, v in timers.items():
            all_timers[k] = all_timers.get(k, 0.0) + v
        per_image.append({
            "name": name, "client_encrypt_s": t_enc, "client_decrypt_s": t_dec,
            "import_s": info["t_import_s"], "compute_s": info["t_compute_s"],
            "export_s": info["t_export_s"],
            "online_s": t_enc + info["t_import_s"] + info["t_compute_s"] + info["t_export_s"] + t_dec,
            "x_ct_bytes": sum(info["x_ct_bytes"]), "y_ct_bytes": sum(info["y_ct_bytes"]),
            "levels": info["levels"], "timers": timers,
        })
        print(f"[local] {name}: compute {info['t_compute_s']:.1f}s encrypt {t_enc:.1f}s decrypt {t_dec:.1f}s", flush=True)
    metrics, exact = evaluate_client(args, plan, weights, cap, decoded)
    if getattr(args, "save_outputs", False):
        np.savez_compressed(out / "outputs.npz", Y=np.stack(decoded["Y"]),
                            F=np.stack(decoded["F"]), names=np.array(cap["names"]))
    res = {
        "mode": "local", "variant": args.variant, "images": cap["names"],
        "b": int(args.b), "T": int(args.T), "slots": int(client.slots),
        "metrics": metrics, "per_image": per_image,
        "counts_total": counts_total, "stage_timers_total": all_timers,
        "client": {"slots": int(client.slots), "prime_counts": prime_counts(client),
                   "params_hash": client.params_hash},
        "keygen": {k: v for k, v in setup.items() if k not in ("client", "keysource", "config")},
        "session": sess_info, "gpu_samples": gpu_samples,
        "rss_peak_bytes": rss_peak_bytes(),
        "plan_sha256": sha256_file(Path(args.plan)),
        "capture_manifest_sha256": sha256_file(Path(args.capture) / "manifest.json"),
        "weights_manifest_sha256": sha256_file(Path(args.weights) / "manifest.json"),
    }
    del client, session
    return res


def _server_main(conn, args_dict):
    """Evaluator process: public artifacts + ciphertext frames only."""
    try:
        args = argparse.Namespace(**args_dict)
        plan_all = load_plan(Path(args.plan))
        plan = dict(plan_all["variants"][args.variant])
        plan["rms"] = plan_all["rms"]
        weights, _ = load_ffn_weights(Path(args.weights))
        conn.send_bytes(b"server-weights-ready")
        while True:
            msg = conn.recv_bytes()
            if msg == b"open":
                bundle = Path(args.work) / "eval.pckb"
                session, info = open_session(args, bundle)
                conn.send_bytes(json.dumps({"session": info}).encode())
            elif msg == b"run":
                n = int.from_bytes(conn.recv_bytes(), "little")
                frames = [conn.recv_bytes() for _ in range(n)]
                with GPUSampler() as sampler:
                    timers = {}
                    y_frames, info = run_evaluator(args, session, plan, weights, frames,
                                                   collect=False, timers=timers)
                conn.send_bytes(json.dumps({"stats": info, "memory": sampler.report()}).encode())
                for fr in y_frames:
                    conn.send_bytes(fr)
                conn.send_bytes(b"end")
            elif msg == b"close":
                try:
                    session.close()
                except Exception:
                    pass
                break
            else:
                break
        conn.send_bytes(b"bye")
    except Exception:
        tb = traceback.format_exc()
        try:
            Path(args_dict.get("work", "/tmp")).mkdir(parents=True, exist_ok=True)
            (Path(args_dict.get("work", "/tmp")) / "server_error.log").write_text(tb)
        except Exception:
            pass
        try:
            conn.send_bytes(json.dumps({"error": tb}).encode())
        except Exception:
            pass
    finally:
        try:
            conn.close()
        except Exception:
            pass


def run_isolated(args, plan, weights, cap, out):
    from perseus import _pc
    work = Path(args.work) if args.work else out / "work"
    work.mkdir(parents=True, exist_ok=True)
    bundle = work / "eval.pckb"
    setup = keygen_client(args, bundle, out)
    client = setup["client"]
    ctx = get_context("spawn")
    parent, child = ctx.Pipe()
    server_args = {"plan": str(args.plan), "weights": str(args.weights), "work": str(work),
                   "b": int(args.b), "T": int(args.T), "pool": int(args.pool),
                   "pt_slots": int(args.pt_slots), "encode_threads": int(args.encode_threads),
                   "key_threads": int(args.key_threads), "variant": args.variant,
                   "collect": False}
    proc = ctx.Process(target=_server_main, args=(child, server_args))
    t_start = time.perf_counter()
    proc.start()
    child.close()
    decoded = {"Y": [], "F": []}
    per_image = []
    counts_total = {}
    stage_timers = {}
    server_stats = []
    memory = []
    session_info = None
    try:
        assert parent.recv_bytes() == b"server-weights-ready"
        parent.send_bytes(b"open")
        session_info = json.loads(parent.recv_bytes())["session"]
        for i, name in enumerate(cap["names"]):
            x = cap["X"][i]
            vecs, _ = layout.pack_columns(x)
            t0 = time.perf_counter()
            frames = [client.encrypt(v, 0) for v in vecs]
            t_enc = time.perf_counter() - t0
            parent.send_bytes(b"run")
            parent.send_bytes(len(frames).to_bytes(8, "little"))
            for fr in frames:
                parent.send_bytes(fr)
            stats = json.loads(parent.recv_bytes())
            y_frames = []
            for _ in range(spec.O_PACKS):
                y_frames.append(parent.recv_bytes())
            assert parent.recv_bytes() == b"end"
            t0 = time.perf_counter()
            y_packs = []
            for fr in y_frames:
                val = client.decrypt(fr)[0]
                y_packs.append(np.asarray(val).real)
            t_dec = time.perf_counter() - t0
            y = decode_packs(y_packs)
            decoded["Y"].append(y)
            decoded["F"].append(y - x)
            info = stats["stats"]
            server_stats.append({k: v for k, v in info.items() if k != "diag_frames"})
            memory.append(stats["memory"])
            for k, v in info["counts"].items():
                counts_total[k] = counts_total.get(k, 0) + int(v)
            for k, v in info["timers"].items():
                stage_timers[k] = stage_timers.get(k, 0.0) + v
            per_image.append({
                "name": name, "client_encrypt_s": t_enc, "client_decrypt_s": t_dec,
                "import_s": info["t_import_s"], "compute_s": info["t_compute_s"],
                "export_s": info["t_export_s"],
                "online_wall_s": t_enc + info["t_import_s"] + info["t_compute_s"] + info["t_export_s"] + t_dec,
                "x_ct_bytes": sum(info["x_ct_bytes"]), "y_ct_bytes": sum(info["y_ct_bytes"]),
                "levels": info["levels"], "timers": info["timers"],
            })
            print(f"[isolated] {name}: compute {info['t_compute_s']:.1f}s encrypt {t_enc:.1f}s decrypt {t_dec:.1f}s", flush=True)
        parent.send_bytes(b"close")
        assert parent.recv_bytes() == b"bye"
    finally:
        proc.join(timeout=120)
        if proc.is_alive():
            proc.terminate()
            proc.join()
    metrics, exact = evaluate_client(args, plan, weights, cap, decoded)
    if getattr(args, "save_outputs", False):
        np.savez_compressed(out / "outputs.npz", Y=np.stack(decoded["Y"]),
                            F=np.stack(decoded["F"]), names=np.array(cap["names"]))
    res = {
        "mode": "isolated", "variant": args.variant, "images": cap["names"],
        "b": int(args.b), "T": int(args.T), "slots": int(client.slots),
        "metrics": metrics, "per_image": per_image,
        "counts_total": counts_total, "stage_timers_total": stage_timers,
        "server_stats": server_stats, "memory_samples": memory,
        "client": {"slots": int(client.slots), "prime_counts": prime_counts(client),
                   "params_hash": client.params_hash},
        "keygen": {k: v for k, v in setup.items() if k not in ("client", "keysource", "config")},
        "session": session_info,
        "e2e_s": time.perf_counter() - t_start,
        "rss_peak_bytes": rss_peak_bytes(),
        "plan_sha256": sha256_file(Path(args.plan)),
        "capture_manifest_sha256": sha256_file(Path(args.capture) / "manifest.json"),
        "weights_manifest_sha256": sha256_file(Path(args.weights) / "manifest.json"),
    }
    del client
    return res


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mode", choices=["numpy", "local", "isolated"], required=True)
    ap.add_argument("--capture", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--variant", default="D", choices=["B", "C", "D", "D0", "Dsafe"])
    ap.add_argument("--split", default="test", choices=["calibration", "validation", "test", "all"])
    ap.add_argument("--images", default=None, help="comma-separated image names (default: split)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default=None, help="private key bundle directory")
    ap.add_argument("--b", type=int, default=spec.B_DEFAULT)
    ap.add_argument("--T", type=int, default=spec.H_PACKS)
    ap.add_argument("--pool", type=int, default=512)
    ap.add_argument("--pt-slots", type=int, default=32)
    ap.add_argument("--encode-threads", type=int, default=8)
    ap.add_argument("--key-threads", type=int, default=16)
    ap.add_argument("--collect", action="store_true")
    ap.add_argument("--save-outputs", action="store_true",
                    help="save decrypted Y/F arrays in the private run dir (for recovery checks)")
    ap.add_argument("--reuse-bundle", action="store_true",
                    help="reuse an existing evaluation bundle and client secret (fresh processes)")
    ap.add_argument("--secret-file", default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)

    out = Path(a.out)
    if out.exists() and not a.force:
        raise FileExistsError(f"out dir exists (use --force): {out}")
    out.mkdir(parents=True, exist_ok=True)
    plan_all = load_plan(Path(a.plan))
    if a.variant not in plan_all["variants"]:
        raise ValueError(f"variant {a.variant} not in plan")
    plan = plan_all["variants"][a.variant]
    plan["rms"] = plan_all["rms"]
    weights, wts = load_ffn_weights(Path(a.weights))
    cap_man = json.loads((Path(a.capture) / "manifest.json").read_text())
    names = select_images(cap_man, a.split, a.images, a.limit)
    cap = load_capture(Path(a.capture), names)
    t0 = time.perf_counter()
    if a.mode == "numpy":
        res = run_numpy(a, plan, weights, cap, out)
    elif a.mode == "local":
        res = run_local(a, plan, weights, cap, out)
    else:
        res = run_isolated(a, plan, weights, cap, out)
    res["wall_s"] = time.perf_counter() - t0
    res["plan_variant"] = a.variant
    res["plan"] = {k: plan[k] for k in ("name", "order", "degree", "radii", "selection") if k in plan}
    res["plan"]["rms_degree"] = plan_all["rms"]["degree"]
    res["plan"]["rms_newton"] = plan_all["rms"]["newton"]
    res["plan"]["rms_zmin"] = plan_all["rms"]["zmin"]
    res["plan"]["rms_zmax"] = plan_all["rms"]["zmax"]
    res["plan"]["rms_coeffs"] = plan_all["rms"]["coeffs"]
    res["plan"]["packages"] = plan["packages"]
    res["environment"] = env_versions()
    res["git_head"] = git_head()
    res["argv"] = sys.argv
    res["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (out / "results.json").write_text(json.dumps(res, indent=1))
    # public-safe summary (no activation values, no secrets)
    summary = {
        "mode": a.mode, "variant": a.variant, "split": a.split,
        "images": cap["names"], "b": int(a.b), "T": int(a.T),
        "wall_s": res["wall_s"], "metrics": res["metrics"],
        "counts_total": res.get("counts_total") or res.get("counts"),
        "stage_timers_total": res.get("stage_timers_total") or res.get("timers"),
        "per_image": res.get("per_image"),
        "keygen": res.get("keygen"), "session": res.get("session"),
        "environment": res["environment"], "git_head": res["git_head"],
        "plan_sha256": res["plan_sha256"],
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: summary[k] for k in ("mode", "variant", "images", "wall_s")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())




