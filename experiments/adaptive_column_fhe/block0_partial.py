"""Partial encrypted image -> vision-block-0 chain: patch embed, norm1, QKV.

The client runs the official deterministic image preprocessing (the saved
official `pixel_values` tensor), packs the 256x1176 patch rows into 10
column-packed ciphertexts and encrypts them.  The evaluator then computes, in
one continuous ciphertext chain:

    pixel_values  --patch Conv3d (folded to 1280x1176 linear)-->  256x1280
                  --RMSNorm(norm1)-->                             256x1280
                  --QKV linear + bias-->                          256x3840

and returns the encrypted QKV output.  Token-wise operators are order
agnostic; the native reference taps are in window order, so the client
converts them to processor order with the public `patch_order` permutation.
The chain stops before the first order-dependent encrypted operators:
the server-side window permutation, 2-D RoPE, QK^T, window softmax, AV,
output projection and residual.  See HANDOFF.md for the blocker.
"""
from __future__ import annotations

import argparse
import json
import time
import traceback
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from . import circuit, ffn_ckks, fit as fitlib, layout, spec
from .vision_capture import LocalVisionWeights

PATCH_T = "visual.patch_embed.proj.weight"
NORM1_T = "visual.blocks.0.norm1.weight"
QKV_W_T = "visual.blocks.0.attn.qkv.weight"
QKV_B_T = "visual.blocks.0.attn.qkv.bias"
PATCH_IN = 1176
PATCH_OUT = 1280
QKV_OUT = 3840


def load_block_weights(weights_dir: Path):
    wts = LocalVisionWeights(Path(weights_dir))
    return {
        "patch_w": wts.get(PATCH_T).reshape(PATCH_OUT, PATCH_IN),
        "norm1_gamma": wts.get(NORM1_T),
        "qkv_w": wts.get(QKV_W_T),
        "qkv_b": wts.get(QKV_B_T),
    }, wts


def gamma_packs(gamma, m=spec.M, p=spec.P):
    g = np.asarray(gamma, dtype=np.float64)
    packs = -(-len(g) // p)
    out = []
    for i in range(packs):
        vals = g[i * p:(i + 1) * p]
        if vals.size < p:
            vals = np.concatenate([vals, np.zeros(p - vals.size)])
        out.append(np.repeat(vals, m))
    return out


def evaluate_patch_norm_qkv(ops, x_packs, bw, norm1_plan, b=8, m=spec.M, p=spec.P,
                            collect=None, timers=None):
    """Server-side chain; returns (qkv packs, diagnostics)."""
    tm = timers if timers is not None else {}
    for k in ("patch", "norm1", "qkv"):
        tm.setdefault(k, 0.0)
    # padded patch matrix (1280 x 1280; the last 104 input columns are zero)
    w_patch = np.zeros((PATCH_OUT, spec.INPUT), dtype=np.float64)
    w_patch[:, :PATCH_IN] = bw["patch_w"]
    t0 = time.perf_counter()
    baby_x = circuit.baby_rotations(ops, x_packs, b, m)
    inputs = list(range(spec.I_PACKS))
    patch_packs = [circuit.linear_output(ops, baby_x, w_patch, None, o, inputs, b, m, p)
                   for o in range(spec.O_PACKS)]
    tm["patch"] += time.perf_counter() - t0
    t0 = time.perf_counter()
    z, r = circuit.rmsnorm_packs(ops, patch_packs, norm1_plan, m, p)
    g_packs = gamma_packs(bw["norm1_gamma"], m, p)
    n1_packs = [ops.mult_pt(z[i], g_packs[i]) for i in range(spec.I_PACKS)]
    tm["norm1"] += time.perf_counter() - t0
    t0 = time.perf_counter()
    wq = np.zeros((30 * p, spec.INPUT), dtype=np.float64)
    wq[:QKV_OUT, :] = bw["qkv_w"]
    bq = np.zeros(30 * p, dtype=np.float64)
    bq[:QKV_OUT] = bw["qkv_b"]
    baby_n1 = circuit.baby_rotations(ops, n1_packs, b, m)
    qkv_packs = [circuit.linear_output(ops, baby_n1, wq, bq, o, inputs, b, m, p)
                 for o in range(30)]
    tm["qkv"] += time.perf_counter() - t0
    if collect is not None:
        collect["patch_packs"] = patch_packs
        collect["norm1_packs"] = n1_packs
        collect["qkv_packs"] = qkv_packs
        collect["r"] = r
    return qkv_packs, {"patch_packs": patch_packs, "norm1_packs": n1_packs, "r": r}


def exact_chain(pv, bw, eps=spec.EPS):
    patch = pv @ bw["patch_w"].T
    norm1 = layout.rmsnorm(patch, bw["norm1_gamma"], eps)
    qkv = norm1 @ bw["qkv_w"].T + bw["qkv_b"]
    return {"patch": patch, "norm1": norm1, "qkv": qkv}


def load_capture(capture_dir: Path, names, weights_dir: Path):
    d = np.load(Path(capture_dir) / "block0.npz")
    man = json.loads((Path(capture_dir) / "manifest.json").read_text())
    index = {str(n): i for i, n in enumerate(d["image_names"])}
    idx = [index[n] for n in names]
    from route_a.qwen25vl.positions import window_plan
    plan = window_plan((1, 16, 16), 2, 14, 112)
    inv = np.argsort(plan.patch_order)
    return {
        "names": names,
        "pv": d["pixel_values"][idx].astype(np.float64),
        "block_in_native": d["block_in"][idx].astype(np.float64)[:, inv],
        "norm1_native": d["norm1_out"][idx].astype(np.float64)[:, inv],
        "qkv_native": d["qkv_out"][idx].astype(np.float64)[:, inv],
        "manifest": man,
        "patch_order": plan.patch_order.tolist(),
    }


def run_eval(args, session, bw, norm1_plan, frames, collect=False, timers=None):
    from perseus import _pc
    from perseus.impl.ops import FheOps
    t0 = time.perf_counter()
    cts = [_pc.import_ct(session, fr) for fr in frames]
    t_import = time.perf_counter() - t0
    ops = circuit.CountingOps(FheOps.from_session(session))
    try:
        ops.base.cheb_bsgs = False
    except Exception:
        pass
    timers = timers if timers is not None else {}
    t0 = time.perf_counter()
    qkv_packs, diag = evaluate_patch_norm_qkv(ops, cts, bw, norm1_plan,
                                              b=int(args.b), collect={} if collect else None,
                                              timers=timers)
    t_compute = time.perf_counter() - t0
    t0 = time.perf_counter()
    qkv_frames = [_pc.export_ct(session, c) for c in qkv_packs]
    t_export = time.perf_counter() - t0
    res = {"t_import_s": t_import, "t_compute_s": t_compute, "t_export_s": t_export,
           "counts": dict(ops.counts), "timers": timers,
           "levels": {"x": [int(c.level) for c in cts],
                      "patch": [int(c.level) for c in diag["patch_packs"]],
                      "norm1": [int(c.level) for c in diag["norm1_packs"]],
                      "qkv": [int(c.level) for c in qkv_packs]},
           "x_ct_bytes": [len(f) for f in frames],
           "qkv_ct_bytes": [len(f) for f in qkv_frames]}
    if collect:
        frames_diag = {
            "patch": [_pc.export_ct(session, c) for c in diag["patch_packs"]],
            "norm1": [_pc.export_ct(session, c) for c in diag["norm1_packs"]],
        }
        res["diag_frames"] = frames_diag
    return qkv_frames, res


def metrics(actual_list, target_list):
    a = np.stack(actual_list)
    t = np.stack(target_list)
    diff = a - t
    per = [float(np.linalg.norm(diff[i]) / max(np.linalg.norm(t[i]), 1e-30)) for i in range(len(a))]
    return {
        "rel_l2": float(np.linalg.norm(diff) / max(np.linalg.norm(t), 1e-30)),
        "max_abs": float(np.max(np.abs(diff))),
        "rmse": float(np.sqrt(np.mean(diff * diff))),
        "max_per_image_rel_l2": max(per),
        "per_image_rel_l2": per,
        "nonfinite": int((~np.isfinite(a)).sum()),
        "max_abs_target": float(np.max(np.abs(t))),
    }


def decode_packs(packs, c):
    return layout.unpack_columns(np.stack(packs), spec.M, spec.P, c)


def run_local(args, bw, cap, norm1_plan, out):
    from perseus import _pc
    work = out / "work"
    work.mkdir(parents=True, exist_ok=True)
    bundle = work / "eval.pckb"
    setup = ffn_ckks.keygen_client(args, bundle, out)
    client = setup["client"]
    session, sinfo = ffn_ckks.open_session(args, bundle)
    decoded = {"patch": [], "norm1": [], "qkv": []}
    per_image, timers_all, counts_total = [], {}, {}
    for i, name in enumerate(cap["names"]):
        pv = cap["pv"][i]
        vecs, _ = layout.pack_columns(pv)
        t0 = time.perf_counter()
        frames = [client.encrypt(v, 0) for v in vecs]
        t_enc = time.perf_counter() - t0
        with ffn_ckks.GPUSampler() as sampler:
            qkv_frames, info = run_eval(args, session, bw, norm1_plan, frames,
                                        collect=bool(args.collect))
        t0 = time.perf_counter()
        qkv = decode_packs([np.asarray(client.decrypt(fr)[0]).real for fr in qkv_frames], QKV_OUT)
        t_dec = time.perf_counter() - t0
        decoded["qkv"].append(qkv)
        if args.collect:
            decoded["patch"].append(decode_packs(
                [np.asarray(client.decrypt(fr)[0]).real for fr in info["diag_frames"]["patch"]], PATCH_OUT))
            decoded["norm1"].append(decode_packs(
                [np.asarray(client.decrypt(fr)[0]).real for fr in info["diag_frames"]["norm1"]], PATCH_OUT))
        for k, v in info["counts"].items():
            counts_total[k] = counts_total.get(k, 0) + int(v)
        for k, v in info["timers"].items():
            timers_all[k] = timers_all.get(k, 0.0) + v
        per_image.append({
            "name": name, "client_encrypt_s": t_enc, "client_decrypt_s": t_dec,
            "import_s": info["t_import_s"], "compute_s": info["t_compute_s"],
            "export_s": info["t_export_s"], "timers": info["timers"],
            "levels": info["levels"], "x_ct_bytes": sum(info["x_ct_bytes"]),
            "qkv_ct_bytes": sum(info["qkv_ct_bytes"]),
            "gpu": sampler.report(),
        })
        print(f"[local] {name}: compute {info['t_compute_s']:.1f}s", flush=True)
    return finish(args, bw, cap, norm1_plan, decoded, per_image, timers_all, counts_total,
                  setup, sinfo, out)


def _server_main(conn, args_dict):
    try:
        args = argparse.Namespace(**args_dict)
        plan = json.loads(Path(args.plan).read_text())
        bw, _ = load_block_weights(Path(args.weights))
        conn.send_bytes(b"ready")
        session = None
        while True:
            msg = conn.recv_bytes()
            if msg == b"open":
                session, info = ffn_ckks.open_session(args, Path(args.work) / "eval.pckb")
                conn.send_bytes(json.dumps({"session": info}).encode())
            elif msg == b"run":
                n = int.from_bytes(conn.recv_bytes(), "little")
                frames = [conn.recv_bytes() for _ in range(n)]
                with ffn_ckks.GPUSampler() as sampler:
                    qkv_frames, info = run_eval(args, session, bw, plan["norm1_rms"], frames,
                                                collect=False)
                conn.send_bytes(json.dumps({"stats": info, "gpu": sampler.report()}).encode())
                for fr in qkv_frames:
                    conn.send_bytes(fr)
                conn.send_bytes(b"end")
            elif msg == b"close":
                if session is not None:
                    session.close()
                break
            else:
                break
        conn.send_bytes(b"bye")
    except Exception:
        tb = traceback.format_exc()
        try:
            (Path(args_dict.get("work", "/tmp")) / "server_error.log").write_text(tb)
        except Exception:
            pass
        try:
            conn.send_bytes(json.dumps({"error": tb}).encode())
        except Exception:
            pass


def run_isolated(args, bw, cap, norm1_plan, out):
    work = out / "work"
    work.mkdir(parents=True, exist_ok=True)
    bundle = work / "eval.pckb"
    setup = ffn_ckks.keygen_client(args, bundle, out)
    client = setup["client"]
    ctx = get_context("spawn")
    parent, child = ctx.Pipe()
    sargs = {"plan": str(args.plan), "weights": str(args.weights), "work": str(work),
             "b": int(args.b), "pool": int(args.pool), "pt_slots": int(args.pt_slots),
             "encode_threads": int(args.encode_threads), "key_threads": int(args.key_threads)}
    proc = ctx.Process(target=_server_main, args=(child, sargs))
    proc.start()
    child.close()
    decoded = {"qkv": []}
    per_image, timers_all, counts_total = [], {}, {}
    session_info = None
    try:
        assert parent.recv_bytes() == b"ready"
        parent.send_bytes(b"open")
        session_info = json.loads(parent.recv_bytes())["session"]
        for i, name in enumerate(cap["names"]):
            vecs, _ = layout.pack_columns(cap["pv"][i])
            t0 = time.perf_counter()
            frames = [client.encrypt(v, 0) for v in vecs]
            t_enc = time.perf_counter() - t0
            parent.send_bytes(b"run")
            parent.send_bytes(len(frames).to_bytes(8, "little"))
            for fr in frames:
                parent.send_bytes(fr)
            stats = json.loads(parent.recv_bytes())
            qkv_frames = [parent.recv_bytes() for _ in range(30)]
            assert parent.recv_bytes() == b"end"
            t0 = time.perf_counter()
            qkv = decode_packs([np.asarray(client.decrypt(fr)[0]).real for fr in qkv_frames], QKV_OUT)
            t_dec = time.perf_counter() - t0
            decoded["qkv"].append(qkv)
            info = stats["stats"]
            for k, v in info["counts"].items():
                counts_total[k] = counts_total.get(k, 0) + int(v)
            for k, v in info["timers"].items():
                timers_all[k] = timers_all.get(k, 0.0) + v
            per_image.append({
                "name": name, "client_encrypt_s": t_enc, "client_decrypt_s": t_dec,
                "import_s": info["t_import_s"], "compute_s": info["t_compute_s"],
                "export_s": info["t_export_s"], "timers": info["timers"],
                "levels": info["levels"], "x_ct_bytes": sum(info["x_ct_bytes"]),
                "qkv_ct_bytes": sum(info["qkv_ct_bytes"]),
                "gpu": stats["gpu"],
            })
            print(f"[isolated] {name}: compute {info['t_compute_s']:.1f}s", flush=True)
        parent.send_bytes(b"close")
        assert parent.recv_bytes() == b"bye"
    finally:
        proc.join(timeout=120)
        if proc.is_alive():
            proc.terminate()
            proc.join()
    return finish(args, bw, cap, norm1_plan, decoded, per_image, timers_all, counts_total,
                  setup, session_info, out)


def finish(args, bw, cap, norm1_plan, decoded, per_image, timers_all, counts_total,
           setup, session_info, out):
    ex = exact_chain(cap["pv"], bw)
    res = {"mode": args.mode, "images": cap["names"], "b": int(args.b),
           "per_image": per_image, "counts_total": counts_total,
           "stage_timers_total": timers_all,
           "keygen": {k: v for k, v in setup.items() if k not in ("client", "keysource", "config")},
           "session": session_info}
    res["qkv_vs_exact"] = metrics(decoded["qkv"], ex["qkv"])
    res["qkv_vs_native"] = metrics(decoded["qkv"], cap["qkv_native"])
    if decoded.get("patch"):
        res["patch_vs_exact"] = metrics(decoded["patch"], ex["patch"])
        res["patch_vs_native"] = metrics(decoded["patch"], cap["block_in_native"])
        res["norm1_vs_exact"] = metrics(decoded["norm1"], ex["norm1"])
        res["norm1_vs_native"] = metrics(decoded["norm1"], cap["norm1_native"])
    else:
        # expected patch/norm1 error from the plaintext mirror is derivable only
        # from the exact chain; record native baseline for context.
        res["native_qkv_vs_exact"] = metrics(cap["qkv_native"], ex["qkv"])
    res["plan_sha256"] = ffn_ckks.sha256_file(Path(args.plan))
    res["capture_manifest_sha256"] = ffn_ckks.sha256_file(Path(args.capture) / "manifest.json")
    res["environment"] = ffn_ckks.env_versions()
    res["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (out / "results.json").write_text(json.dumps(res, indent=1))
    summary = {k: res[k] for k in ("mode", "images", "b", "counts_total",
                                   "stage_timers_total", "qkv_vs_exact", "qkv_vs_native")}
    summary["per_image"] = per_image
    summary["keygen"] = res["keygen"]
    summary["session"] = session_info
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mode", choices=["numpy", "local", "isolated"], default="isolated")
    ap.add_argument("--capture", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--split", default="test", choices=["calibration", "validation", "test", "all"])
    ap.add_argument("--images", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--b", type=int, default=spec.B_DEFAULT)
    ap.add_argument("--pool", type=int, default=512)
    ap.add_argument("--pt-slots", type=int, default=32)
    ap.add_argument("--encode-threads", type=int, default=8)
    ap.add_argument("--key-threads", type=int, default=16)
    ap.add_argument("--collect", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists() and not a.force:
        raise FileExistsError(out)
    out.mkdir(parents=True, exist_ok=True)
    plan = json.loads(Path(a.plan).read_text())
    bw, _ = load_block_weights(Path(a.weights))
    man = json.loads((Path(a.capture) / "manifest.json").read_text())
    names = ffn_ckks.select_images(man, a.split, a.images, a.limit)
    cap = load_capture(Path(a.capture), names, Path(a.weights))
    t0 = time.perf_counter()
    if a.mode == "numpy":
        # plaintext mirror using the same circuit functions on NumpyOps
        from perseus.impl.ops import NumpyOps
        ops = circuit.CountingOps(NumpyOps())
        decoded = {"patch": [], "norm1": [], "qkv": []}
        timers = {}
        for i, name in enumerate(cap["names"]):
            vecs, _ = layout.pack_columns(cap["pv"][i])
            coll = {}
            qkv_packs, diag = evaluate_patch_norm_qkv(ops, list(vecs), bw, plan["norm1_rms"],
                                                      b=int(a.b), collect=coll, timers=timers)
            decoded["qkv"].append(decode_packs(qkv_packs, QKV_OUT))
            decoded["patch"].append(decode_packs(diag["patch_packs"], PATCH_OUT))
            decoded["norm1"].append(decode_packs(diag["norm1_packs"], PATCH_OUT))
            print(f"[numpy] {name} done", flush=True)
        ex = exact_chain(cap["pv"], bw)
        res = {"mode": "numpy", "images": cap["names"], "b": int(a.b),
               "qkv_vs_exact": metrics(decoded["qkv"], ex["qkv"]),
               "qkv_vs_native": metrics(decoded["qkv"], cap["qkv_native"]),
               "patch_vs_exact": metrics(decoded["patch"], ex["patch"]),
               "patch_vs_native": metrics(decoded["patch"], cap["block_in_native"]),
               "norm1_vs_exact": metrics(decoded["norm1"], ex["norm1"]),
               "norm1_vs_native": metrics(decoded["norm1"], cap["norm1_native"]),
               "counts_total": dict(ops.counts), "timers": timers}
        (out / "results.json").write_text(json.dumps(res, indent=1))
        print(json.dumps({k: res[k] for k in ("mode", "images")}, indent=1))
        return 0
    if a.mode == "local":
        res = run_local(a, bw, cap, plan["norm1_rms"], out)
    else:
        res = run_isolated(a, bw, cap, plan["norm1_rms"], out)
    res["wall_s"] = time.perf_counter() - t0
    (out / "results.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({"mode": res["mode"], "images": res["images"],
                      "wall_s": res["wall_s"],
                      "qkv_vs_exact": res["qkv_vs_exact"]["rel_l2"],
                      "qkv_vs_native": res["qkv_vs_native"]["rel_l2"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
