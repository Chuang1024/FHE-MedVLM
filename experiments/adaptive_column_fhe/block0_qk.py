"""Partial encrypted image -> ... -> QKV -> window permutation -> RoPE -> QK^T scores.

The client encrypts official pixel_values; the evaluator runs the verified
window+RoPE chain and then computes, for every head and every 64-token window,
the full QK^T/√80 score matrix.  Scores are returned in a compact diagonal
layout: 16 ciphertexts (one per head), column l holds offset r = l-63
(l=0..126), row t holds score(t, t+r) when t and t+r are in the same 64-token
window, else 0.  This is the QK^T operator only; window softmax, AV, output
projection and residual are not implemented.

Level note: this chain uses the degree-32 norm1 plan
(results/plan_block0_partial_d32.json), which puts Q'/K' at level 38, QK^T at
40 and the masked/accumulated score at 42 (< level_limit=44).  The default
degree-44 plan would reach level 44 and cannot be used for QK^T in the eager
session.

Keys: 148 rotation keys = the 26 window/RoPE steps + all ±1..±63 row shifts;
1 relin key; keygen ~28 s, bundle ~12.95 GB, arena ~50.1 GB (pool 512).
"""
from __future__ import annotations

import argparse
import json
import time
import traceback
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from route_a.qwen25vl.positions import window_plan, vision_rope_angles

from . import block0_partial, block0_rope, circuit, ffn_ckks, layout, spec

M, P, S = spec.M, spec.P, spec.S
HEADS = block0_rope.HEADS
HEAD_DIM = block0_rope.HEAD_DIM
PAD_DIM = block0_rope.PAD_DIM
QKV_PACKS = block0_rope.QKV_PACKS
ROT_STEPS = sorted(set(block0_rope.ROT_STEPS) |
                   set(range(1, 64)) |
                   {S - r for r in range(1, 64)})
N_SCORE = 127
R_MIN = -63


def score_masks():
    """For each offset r: slot l=r+63 gets row mask/sqrt(80), far rows zero."""
    t = np.arange(M)
    out = {}
    for r in range(R_MIN, 64):
        if r >= 0:
            valid = (t % 64 + r) <= 63
        else:
            valid = (t % 64) >= (-r)
        mask = np.zeros(S, dtype=np.float64)
        mask[(r - R_MIN) * M:(r - R_MIN + 1) * M] = valid.astype(np.float64) / np.sqrt(80.0)
        out[r] = mask
    return out


def score_diag_ref(q, k):
    """q,k: (256,16,80) window order -> (256,16,127) diagonal score tensor."""
    out = np.zeros((M, HEADS, N_SCORE), dtype=np.float64)
    for w in range(4):
        sl = slice(w * 64, (w + 1) * 64)
        qs = q[sl].transpose(1, 0, 2)
        ks = k[sl].transpose(1, 0, 2)
        sc = qs @ ks.transpose(0, 2, 1) / np.sqrt(80.0)  # (16,64,64)
        for t in range(64):
            for s in range(64):
                out[w * 64 + t, :, s - t - R_MIN] = sc[:, t, s]
    return out


def qk_scores(ops, q_packs, k_packs, timers=None, collect=None):
    """16 encrypted head-score packs in diagonal layout."""
    tm = timers if timers is not None else {}
    tm.setdefault("qk", 0.0)
    t0 = time.perf_counter()
    masks = score_masks()
    out = []
    for h in range(HEADS):
        q = q_packs[h]
        k = k_packs[h]
        acc = None
        for r in range(R_MIN, 64):
            if r == 0:
                ks = k
            else:
                ks = ops.rotate(k, r if r > 0 else S + r)
            prod = ops.mult(q, ks)
            sc = ops.rotate_and_sum(prod, M, P * M)
            masked = ops.mult_pt(sc, masks[r])
            acc = masked if acc is None else ops.add(acc, masked)
        out.append(acc)
        if collect is not None:
            collect[f"qk_h{h}"] = acc
    tm["qk"] += time.perf_counter() - t0
    return out


def evaluate_qk(ops, x_packs, bw, norm1_plan, b=8, collect=None, timers=None):
    tm = timers if timers is not None else {}
    out_packs, diag = block0_rope.evaluate_chain(ops, x_packs, bw, norm1_plan, b=b,
                                                collect=None, timers=tm)
    before = dict(ops.counts)
    q_packs = out_packs[:HEADS]
    k_packs = out_packs[HEADS:2 * HEADS]
    score_packs = qk_scores(ops, q_packs, k_packs, timers=tm, collect=collect)
    qk_counts = {k: int(ops.counts.get(k, 0) - before.get(k, 0)) for k in ops.counts}
    if collect is not None:
        collect.update({"diag": diag, "qk_counts": qk_counts})
    return score_packs, {"diag": diag, "qk_counts": qk_counts}


# ---------------------------------------------------------------------------
# evaluator/client
# ---------------------------------------------------------------------------
def run_eval(args, session, bw, norm1_plan, frames, timers=None):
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
    score_packs, info = evaluate_qk(ops, cts, bw, norm1_plan, b=int(args.b), timers=timers)
    t_compute = time.perf_counter() - t0
    t0 = time.perf_counter()
    out_frames = [_pc.export_ct(session, c) for c in score_packs]
    t_export = time.perf_counter() - t0
    res = {"t_import_s": t_import, "t_compute_s": t_compute, "t_export_s": t_export,
           "counts": dict(ops.counts), "qk_counts": info["qk_counts"],
           "timers": timers,
           "levels": {"x": [int(c.level) for c in cts],
                      "patch": [int(c.level) for c in info["diag"]["patch_packs"]],
                      "window": [int(c.level) for c in info["diag"]["win_packs"]],
                      "norm1": [int(c.level) for c in info["diag"]["norm1_packs"]],
                      "qkv": [int(c.level) for c in info["diag"]["qkv_packs"]],
                      "scores": [int(c.level) for c in score_packs]},
           "x_ct_bytes": [len(f) for f in frames],
           "out_ct_bytes": [len(f) for f in out_frames]}
    return out_frames, res


def decode_scores(packs):
    a = layout.unpack_columns(np.stack(packs), M, P, HEADS * PAD_DIM)
    return a.reshape(M, HEADS, PAD_DIM)[:, :, :N_SCORE]


def metrics(actual, target):
    a = np.asarray(actual, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    d = a - t
    per = [float(np.linalg.norm(d[i]) / max(np.linalg.norm(t[i]), 1e-30)) for i in range(len(a))]
    return {"rel_l2": float(np.linalg.norm(d) / max(np.linalg.norm(t), 1e-30)),
            "max_abs": float(np.max(np.abs(d))),
            "rmse": float(np.sqrt(np.mean(d * d))),
            "max_per_image_rel_l2": max(per), "per_image_rel_l2": per,
            "nonfinite": int((~np.isfinite(a)).sum()),
            "max_abs_target": float(np.max(np.abs(t)))}


def _references(cap, bw):
    plan = window_plan((1, 16, 16), 2, 14, 112)
    order = np.asarray(plan.patch_order)
    outs_ex, outs_nat = [], []
    for i in range(len(cap["pv"])):
        native = {"block_in": cap["block_in_native"][i][order],
                  "norm1": cap["norm1_native"][i][order],
                  "qkv": cap["qkv_native"][i][order]}
        ex = block0_rope.reference(cap["pv"][i], bw, plan.coords, native=native)
        outs_ex.append(score_diag_ref(ex["Q"], ex["K"]))
        outs_nat.append(score_diag_ref(ex["native_Q"], ex["native_K"]))
    return np.stack(outs_ex), np.stack(outs_nat)


def finish(args, cap, decoded, ex, nat, info_list, timers_all, counts_total, setup,
           session_info, out):
    res = {"mode": args.mode, "images": cap["names"], "b": int(args.b),
           "per_image": info_list, "counts_total": counts_total,
           "stage_timers_total": timers_all,
           "keygen": {k: v for k, v in setup.items() if k not in ("client", "keysource", "config")},
           "session": session_info,
           "rotation_steps": ROT_STEPS,
           "key_count": len(ROT_STEPS) + 1,
           "score_layout": "16 head packs, column l = offset r+63, row t = score(t,t+r) for same-window pairs; invalid=0",
           "levels": info_list[0]["levels"] if info_list else None,
           "Scores_vs_exact": metrics(np.stack(decoded), ex),
           "Scores_vs_native": metrics(np.stack(decoded), nat),
           "plan_sha256": ffn_ckks.sha256_file(Path(args.plan)),
           "capture_manifest_sha256": ffn_ckks.sha256_file(Path(args.capture) / "manifest.json"),
           "environment": ffn_ckks.env_versions(),
           "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (out / "results.json").write_text(json.dumps(res, indent=1))
    summary = {k: res[k] for k in ("mode", "images", "b", "counts_total", "stage_timers_total",
                                   "Scores_vs_exact", "Scores_vs_native", "rotation_steps",
                                   "key_count")}
    summary["per_image"] = info_list
    summary["keygen"] = res["keygen"]
    summary["session"] = session_info
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    return res


def run_numpy(args, bw, cap, norm1_plan, ex, nat, out):
    from perseus.impl.ops import NumpyOps
    ops = circuit.CountingOps(NumpyOps())
    decoded, timers = [], {}
    for i, name in enumerate(cap["names"]):
        vecs, _ = layout.pack_columns(cap["pv"][i])
        packs, info = evaluate_qk(ops, list(vecs), bw, norm1_plan, b=int(args.b), timers=timers)
        decoded.append(decode_scores(packs))
        print(f"[numpy] {name} done", flush=True)
    res = {"mode": "numpy", "images": cap["names"], "b": int(args.b),
           "counts_total": dict(ops.counts), "timers": timers,
           "Scores_vs_exact": metrics(np.stack(decoded), ex),
           "Scores_vs_native": metrics(np.stack(decoded), nat)}
    (out / "results.json").write_text(json.dumps(res, indent=1))
    return res


def run_local(args, bw, cap, norm1_plan, ex, nat, out):
    work = out / "work"
    work.mkdir(parents=True, exist_ok=True)
    bundle = work / "eval.pckb"
    setup = ffn_ckks.keygen_client(args, bundle, out, rot_steps=ROT_STEPS)
    client = setup["client"]
    session, sinfo = ffn_ckks.open_session(args, bundle, rot_steps=ROT_STEPS)
    decoded, info_list, timers_all, counts_total = [], [], {}, {}
    for i, name in enumerate(cap["names"]):
        vecs, _ = layout.pack_columns(cap["pv"][i])
        t0 = time.perf_counter()
        frames = [client.encrypt(v, 0) for v in vecs]
        t_enc = time.perf_counter() - t0
        with ffn_ckks.GPUSampler() as sampler:
            out_frames, info = run_eval(args, session, bw, norm1_plan, frames)
        t0 = time.perf_counter()
        packs = [np.asarray(client.decrypt(fr)[0]).real for fr in out_frames]
        sc = decode_scores(packs)
        t_dec = time.perf_counter() - t0
        decoded.append(sc)
        for key, val in info["counts"].items():
            counts_total[key] = counts_total.get(key, 0) + int(val)
        for key, val in info["timers"].items():
            timers_all[key] = timers_all.get(key, 0.0) + val
        info_list.append({"name": name, "client_encrypt_s": t_enc, "client_decrypt_s": t_dec,
                          "import_s": info["t_import_s"], "compute_s": info["t_compute_s"],
                          "export_s": info["t_export_s"], "timers": info["timers"],
                          "levels": info["levels"], "qk_counts": info["qk_counts"],
                          "x_ct_bytes": sum(info["x_ct_bytes"]),
                          "out_ct_bytes": sum(info["out_ct_bytes"]),
                          "gpu": sampler.report()})
        print(f"[local] {name}: compute {info['t_compute_s']:.1f}s", flush=True)
    return finish(args, cap, decoded, ex, nat, info_list, timers_all, counts_total,
                  setup, sinfo, out)


def _server_main(conn, args_dict):
    try:
        args = argparse.Namespace(**args_dict)
        plan = json.loads(Path(args.plan).read_text())
        bw, _ = block0_partial.load_block_weights(Path(args.weights))
        conn.send_bytes(b"ready")
        session = None
        while True:
            msg = conn.recv_bytes()
            if msg == b"open":
                session, info = ffn_ckks.open_session(args, Path(args.work) / "eval.pckb",
                                                      rot_steps=ROT_STEPS)
                conn.send_bytes(json.dumps({"session": info}).encode())
            elif msg == b"run":
                n = int.from_bytes(conn.recv_bytes(), "little")
                frames = [conn.recv_bytes() for _ in range(n)]
                with ffn_ckks.GPUSampler() as sampler:
                    out_frames, info = run_eval(args, session, bw, plan["norm1_rms"], frames)
                conn.send_bytes(json.dumps({"stats": info, "gpu": sampler.report()}).encode())
                for fr in out_frames:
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


def run_isolated(args, bw, cap, norm1_plan, ex, nat, out):
    work = out / "work"
    work.mkdir(parents=True, exist_ok=True)
    bundle = work / "eval.pckb"
    setup = ffn_ckks.keygen_client(args, bundle, out, rot_steps=ROT_STEPS)
    client = setup["client"]
    ctx = get_context("spawn")
    parent, child = ctx.Pipe()
    sargs = {"plan": str(args.plan), "weights": str(args.weights), "work": str(work),
             "b": int(args.b), "pool": int(args.pool), "pt_slots": int(args.pt_slots),
             "encode_threads": int(args.encode_threads), "key_threads": int(args.key_threads)}
    proc = ctx.Process(target=_server_main, args=(child, sargs))
    proc.start(); child.close()
    decoded, info_list, timers_all, counts_total = [], [], {}, {}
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
            out_frames = [parent.recv_bytes() for _ in range(HEADS)]
            assert parent.recv_bytes() == b"end"
            t0 = time.perf_counter()
            packs = [np.asarray(client.decrypt(fr)[0]).real for fr in out_frames]
            sc = decode_scores(packs)
            t_dec = time.perf_counter() - t0
            decoded.append(sc)
            info = stats["stats"]
            for key, val in info["counts"].items():
                counts_total[key] = counts_total.get(key, 0) + int(val)
            for key, val in info["timers"].items():
                timers_all[key] = timers_all.get(key, 0.0) + val
            info_list.append({"name": name, "client_encrypt_s": t_enc, "client_decrypt_s": t_dec,
                              "import_s": info["t_import_s"], "compute_s": info["t_compute_s"],
                              "export_s": info["t_export_s"], "timers": info["timers"],
                              "levels": info["levels"], "qk_counts": info["qk_counts"],
                              "x_ct_bytes": sum(info["x_ct_bytes"]),
                              "out_ct_bytes": sum(info["out_ct_bytes"]),
                              "gpu": stats["gpu"]})
            print(f"[isolated] {name}: compute {info['t_compute_s']:.1f}s", flush=True)
        parent.send_bytes(b"close")
        assert parent.recv_bytes() == b"bye"
    finally:
        proc.join(timeout=120)
        if proc.is_alive():
            proc.terminate(); proc.join()
    return finish(args, cap, decoded, ex, nat, info_list, timers_all, counts_total,
                  setup, session_info, out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mode", choices=["numpy", "local", "isolated"], default="isolated")
    ap.add_argument("--capture", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--plan", required=True, help="use plan_block0_partial_d32.json (level 38)")
    ap.add_argument("--split", default="test", choices=["calibration", "validation", "test", "all"])
    ap.add_argument("--images", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--b", type=int, default=spec.B_DEFAULT)
    ap.add_argument("--pool", type=int, default=512)
    ap.add_argument("--pt-slots", type=int, default=32)
    ap.add_argument("--encode-threads", type=int, default=8)
    ap.add_argument("--key-threads", type=int, default=16)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists() and not a.force:
        raise FileExistsError(out)
    out.mkdir(parents=True, exist_ok=True)
    plan = json.loads(Path(a.plan).read_text())
    bw, _ = block0_partial.load_block_weights(Path(a.weights))
    man = json.loads((Path(a.capture) / "manifest.json").read_text())
    names = ffn_ckks.select_images(man, a.split, a.images, a.limit)
    cap = block0_partial.load_capture(Path(a.capture), names, Path(a.weights))
    t0 = time.perf_counter()
    ex, nat = _references(cap, bw)
    if a.mode == "numpy":
        res = run_numpy(a, bw, cap, plan["norm1_rms"], ex, nat, out)
    elif a.mode == "local":
        res = run_local(a, bw, cap, plan["norm1_rms"], ex, nat, out)
    else:
        res = run_isolated(a, bw, cap, plan["norm1_rms"], ex, nat, out)
    res["wall_s"] = time.perf_counter() - t0
    (out / "results.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({"mode": res["mode"], "images": res["images"], "wall_s": res["wall_s"],
                      "Scores_vs_exact": res.get("Scores_vs_exact", {}).get("rel_l2"),
                      "Scores_vs_native": res.get("Scores_vs_native", {}).get("rel_l2")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
