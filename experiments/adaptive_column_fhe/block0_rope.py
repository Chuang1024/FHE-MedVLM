"""Partial encrypted image -> patch -> window order -> norm1 -> QKV -> 2D RoPE.

The client runs the official deterministic preprocessing and encrypts the
256x1176 `pixel_values` as 10 column-packed ciphertexts.  The evaluator then
computes in one continuous ciphertext chain:

    pixel_values --patch Conv3d--> 256x1280 (processor order)
                 --window permutation--> 256x1280 (window order)
                 --RMSNorm(norm1)--> 256x1280
                 --QKV linear+bias--> 256x3840, packed as 48 per-head packs
                 --2-D RoPE on Q,K--> Q', K', V

and returns the 48 encrypted packs (Q' 16, K' 16, V 16).  The window
permutation is a 15-stage-free block-bit gadget: window order differs from
processor order by a permutation of the 16 blocks of 16 rows (two adjacent
block-bit swaps), implemented with four masked slot rotations.  2-D RoPE is
two column shifts (40 and 88 columns) plus public cos/sin masks.  No attention
is computed; QK^T / window softmax / AV / output projection / residual remain
the next blockers.

Keys: the existing 22 BSGS rotation steps plus {16, 32, 32752, 32736} for the
row-block swaps; RoPE uses the already-present 10240 and 22528 steps.
"""
from __future__ import annotations

import argparse
import json
import time
import traceback
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from route_a.qwen25vl.positions import vision_rope_angles, window_plan

from . import block0_partial, circuit, ffn_ckks, layout, spec
from .vision_capture import LocalVisionWeights

HEADS = 16
HEAD_DIM = 80
PAD_DIM = 128
QKV_PACKS = 48
S = spec.S
M = spec.M
ROT_STEPS = sorted(set(ffn_ckks.rotation_steps_for_b(spec.B_DEFAULT)) |
                   {16, 32, S - 16, S - 32})


# ---------------------------------------------------------------------------
# public masks and reference helpers
# ---------------------------------------------------------------------------
def _row_block_mask(cond, m=M, p=spec.P):
    t = np.arange(m)
    sel = cond(t // 16).astype(np.float64)
    return np.tile(sel, p)


def window_masks(m=M, p=spec.P):
    return {
        "a1": _row_block_mask(lambda b: b % 4 == 1, m, p),   # -> +1 block (right 16)
        "b1": _row_block_mask(lambda b: b % 4 == 2, m, p),   # -> -1 block (left 16)
        "k1": _row_block_mask(lambda b: (b % 4 == 0) | (b % 4 == 3), m, p),
        "a2": _row_block_mask(lambda b: (b % 8 == 2) | (b % 8 == 3), m, p),  # -> +2 blocks
        "b2": _row_block_mask(lambda b: (b % 8 == 4) | (b % 8 == 5), m, p),  # -> -2 blocks
        "k2": _row_block_mask(lambda b: (b % 8 == 0) | (b % 8 == 1) |
                              (b % 8 == 6) | (b % 8 == 7), m, p),
    }


def rope_masks(coords, m=M, p=spec.P):
    cos, sin = vision_rope_angles(coords, head_dim=HEAD_DIM, theta=10000.0)
    cos_vec = np.zeros(m * p)
    sin_vec = np.zeros(m * p)
    for l in range(HEAD_DIM):
        cos_vec[l * m:(l + 1) * m] = cos[:, l]
        sin_vec[l * m:(l + 1) * m] = sin[:, l]
    pos = np.zeros(m * p)
    neg = np.zeros(m * p)
    for l in range(HEAD_DIM // 2):
        pos[l * m:(l + 1) * m] = -1.0
        neg[(l + HEAD_DIM // 2) * m:(l + HEAD_DIM // 2 + 1) * m] = 1.0
    return {"cos": cos_vec, "sin": sin_vec, "pos": pos, "neg": neg,
            "cos_2d": cos, "sin_2d": sin}


def window_permute(ops, x, masks=None):
    """Permute rows of a column-packed ciphertext from processor to window order."""
    wm = window_masks() if masks is None else masks
    t = ops.add(ops.add(ops.rotate(ops.mult_pt(x, wm["a1"]), S - 16),
                        ops.rotate(ops.mult_pt(x, wm["b1"]), 16)),
                ops.mult_pt(x, wm["k1"]))
    u = ops.add(ops.add(ops.rotate(ops.mult_pt(t, wm["a2"]), S - 32),
                        ops.rotate(ops.mult_pt(t, wm["b2"]), 32)),
                ops.mult_pt(t, wm["k2"]))
    return u


def rope_pack(ops, x, rm):
    """Apply 2-D RoPE to one 80-dim head pack (columns 80..127 are zero)."""
    r1 = ops.mult_pt(ops.rotate(x, 40 * M), rm["pos"])
    r2 = ops.mult_pt(ops.rotate(x, 88 * M), rm["neg"])
    rh = ops.add(r1, r2)
    return ops.add(ops.mult_pt(x, rm["cos"]), ops.mult_pt(rh, rm["sin"]))


def qkv_head_weights(bw):
    wq = bw["qkv_w"]
    bq = bw["qkv_b"]
    wp = np.zeros((QKV_PACKS * PAD_DIM, spec.INPUT), dtype=np.float64)
    bp = np.zeros(QKV_PACKS * PAD_DIM, dtype=np.float64)
    for h in range(HEADS):
        for d in range(HEAD_DIM):
            for j, off in enumerate((0, 1280, 2560)):
                dest = (j * HEADS + h) * PAD_DIM + d
                src = off + h * HEAD_DIM + d
                wp[dest] = wq[src]
                bp[dest] = bq[src]
    return wp, bp


def _rope_ref(qkv_heads, cos, sin):
    """qkv_heads: (M,3,16,80) -> q',k',v (M,16,80) each."""
    def rope(q):
        rot = np.concatenate([-q[..., 40:], q[..., :40]], axis=-1)
        return q * cos[:, None, :] + rot * sin[:, None, :]
    return rope(qkv_heads[:, 0]), rope(qkv_heads[:, 1]), qkv_heads[:, 2]


def reference(pv, bw, coords, native=None, eps=spec.EPS):
    """Exact FP64 chain in window order, plus padded native references."""
    plan = window_plan((1, 16, 16), 2, 14, 112)
    order = np.asarray(plan.patch_order)
    patch_proc = pv @ bw["patch_w"].T
    patch = patch_proc[order]
    norm1 = layout.rmsnorm(patch, bw["norm1_gamma"], eps)
    qkv = norm1 @ bw["qkv_w"].T + bw["qkv_b"]
    heads = qkv.reshape(M, 3, HEADS, HEAD_DIM)
    cos, sin = vision_rope_angles(coords, head_dim=HEAD_DIM, theta=10000.0)
    q, k, v = _rope_ref(heads, cos, sin)
    out = {"patch_proc": patch_proc, "patch": patch, "norm1": norm1, "qkv": qkv,
           "Q": q, "K": k, "V": v, "qkv_padded": pad_qkv(qkv)}
    if native is not None:
        nheads = native["qkv"].reshape(M, 3, HEADS, HEAD_DIM)
        nq, nk, nv = _rope_ref(nheads, cos, sin)
        out["native_patch"] = native["block_in"]
        out["native_norm1"] = native["norm1"]
        out["native_qkv"] = native["qkv"]
        out["native_qkv_padded"] = pad_qkv(native["qkv"])
        out["native_Q"], out["native_K"], out["native_V"] = nq, nk, nv
    return out


def pad_qkv(qkv):
    """(M,3840) -> (M,48,128) per-head padded layout (matches server packs)."""
    qkv = np.asarray(qkv, dtype=np.float64).reshape(M, 3, HEADS, HEAD_DIM)
    out = np.zeros((M, 3, HEADS, PAD_DIM), dtype=np.float64)
    out[:, :, :, :HEAD_DIM] = qkv
    return out.reshape(M, QKV_PACKS * PAD_DIM)


def unpack_qkv_packs(packs):
    """48 packs -> (M,48,128) and Q/K/V views (M,16,80)."""
    a = layout.unpack_columns(np.stack(packs), M, spec.P, QKV_PACKS * PAD_DIM)
    a = a.reshape(M, 3, HEADS, PAD_DIM)
    return a.reshape(M, QKV_PACKS * PAD_DIM), a[:, 0, :, :HEAD_DIM], a[:, 1, :, :HEAD_DIM], a[:, 2, :, :HEAD_DIM]


# ---------------------------------------------------------------------------
# circuit
# ---------------------------------------------------------------------------
def evaluate_chain(ops, x_packs, bw, norm1_plan, b=8, collect=None, timers=None):
    tm = timers if timers is not None else {}
    for k in ("patch", "window", "norm1", "qkv", "rope"):
        tm.setdefault(k, 0.0)
    wm = window_masks()
    plan = window_plan((1, 16, 16), 2, 14, 112)
    rm = rope_masks(plan.coords)
    wp, bp = qkv_head_weights(bw)

    t0 = time.perf_counter()
    w_patch = np.zeros((1280, spec.INPUT), dtype=np.float64)
    w_patch[:, :1176] = bw["patch_w"]
    baby_x = circuit.baby_rotations(ops, x_packs, b, M)
    inputs = list(range(spec.I_PACKS))
    patch_packs = [circuit.linear_output(ops, baby_x, w_patch, None, o, inputs, b, M, spec.P)
                   for o in range(spec.O_PACKS)]
    tm["patch"] += time.perf_counter() - t0

    t0 = time.perf_counter()
    win_packs = [window_permute(ops, p, wm) for p in patch_packs]
    tm["window"] += time.perf_counter() - t0

    t0 = time.perf_counter()
    z, r = circuit.rmsnorm_packs(ops, win_packs, norm1_plan, M, spec.P)
    g_packs = block0_partial.gamma_packs(bw["norm1_gamma"], M, spec.P)
    n1_packs = [ops.mult_pt(z[i], g_packs[i]) for i in range(spec.I_PACKS)]
    tm["norm1"] += time.perf_counter() - t0

    t0 = time.perf_counter()
    baby_n1 = circuit.baby_rotations(ops, n1_packs, b, M)
    qkv_packs = [circuit.linear_output(ops, baby_n1, wp, bp, o, inputs, b, M, spec.P)
                 for o in range(QKV_PACKS)]
    tm["qkv"] += time.perf_counter() - t0

    t0 = time.perf_counter()
    out = list(qkv_packs)
    for h in range(HEADS):
        out[h] = rope_pack(ops, qkv_packs[h], rm)
        out[HEADS + h] = rope_pack(ops, qkv_packs[HEADS + h], rm)
    tm["rope"] += time.perf_counter() - t0

    if collect is not None:
        collect.update({"patch_packs": patch_packs, "win_packs": win_packs,
                        "norm1_packs": n1_packs, "qkv_packs": qkv_packs,
                        "out_packs": out, "r": r})
    return out, {"patch_packs": patch_packs, "win_packs": win_packs,
                 "norm1_packs": n1_packs, "qkv_packs": qkv_packs, "r": r}


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------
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


def _stack_metrics(actuals, targets, name):
    return metrics(np.stack(actuals), np.stack(targets))


# ---------------------------------------------------------------------------
# evaluator/server
# ---------------------------------------------------------------------------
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
    out_packs, diag = evaluate_chain(ops, cts, bw, norm1_plan, b=int(args.b),
                                     collect={} if collect else None, timers=timers)
    t_compute = time.perf_counter() - t0
    t0 = time.perf_counter()
    out_frames = [_pc.export_ct(session, c) for c in out_packs]
    t_export = time.perf_counter() - t0
    res = {"t_import_s": t_import, "t_compute_s": t_compute, "t_export_s": t_export,
           "counts": dict(ops.counts), "timers": timers,
           "levels": {"x": [int(c.level) for c in cts],
                      "patch": [int(c.level) for c in diag["patch_packs"]],
                      "window": [int(c.level) for c in diag["win_packs"]],
                      "norm1": [int(c.level) for c in diag["norm1_packs"]],
                      "qkv": [int(c.level) for c in diag["qkv_packs"]],
                      "out": [int(c.level) for c in out_packs]},
           "x_ct_bytes": [len(f) for f in frames],
           "out_ct_bytes": [len(f) for f in out_frames]}
    if collect:
        res["diag_frames"] = {
            "patch": [_pc.export_ct(session, c) for c in diag["patch_packs"]],
            "window": [_pc.export_ct(session, c) for c in diag["win_packs"]],
            "norm1": [_pc.export_ct(session, c) for c in diag["norm1_packs"]],
            "qkv": [_pc.export_ct(session, c) for c in diag["qkv_packs"]],
        }
    return out_frames, res


# ---------------------------------------------------------------------------
# client modes
# ---------------------------------------------------------------------------
def decode_diag(client, info, out):
    d = {}
    packs = {k: [np.asarray(client.decrypt(fr)[0]).real for fr in info["diag_frames"][k]]
             for k in ("patch", "window", "norm1", "qkv")}
    d["patch_proc"] = layout.unpack_columns(np.stack(packs["patch"]), M, spec.P, 1280)
    d["patch_win"] = layout.unpack_columns(np.stack(packs["window"]), M, spec.P, 1280)
    d["norm1"] = layout.unpack_columns(np.stack(packs["norm1"]), M, spec.P, 1280)
    d["qkv_padded"] = layout.unpack_columns(np.stack(packs["qkv"]), M, spec.P, QKV_PACKS * PAD_DIM)
    return d


def finish(args, bw, cap, res_dir, decoded, ex, cap_ref, info_list, timers_all, counts_total,
           setup, session_info, out):
    out_dir = out
    res = {"mode": args.mode, "images": cap["names"], "b": int(args.b),
           "per_image": info_list, "counts_total": counts_total,
           "stage_timers_total": timers_all,
           "keygen": {k: v for k, v in setup.items() if k not in ("client", "keysource", "config")},
           "session": session_info,
           "rope_rot_steps": ROT_STEPS,
           "levels": info_list[0]["levels"] if info_list else None}
    # outputs
    if decoded.get("Q"):
        res["Q_vs_exact"] = _stack_metrics(decoded["Q"], ex["Q"], "Q")
        res["K_vs_exact"] = _stack_metrics(decoded["K"], ex["K"], "K")
        res["V_vs_exact"] = _stack_metrics(decoded["V"], ex["V"], "V")
        if "native_Q" in ex:
            res["Q_vs_native_rope"] = _stack_metrics(decoded["Q"], ex["native_Q"], "Qn")
            res["K_vs_native_rope"] = _stack_metrics(decoded["K"], ex["native_K"], "Kn")
            res["V_vs_native"] = _stack_metrics(decoded["V"], ex["native_V"], "Vn")
            res["native_Q_vs_exact"] = _stack_metrics(ex["native_Q"], ex["Q"], "nQ")
            res["native_K_vs_exact"] = _stack_metrics(ex["native_K"], ex["K"], "nK")
            res["native_V_vs_exact"] = _stack_metrics(ex["native_V"], ex["V"], "nV")
        if decoded.get("qkv_padded"):
            res["qkv_vs_exact"] = _stack_metrics(decoded["qkv_padded"], ex["qkv_padded"], "qkv")
            if "native_qkv_padded" in ex:
                res["qkv_vs_native"] = _stack_metrics(decoded["qkv_padded"], ex["native_qkv_padded"], "qkvn")
        if decoded.get("patch_proc"):
            res["patch_proc_vs_exact"] = _stack_metrics(decoded["patch_proc"], ex["patch_proc"], "p")
            res["patch_win_vs_exact"] = _stack_metrics(decoded["patch_win"], ex["patch"], "pw")
            res["patch_win_vs_native"] = _stack_metrics(decoded["patch_win"], ex["native_patch"], "pwn")
        if decoded.get("norm1"):
            res["norm1_vs_exact"] = _stack_metrics(decoded["norm1"], ex["norm1"], "n1")
            res["norm1_vs_native"] = _stack_metrics(decoded["norm1"], ex["native_norm1"], "n1n")
    res["plan_sha256"] = ffn_ckks.sha256_file(Path(args.plan))
    res["capture_manifest_sha256"] = ffn_ckks.sha256_file(Path(args.capture) / "manifest.json")
    res["environment"] = ffn_ckks.env_versions()
    res["rope_masks_sha256"] = ffn_ckks.sha256_array(np.stack([
        window_masks()["a1"], window_masks()["b1"], window_masks()["k1"],
        window_masks()["a2"], window_masks()["b2"], window_masks()["k2"],
        rope_masks(window_plan((1, 16, 16), 2, 14, 112).coords)["cos"],
        rope_masks(window_plan((1, 16, 16), 2, 14, 112).coords)["sin"]]))
    res["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (out_dir / "results.json").write_text(json.dumps(res, indent=1))
    summary = {k: res[k] for k in ("mode", "images", "b", "counts_total", "stage_timers_total",
                                   "Q_vs_exact", "K_vs_exact", "V_vs_exact",
                                   "Q_vs_native_rope", "K_vs_native_rope", "V_vs_native",
                                   "qkv_vs_exact", "qkv_vs_native",
                                   "patch_win_vs_native", "norm1_vs_native") if k in res}
    summary["per_image"] = info_list
    summary["keygen"] = res["keygen"]
    summary["session"] = session_info
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    return res


def _load_capture_and_exact(args, names, bw, cap):
    plan = window_plan((1, 16, 16), 2, 14, 112)
    order = np.asarray(plan.patch_order)
    # block0_partial.load_capture already converts the native window-order taps
    # to processor order ([:, argsort(patch_order)]); convert them back to the
    # window order used by this chain.
    outs = []
    for i in range(len(cap["pv"])):
        native = {"block_in": cap["block_in_native"][i][order],
                  "norm1": cap["norm1_native"][i][order],
                  "qkv": cap["qkv_native"][i][order]}
        outs.append(reference(cap["pv"][i], bw, plan.coords, native=native))
    return {k: np.stack([o[k] for o in outs]) for k in outs[0]}


def run_local(args, bw, cap, norm1_plan, ex, out):
    work = out / "work"
    work.mkdir(parents=True, exist_ok=True)
    bundle = work / "eval.pckb"
    setup = ffn_ckks.keygen_client(args, bundle, out, rot_steps=ROT_STEPS)
    client = setup["client"]
    session, sinfo = ffn_ckks.open_session(args, bundle, rot_steps=ROT_STEPS)
    decoded = {"Q": [], "K": [], "V": []}
    if args.collect:
        decoded.update({"patch_proc": [], "patch_win": [], "norm1": [], "qkv_padded": []})
    info_list, timers_all, counts_total = [], {}, {}
    for i, name in enumerate(cap["names"]):
        vecs, _ = layout.pack_columns(cap["pv"][i])
        t0 = time.perf_counter()
        frames = [client.encrypt(v, 0) for v in vecs]
        t_enc = time.perf_counter() - t0
        with ffn_ckks.GPUSampler() as sampler:
            out_frames, info = run_eval(args, session, bw, norm1_plan, frames, collect=bool(args.collect))
        t0 = time.perf_counter()
        packs = [np.asarray(client.decrypt(fr)[0]).real for fr in out_frames]
        _, q, k, v = unpack_qkv_packs(packs)
        t_dec = time.perf_counter() - t0
        decoded["Q"].append(q); decoded["K"].append(k); decoded["V"].append(v)
        if args.collect:
            diag = decode_diag(client, info, out)
            for key in ("patch_proc", "patch_win", "norm1", "qkv_padded"):
                decoded[key].append(diag[key])
        for key, val in info["counts"].items():
            counts_total[key] = counts_total.get(key, 0) + int(val)
        for key, val in info["timers"].items():
            timers_all[key] = timers_all.get(key, 0.0) + val
        info_list.append({"name": name, "client_encrypt_s": t_enc, "client_decrypt_s": t_dec,
                          "import_s": info["t_import_s"], "compute_s": info["t_compute_s"],
                          "export_s": info["t_export_s"], "timers": info["timers"],
                          "levels": info["levels"],
                          "x_ct_bytes": sum(info["x_ct_bytes"]),
                          "out_ct_bytes": sum(info["out_ct_bytes"]),
                          "gpu": sampler.report()})
        print(f"[local] {name}: compute {info['t_compute_s']:.1f}s", flush=True)
    return finish(args, bw, cap, None, decoded, ex, None, info_list, timers_all,
                  counts_total, setup, sinfo, out)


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
                    out_frames, info = run_eval(args, session, bw, plan["norm1_rms"], frames, collect=False)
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


def run_isolated(args, bw, cap, norm1_plan, ex, out):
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
    decoded = {"Q": [], "K": [], "V": []}
    info_list, timers_all, counts_total = [], {}, {}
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
            out_frames = [parent.recv_bytes() for _ in range(QKV_PACKS)]
            assert parent.recv_bytes() == b"end"
            t0 = time.perf_counter()
            packs = [np.asarray(client.decrypt(fr)[0]).real for fr in out_frames]
            _, q, k, v = unpack_qkv_packs(packs)
            t_dec = time.perf_counter() - t0
            decoded["Q"].append(q); decoded["K"].append(k); decoded["V"].append(v)
            info = stats["stats"]
            for key, val in info["counts"].items():
                counts_total[key] = counts_total.get(key, 0) + int(val)
            for key, val in info["timers"].items():
                timers_all[key] = timers_all.get(key, 0.0) + val
            info_list.append({"name": name, "client_encrypt_s": t_enc, "client_decrypt_s": t_dec,
                              "import_s": info["t_import_s"], "compute_s": info["t_compute_s"],
                              "export_s": info["t_export_s"], "timers": info["timers"],
                              "levels": info["levels"],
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
    return finish(args, bw, cap, None, decoded, ex, None, info_list, timers_all,
                  counts_total, setup, session_info, out)


def run_numpy(args, bw, cap, norm1_plan, ex, out):
    from perseus.impl.ops import NumpyOps
    ops = circuit.CountingOps(NumpyOps())
    decoded = {"Q": [], "K": [], "V": [], "patch_proc": [], "patch_win": [], "norm1": [], "qkv_padded": []}
    timers = {}
    for i, name in enumerate(cap["names"]):
        vecs, _ = layout.pack_columns(cap["pv"][i])
        coll = {}
        out_packs, diag = evaluate_chain(ops, list(vecs), bw, norm1_plan, b=int(args.b),
                                         collect=coll, timers=timers)
        # decode directly from plaintext packs via unpack of slot values
        def dec(packs, c):
            return layout.unpack_columns(np.stack([np.asarray(p) for p in packs]), M, spec.P, c)
        a = dec(out_packs, QKV_PACKS * PAD_DIM).reshape(M, 3, HEADS, PAD_DIM)
        decoded["Q"].append(a[:, 0, :, :HEAD_DIM]); decoded["K"].append(a[:, 1, :, :HEAD_DIM])
        decoded["V"].append(a[:, 2, :, :HEAD_DIM])
        decoded["patch_proc"].append(dec(diag["patch_packs"], 1280))
        decoded["patch_win"].append(dec(diag["win_packs"], 1280))
        decoded["norm1"].append(dec(diag["norm1_packs"], 1280))
        decoded["qkv_padded"].append(dec(diag["qkv_packs"], QKV_PACKS * PAD_DIM))
        print(f"[numpy] {name} done", flush=True)
    res = {"mode": "numpy", "images": cap["names"], "b": int(args.b),
           "counts_total": dict(ops.counts), "timers": timers}
    for k in ("Q", "K", "V"):
        res[f"{k}_vs_exact"] = _stack_metrics(decoded[k], ex[k], k)
        res[f"{k}_vs_native_rope"] = _stack_metrics(decoded[k], ex[f"native_{k}"], k)
    res["qkv_vs_exact"] = _stack_metrics(decoded["qkv_padded"], ex["qkv_padded"], "qkv")
    res["qkv_vs_native"] = _stack_metrics(decoded["qkv_padded"], ex["native_qkv_padded"], "qkvn")
    res["patch_proc_vs_exact"] = _stack_metrics(decoded["patch_proc"], ex["patch_proc"], "p")
    res["patch_win_vs_exact"] = _stack_metrics(decoded["patch_win"], ex["patch"], "pw")
    res["patch_win_vs_native"] = _stack_metrics(decoded["patch_win"], ex["native_patch"], "pwn")
    res["norm1_vs_exact"] = _stack_metrics(decoded["norm1"], ex["norm1"], "n1")
    res["norm1_vs_native"] = _stack_metrics(decoded["norm1"], ex["native_norm1"], "n1n")
    res["native_Q_vs_exact"] = _stack_metrics(ex["native_Q"], ex["Q"], "nQ")
    res["native_K_vs_exact"] = _stack_metrics(ex["native_K"], ex["K"], "nK")
    res["native_V_vs_exact"] = _stack_metrics(ex["native_V"], ex["V"], "nV")
    (out / "results.json").write_text(json.dumps(res, indent=1))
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
    bw, _ = block0_partial.load_block_weights(Path(a.weights))
    man = json.loads((Path(a.capture) / "manifest.json").read_text())
    names = ffn_ckks.select_images(man, a.split, a.images, a.limit)
    cap = block0_partial.load_capture(Path(a.capture), names, Path(a.weights))
    t0 = time.perf_counter()
    ex = _load_capture_and_exact(a, names, bw, cap)
    if a.mode == "numpy":
        res = run_numpy(a, bw, cap, plan["norm1_rms"], ex, out)
    elif a.mode == "local":
        res = run_local(a, bw, cap, plan["norm1_rms"], ex, out)
    else:
        res = run_isolated(a, bw, cap, plan["norm1_rms"], ex, out)
    res["wall_s"] = time.perf_counter() - t0
    (out / "results.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({"mode": res["mode"], "images": res["images"], "wall_s": res["wall_s"],
                      "Q_vs_exact": res.get("Q_vs_exact", {}).get("rel_l2"),
                      "K_vs_exact": res.get("K_vs_exact", {}).get("rel_l2"),
                      "V_vs_exact": res.get("V_vs_exact", {}).get("rel_l2"),
                      "Q_vs_native": res.get("Q_vs_native_rope", {}).get("rel_l2"),
                      "K_vs_native": res.get("K_vs_native_rope", {}).get("rel_l2")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
