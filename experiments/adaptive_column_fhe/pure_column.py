"""Small real-CKKS zero-rotation pure-column control for the linear kernel.

The task-book example is verified exactly::

    X[:,0] = [1,3,7,9], X[:,1] = [2,4,8,10]
    W[j,:] = [5,6] for every output j
    5*[1,3,7,9] + 6*[2,4,8,10] = [17,39,83,105]

In the pure-column layout each ciphertext holds one feature across the M
token rows.  Output column j is ``sum_i W[j,i] C_i + b_j``; no rotation key is
needed and no rotation is executed (the key bundle has the relinearization key
only).  The weight is a *broadcast plaintext vector* on the M rows, multiplied
with ``mult_pt``; a true scalar multiplication is also run for comparison.

A second, same-size 256-row example compares the pure-column kernel with the
hybrid P=128 BSGS kernel (one input and one output pack) so the rotation and
multiplication counts are measured on identical data.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from . import circuit, layout, spec
from . import ffn_ckks

CLI_EXAMPLE_X = np.array([[1.0, 2.0], [3.0, 4.0], [7.0, 8.0], [9.0, 10.0]])
CLI_EXAMPLE_W = np.array([[5.0, 6.0], [5.0, 6.0]])
CLI_EXAMPLE_Y = np.array([[17.0, 17.0], [39.0, 39.0], [83.0, 83.0], [105.0, 105.0]])


def sync():
    import torch
    try:
        from perseus import _pc
        _pc.device_sync()
    except Exception:
        pass
    try:
        torch.cuda.synchronize()
    except Exception:
        pass


def numpy_check():
    y = np.stack([CLI_EXAMPLE_W[j] @ CLI_EXAMPLE_X.T for j in range(2)], axis=1)
    np.testing.assert_array_equal(y, CLI_EXAMPLE_Y)
    return y


def _new_client(args):
    from perseus import _pc
    cfg = ffn_ckks.make_config()
    keys = _pc.KeySource.generate(list(args.rot_steps), conj=False, layout="dense")
    kwargs = dict(pool=int(args.pool), pt_slots=int(args.pt_slots),
                  encode_threads=int(args.encode_threads))
    manifest = _pc.Session.key_manifest(cfg, keys, **kwargs)
    secret = _pc.ClientSecret.generate()
    client = _pc.Client(secret, chain="n32", complex=True)
    bundle = Path(args.work) / "eval.pckb"
    t0 = time.perf_counter()
    stats = client.keygen(manifest, str(bundle), threads=int(args.key_threads))
    keygen_s = time.perf_counter() - t0
    return cfg, keys, kwargs, client, bundle, stats, keygen_s


def run_perseus(args, out):
    from perseus import _pc
    from perseus.impl.ops import FheOps
    out.mkdir(parents=True, exist_ok=True)
    Path(args.work).mkdir(parents=True, exist_ok=True)
    results = {"mode": "perseus", "example": CLI_EXAMPLE_Y.tolist()}

    # --- pure column: no rotation keys at all ---
    args.rot_steps = []
    cfg, keys, kwargs, client, bundle, kstats, keygen_s = _new_client(args)
    t0 = time.perf_counter()
    session = _pc.Session.from_bundle(cfg, keys, str(bundle), **kwargs).complete_setup()
    setup_s = time.perf_counter() - t0
    ops = circuit.CountingOps(FheOps.from_session(session))
    fhe = session.fhe
    # encrypt the two feature columns in slots 0..3
    x = CLI_EXAMPLE_X
    t0 = time.perf_counter()
    cts = []
    for i in range(x.shape[1]):
        vec = np.zeros(spec.S)
        vec[:x.shape[0]] = x[:, i]
        cts.append(_pc.import_ct(session, client.encrypt(vec, 0)))
    sync()
    enc_import_s = time.perf_counter() - t0
    outs_bcast, outs_scalar = [], []
    times_bcast, times_scalar = [], []
    for j in range(CLI_EXAMPLE_W.shape[0]):
        # broadcast plaintext multiplication: coefficient on every row
        t0 = time.perf_counter()
        y = None
        for i in range(x.shape[1]):
            v = np.full(spec.S, float(CLI_EXAMPLE_W[j, i]))
            t = ops.mult_pt(cts[i], v)
            y = t if y is None else ops.add(y, t)
        sync()
        times_bcast.append(time.perf_counter() - t0)
        outs_bcast.append(y)
        # true scalar multiplication (multScalar)
        t0 = time.perf_counter()
        y2 = None
        for i in range(x.shape[1]):
            t = ops.mult(cts[i], float(CLI_EXAMPLE_W[j, i]))
            y2 = t if y2 is None else ops.add(y2, t)
        sync()
        times_scalar.append(time.perf_counter() - t0)
        outs_scalar.append(y2)
    dec_b, dec_s = [], []
    for j in range(2):
        dec_b.append(np.asarray(client.decrypt(_pc.export_ct(session, outs_bcast[j]))[0]).real[:4])
        dec_s.append(np.asarray(client.decrypt(_pc.export_ct(session, outs_scalar[j]))[0]).real[:4])
    got_b = np.stack(dec_b, axis=1)
    got_s = np.stack(dec_s, axis=1)
    results["pure_column_example"] = {
        "expected": CLI_EXAMPLE_Y.tolist(),
        "broadcast_mult_pt": got_b.tolist(),
        "true_scalar_mult": got_s.tolist(),
        "max_abs_broadcast": float(np.max(np.abs(got_b - CLI_EXAMPLE_Y))),
        "max_abs_scalar": float(np.max(np.abs(got_s - CLI_EXAMPLE_Y))),
        "rotations": int(ops.counts.get("rotations", 0)),
        "ct_x_pt": int(ops.counts.get("ct_x_pt", 0)),
        "ct_x_scalar": int(ops.counts.get("ct_x_scalar", 0)),
        "ct_x_ct": int(ops.counts.get("ct_x_ct", 0)),
        "broadcast_times_s": times_bcast,
        "scalar_times_s": times_scalar,
        "keygen_s": keygen_s, "setup_s": setup_s,
        "keygen_stats": {k: float(v) for k, v in kstats.items()},
        "rot_keys_loaded": list(fhe.loaded_rot_steps),
        "level_limit": int(fhe.level_limit()),
        "slots": int(fhe.slots),
    }
    session.close()
    del client

    # --- same 256-row example: pure column vs hybrid P=128 BSGS ---
    m, p, b = spec.M, spec.P, 8
    x256 = np.zeros((m, 2))
    x256[:4] = CLI_EXAMPLE_X
    w256 = CLI_EXAMPLE_W
    y256 = x256 @ w256.T
    # pure column with the same 256 rows
    args.rot_steps = []
    cfg, keys, kwargs, client, bundle, kstats, keygen_s = _new_client(args)
    session = _pc.Session.from_bundle(cfg, keys, str(bundle), **kwargs).complete_setup()
    ops = circuit.CountingOps(FheOps.from_session(session))
    t0 = time.perf_counter()
    cts = []
    for i in range(2):
        vec = np.zeros(spec.S)
        vec[:m] = x256[:, i]
        cts.append(_pc.import_ct(session, client.encrypt(vec, 0)))
    sync()
    t_imp = time.perf_counter() - t0
    pure_outs = []
    for j in range(2):
        t0 = time.perf_counter()
        y = None
        for i in range(2):
            v = np.zeros(spec.S)
            v[:m] = w256[j, i]
            t = ops.mult_pt(cts[i], v)
            y = t if y is None else ops.add(y, t)
        sync()
        pure_outs.append(y)
    dec = np.stack([np.asarray(client.decrypt(_pc.export_ct(session, y))[0]).real[:m]
                    for y in pure_outs], axis=1)
    results["pure_column_256"] = {
        "max_abs": float(np.max(np.abs(dec - y256))),
        "mults": int(ops.counts.get("ct_x_pt", 0)),
        "rotations": int(ops.counts.get("rotations", 0)),
        "keygen_s": keygen_s,
        "rot_keys_loaded": list(session.fhe.loaded_rot_steps),
        "gpu_peak_bytes": None,
    }
    session.close()
    del client

    # hybrid: 1 input pack (2 features padded to P=128), 1 output pack
    args.rot_steps = list(ffn_ckks.DEFAULT_ROT_STEPS)
    cfg, keys, kwargs, client, bundle, kstats, keygen_s = _new_client(args)
    session = _pc.Session.from_bundle(cfg, keys, str(bundle), **kwargs).complete_setup()
    ops = circuit.CountingOps(FheOps.from_session(session))
    ops_base = ops.base
    try:
        ops_base.cheb_bsgs = False
    except Exception:
        pass
    vecs, _ = layout.pack_columns(x256, m, p)
    t0 = time.perf_counter()
    cts = [_pc.import_ct(session, client.encrypt(v, 0)) for v in vecs]
    sync()
    t_imp_h = time.perf_counter() - t0
    bp = layout.pack_weight(w256, p)[0]
    t0 = time.perf_counter()
    baby = circuit.baby_rotations(ops, cts, b, m)
    y_pack = circuit.linear_output(ops, baby, bp, None, 0, [0], b, m, p)
    sync()
    t_hyb = time.perf_counter() - t0
    dec_h = layout.unpack_columns([np.asarray(client.decrypt(_pc.export_ct(session, y_pack))[0]).real],
                                  m, p, 2)
    results["hybrid_256"] = {
        "max_abs": float(np.max(np.abs(dec_h - y256))),
        "mults": int(ops.counts.get("ct_x_pt", 0)),
        "rotations": int(ops.counts.get("rotations", 0)),
        "ct_x_ct": int(ops.counts.get("ct_x_ct", 0)),
        "time_s": t_hyb, "import_s": t_imp_h,
        "keygen_s": keygen_s,
        "rot_keys_loaded": len(session.fhe.loaded_rot_steps),
    }
    session.close()
    (out / "pure_column_results.json").write_text(json.dumps(results, indent=1))
    print(json.dumps(results, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default="/tmp/adaptive_column_fhe_pure_column")
    ap.add_argument("--pool", type=int, default=64)
    ap.add_argument("--pt-slots", type=int, default=8)
    ap.add_argument("--encode-threads", type=int, default=8)
    ap.add_argument("--key-threads", type=int, default=16)
    ap.add_argument("--numpy-only", action="store_true")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.numpy_only:
        y = numpy_check()
        (out / "pure_column_numpy.json").write_text(json.dumps({"result": y.tolist()}, indent=1))
        print(y)
        return 0
    numpy_check()
    Path(a.work).mkdir(parents=True, exist_ok=True)
    run_perseus(a, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
