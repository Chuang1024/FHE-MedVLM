"""Two independent encrypted projections. No transformer blocks or generation."""
import argparse
import json
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np

from .engines import OpenClient, OpenServer, PerseusClient, PerseusServer
from .coefficients import compile_stream, stream, quant_reference
from .projection import (bias_tile, chunks, encode_input, lanes, make_rgb, patches,
                         reference, tiles, unpack)
from .weights import SPECS, WeightRows, verify_store


def serve(conn, backend, root, work, stage, mode, count, channels):
    """No clear inputs, reference outputs, image paths or client keys."""
    with conn:
        coeff = mode == 'coeff16'
        weights = WeightRows(root, 'bf16' if coeff else mode, stage)
        server = (OpenServer if backend == 'openfhe' else PerseusServer)(conn, work)
        try:
            slots = server.slots
            path = Path(work) / 'weights.coeff16'
            size = compile_stream(path, weights, slots, channels) if coeff else 0
            conn.send_bytes(json.dumps([slots, size]).encode())
            total = 0.
            for _ in range(count):
                cts = [server.load(conn.recv_bytes()) for _ in range(chunks(stage))]
                it = (stream(path, stage, slots, channels) if coeff
                      else tiles(weights, slots, channels))
                for i in range(0, channels, lanes(slots)):
                    start = time.perf_counter()
                    bias = bias_tile(weights, i, slots, channels)
                    frame = server.project(cts, next(it), bias, coeff)
                    total += time.perf_counter() - start
                    conn.send_bytes(frame)
                del cts, it
            conn.send_bytes(str(total).encode())
        finally:
            server.close()


def encrypted(x, root, backend, stage, mode, channels):
    ctx = get_context('spawn')
    with TemporaryDirectory(dir=root, prefix='medveil-') as work:
        client_end, server_end = ctx.Pipe()
        proc = ctx.Process(target=serve, args=(server_end, backend, root, work,
                                               stage, mode, len(x), channels))
        begin = time.perf_counter()
        proc.start()
        server_end.close()
        try:
            with client_end as conn:
                client = (OpenClient if backend == 'openfhe' else PerseusClient)(conn, work)
                slots, stream_size = json.loads(conn.recv_bytes())
                if slots != client.slots:
                    raise RuntimeError('slot count mismatch')
                ready = time.perf_counter()
                up = down = 0
                lanes_per_ct = lanes(client.slots)
                actual = np.empty((len(x), channels))
                for row, vector in zip(actual, x, strict=True):
                    for part in encode_input(vector, slots):
                        data = client.encrypt(part)
                        up += len(data)
                        conn.send_bytes(data)
                    for i in range(0, channels, lanes_per_ct):
                        payload = conn.recv_bytes()
                        down += len(payload)
                        size = min(lanes_per_ct, channels-i)
                        row[i:i+size] = unpack(client.decrypt(payload), size)
                compute = float(conn.recv_bytes())
                elapsed = time.perf_counter() - ready
        finally:
            proc.join(timeout=60)
            if proc.is_alive():
                proc.terminate()
                proc.join()
        if proc.exitcode:
            raise RuntimeError(f'worker exited with {proc.exitcode}')
        weights = WeightRows(root, 'bf16' if mode == 'coeff16' else mode, stage)
        target = (quant_reference(Path(work) / 'weights.coeff16', x, weights, slots, channels)
                  if mode == 'coeff16' else reference(x, weights, channels))
    metrics = dict(slots=slots, coeff_stream_bytes=stream_size, setup_s=ready-begin,
                   online_s=elapsed, tile_compute_export_s=compute,
                   input_ct_bytes=up, output_ct_bytes=down)
    return actual, target, metrics


def errors(x, y):
    diff = x - y
    return dict(max_abs=float(np.max(np.abs(diff))),
                rmse=float(np.sqrt(np.mean(diff**2))))


def load_native(path):
    with np.load(path, allow_pickle=False) as data:
        x = data['x'].astype(np.float64)
        y = data['y'].astype(np.float64)
    if (x.shape != (5120,) or y.shape != (1024,) or not np.isfinite(x).all()
            or not np.isfinite(y).all()):
        raise ValueError('invalid k0 reference')
    return x[None, :], y[None, :]


def run(args):
    stage = args.stage
    spec = SPECS[stage]
    if not 1 <= args.channels <= spec.out:
        raise ValueError(f'channels must be in [1,{spec.out}]')
    meta = verify_store(args.store, stage)
    native = None
    if stage == 'patch':
        if args.native:
            raise ValueError('--native is only for k0')
        x = patches(make_rgb(args.side, args.image), args.side)
        if args.patches is not None:
            if not 1 <= args.patches <= len(x):
                raise ValueError('invalid patch count')
            x = x[:args.patches]
        complete = len(x) == (args.side//14)**2
    else:
        if args.image or args.patches is not None or args.side != 28:
            raise ValueError('k0 uses one hidden vector, no image options')
        if args.native:
            x, native = load_native(args.native)
        else:
            x = np.random.default_rng(321).standard_normal((1, spec.width))
        complete = True
    base = reference(x, WeightRows(args.store, 'bf16', stage), args.channels)
    result, target, metrics = encrypted(x, args.store, args.backend, stage, args.mode, args.channels)
    if not np.isfinite(result).all():
        raise ArithmeticError('nonfinite CKKS result')
    if not np.allclose(result, target, atol=1e-4, rtol=1e-4):
        raise ArithmeticError(f'CKKS mismatch: {errors(result, target)}')
    if native is not None:
        metrics['native_bf16_error'] = errors(result, native[:, :args.channels])
        metrics['reference_bf16_error'] = errors(base, native[:, :args.channels])
    return dict(stage=stage, tensor=spec.name, backend=args.backend, mode=args.mode,
                input='native_k0' if args.native else ('local' if args.image else 'synthetic'),
                side=args.side if stage == 'patch' else None, evaluated=list(result.shape),
                full_projection=(args.channels == spec.out and complete),
                bf16_sha256=meta['sha256'], quant_error=errors(target, base),
                ckks_error=errors(result, target), total_error=errors(result, base), **metrics)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=['perseus', 'openfhe'], required=True)
    parser.add_argument('--store', type=Path, required=True)
    parser.add_argument('--stage', choices=list(SPECS), default='patch')
    parser.add_argument('--mode', choices=['bf16', 'int8', 'coeff16'], default='coeff16')
    parser.add_argument('--side', type=int, default=28)
    parser.add_argument('--patches', type=int, help='default: every patch')
    parser.add_argument('--channels', type=int, default=16, help='all: 1280 (patch), 1024 (k0)')
    parser.add_argument('--image', type=Path, help='optional local RGB image or HWC uint8 .npy')
    parser.add_argument('--native', type=Path, help='client-only k0.npz from route_a.native')
    print(json.dumps(run(parser.parse_args()), allow_nan=False))
