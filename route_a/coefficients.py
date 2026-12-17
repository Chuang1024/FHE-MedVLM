"""Quantize public CKKS polynomials before level-dependent RNS expansion."""
from functools import lru_cache

import numpy as np

from .projection import STRIDE, chunks, lanes, tiles


@lru_cache(maxsize=4)
def geometry(slots):
    if slots < 2 or slots & (slots-1):
        raise ValueError('expected power-of-two slots')
    degree = 2 * slots
    exponents = np.fromiter((pow(5, j, 2*degree) for j in range(slots)), np.int64)
    return exponents // 2, np.exp(1j * np.pi * np.arange(degree) / degree)


def coefficients(values):
    """Real polynomials with evaluations at exp(i pi 5^j / N). No modulus yet."""
    rows, slots = values.shape
    idx, twist = geometry(slots)
    evals = np.empty((rows, 2 * slots), dtype=np.complex128)
    evals[:, idx] = values
    evals[:, -1-idx] = np.conj(values)
    return (np.fft.fft(evals, axis=1) * twist.conj()).real / (2 * slots)


def decode(coeff):
    degree = coeff.shape[1]
    idx, twist = geometry(degree//2)
    return (np.fft.ifft(coeff * twist, axis=1) * degree)[:, idx]


def row_type(slots):
    return np.dtype([('exponent', '<i2'), ('poly', '<i2', 2 * slots)])


def compress(values):
    poly = coefficients(values)
    peak = np.max(np.abs(poly), axis=1)
    power = np.floor(np.log2(32767 / np.where(peak == 0, 1, peak))).astype(np.int32)
    rounded = np.rint(np.ldexp(poly, power[:, None]))
    if not np.isfinite(rounded).all() or np.max(np.abs(rounded)) > 32767:
        raise ArithmeticError('pre-RNS coefficient overflow')
    out = np.empty(len(poly), dtype=row_type(values.shape[1]))
    out['exponent'], out['poly'] = power, rounded
    return out


def expand(records):
    return np.ldexp(records['poly'].astype(np.float64),
                    -records['exponent'].astype(np.int32)[:, None])


def shape(stage, slots, channels):
    n = lanes(slots)
    return ((channels+n-1)//n, chunks(stage))


def compile_stream(path, store, slots, channels):
    """Write a bounded tile at a time. Only this public stream is shared."""
    with open(path, 'wb') as f:
        for values in tiles(store, slots, channels):
            f.write(compress(values).tobytes())
    size = path.stat().st_size
    if size != int(np.prod(shape(store.stage, slots, channels))) * row_type(slots).itemsize:
        raise IOError('unexpected public stream length')
    return size


def stream(path, stage, slots, channels):
    records = np.memmap(path, dtype=row_type(slots), mode='r',
                        shape=shape(stage, slots, channels))
    for record in records:
        yield expand(record)


def quant_reference(path, x, store, slots, channels):
    """Evaluate quantized weights directly. Independent of server rotations."""
    n = lanes(slots)
    out = np.empty((len(x), channels))
    for i, coeff in enumerate(stream(path, store.stage, slots, channels)):
        start = i * n
        count = min(n, channels-start)
        decoded = decode(coeff)
        if np.max(np.abs(decoded.imag)) > 1e-10:
            raise ArithmeticError('unexpected imaginary parts of a real weight tile')
        w = decoded.real.reshape(len(coeff), n, STRIDE).transpose(1, 0, 2).reshape(n, -1)
        out[:, start:start+count] = x @ w[:count, :x.shape[1]].T
    if store.bias is not None:
        out += store.bias[:channels]
    return out
