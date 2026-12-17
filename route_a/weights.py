"""Fetch Lingshu-32B projection tensors by range and cache public weight rows."""
import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import tempfile
from urllib.request import Request, urlopen

import numpy as np

@dataclass(frozen=True)
class Projection:
    name: str
    shape: tuple
    digest: str
    has_bias: bool

    @property
    def out(self):
        return self.shape[0]

    @property
    def width(self):
        return int(np.prod(self.shape[1:]))

    @property
    def nbytes(self):
        return 2 * self.out * (self.width + self.has_bias)

    @property
    def qtype(self):
        return np.dtype([('scale', '<f4'), ('code', 'i1', self.width)])


SPECS = {
    'patch': Projection('visual.patch_embed.proj', (1280, 3, 2, 14, 14),
                        '032ac3808acb026c671e447ebfdf9cd87f8cfc0fded3677aa935faee89b4e30b', False),
    'k0': Projection('model.layers.0.self_attn.k_proj', (1024, 5120),
                     '011a137019d6ebe7c058e2bac13b1334242137d098ab5fcfc08d130cad3a6e11', True),
}
WIDTH = SPECS['patch'].width
ORIGINS = {
    'modelscope': 'https://www.modelscope.cn/models/lingshu-medical-mllm/Lingshu-32B/resolve/master/',
    'hf': 'https://huggingface.co/lingshu-medical-mllm/Lingshu-32B/resolve/main/',
}


def read_range(source, filename, start=0, count=None):
    """Never fall back to a multi-GB download if Range is ignored."""
    if Path(filename).name != filename or '/' in filename or '\\' in filename:
        raise ValueError('invalid shard name')
    if source in ORIGINS:
        headers = {'Accept-Encoding': 'identity'}
        if count is not None:
            end = start + count - 1
            headers['Range'] = f'bytes={start}-{end}'
        with urlopen(Request(ORIGINS[source] + filename, headers=headers), timeout=90) as f:
            if count is not None and (f.status != 206 or not f.headers.get(
                    'Content-Range', '').startswith(f'bytes {start}-{end}/')):
                raise ValueError('expected exact HTTP 206 range, use a local checkpoint')
            data = f.read(count if count is not None else 4_000_001)
    else:
        with (Path(source) / filename).open('rb') as f:
            f.seek(start)
            data = f.read(count if count is not None else 4_000_001)
    if count is None and len(data) > 4_000_000:
        raise ValueError('unexpectedly large index')
    if count is not None and len(data) != count:
        raise ValueError('short read')
    return data


def read_weights(source, spec):
    idx = json.loads(read_range(source, 'model.safetensors.index.json'))
    name = spec.name + '.weight'
    shard = idx['weight_map'][name]
    if not shard.endswith('.safetensors'):
        raise ValueError('unexpected checkpoint format')
    prefix = read_range(source, shard, 0, 65536)
    length = int.from_bytes(prefix[:8], 'little')
    if not 2 <= length <= 16_000_000:
        raise ValueError('invalid safetensors header length')
    header = prefix[8:8+length]
    if len(header) < length:
        header = read_range(source, shard, 8, length)
    entries = json.loads(header)
    meta = entries[name]
    a, b = meta['data_offsets']
    if (meta['dtype'] != 'BF16' or tuple(meta['shape']) != spec.shape or
            not isinstance(a, int) or not isinstance(b, int) or a < 0 or
            b-a != 2 * spec.out * spec.width):
        raise ValueError('not the Lingshu-32B projection')
    if spec.has_bias:
        bias = entries[spec.name + '.bias']
        if (bias['dtype'] != 'BF16' or bias['shape'] != [spec.out] or
                bias['data_offsets'] != [a-2*spec.out, a] or a < 2*spec.out):
            raise ValueError('wrong bias layout')
        a -= 2 * spec.out
    data = read_range(source, shard, 8 + length + a, b-a)
    verify(data, spec)
    return data


def verify(data, spec):
    if len(data) != spec.nbytes or hashlib.sha256(data).hexdigest() != spec.digest:
        raise ValueError('unexpected BF16 bytes, check model revision and byte range')


def floats(raw):
    return (raw.astype('<u4') << 16).view('<f4')


def write_q8(block, dest):
    scale = np.abs(block).max(axis=1) / np.float32(127)
    scale[scale == 0] = 1
    dest['scale'] = scale
    dest['code'] = np.rint(block / scale[:, None]).clip(-127, 127).astype('i1')


@contextmanager
def atomic_file(target):
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as f:
        path = Path(f.name)
    try:
        yield path
        os.replace(path, target)
    finally:
        path.unlink(missing_ok=True)


def pack(root, source, stage):
    spec = SPECS[stage]
    root.mkdir(parents=True, exist_ok=True)
    target = root / (stage + '.bf16')
    if not target.exists():
        data = read_weights(source, spec)
        with atomic_file(target) as tmp:
            tmp.write_bytes(data)
    verify(target.read_bytes(), spec)
    rows = WeightRows(root, 'bf16', stage)
    with atomic_file(root / (stage + '.int8')) as tmp:
        q = np.memmap(tmp, mode='w+', dtype=spec.qtype, shape=(spec.out,))
        for i in range(0, spec.out, 16):
            write_q8(rows.get(i, 16), q[i:i+16])
        q.flush()
        del q
    return verify_store(root, stage)


def verify_store(root, stage):
    """Client preflight, also catches stale or truncated int8 files."""
    spec = SPECS[stage]
    verify((root / (stage + '.bf16')).read_bytes(), spec)
    if (root / (stage + '.int8')).stat().st_size != spec.out * spec.qtype.itemsize:
        raise ValueError('wrong int8 file size')
    original = WeightRows(root, 'bf16', stage)
    q = WeightRows(root, 'int8', stage)
    expected = np.empty(16, dtype=spec.qtype)
    for i in range(0, spec.out, 16):
        write_q8(original.get(i, 16), expected)
        if not np.array_equal(q.data[i:i+16], expected):
            raise ValueError(f'bad int8 tile at {i}')
    return dict(tensor=spec.name, shape=spec.shape, sha256=spec.digest, bf16_bytes=spec.nbytes,
                int8_bytes=spec.out * spec.qtype.itemsize)


class WeightRows:
    def __init__(self, root, mode, stage):
        if mode not in ('bf16', 'int8'):
            raise ValueError(mode)
        self.mode, self.stage = mode, stage
        spec = self.spec = SPECS[stage]
        path = root / (stage + '.' + mode)
        offset = 2 * spec.out * spec.has_bias
        self.bias = (floats(np.memmap(root / (stage + '.bf16'), mode='r', dtype='<u2',
                                      shape=(spec.out,))) if spec.has_bias else None)
        self.data = (np.memmap(path, mode='r', dtype=spec.qtype, shape=(spec.out,)) if mode == 'int8'
                     else np.memmap(path, mode='r', dtype='<u2', offset=offset,
                                    shape=(spec.out, spec.width)))

    def get(self, first, count):
        if first < 0 or count < 1 or first + count > self.spec.out:
            raise ValueError('invalid row range')
        tile = self.data[first:first + count]
        if self.mode == 'int8':
            return tile['code'].astype(np.float32) * tile['scale'][:, None]
        return floats(tile)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', required=True, help='modelscope, hf or an official local checkpoint directory')
    p.add_argument('--store', type=Path, required=True, help='dedicated cache outside the checkout')
    args = p.parse_args()
    for stage in SPECS:
        print(json.dumps(pack(args.store, args.source, stage)))
