"""Tests for the encrypted ViT-GPT-2 encoder (`encoder.py`, `encoder_runner.py`).

Layout tests are pure numpy + the numpy ``fill_cache`` (no compiled ``perseus._pc`` extension, no GPU):
  * ``weights.cross_kv_matrices``: the 24 output blocks (per layer K at 2l, V at 2l+1) in the decode's head order,
    padded 1024, equal the decoder's K / V projections of ``weights.cross_kv``;
  * ``weights.decode_pairs``: the chunk-pair slot layout of the xkv PCMM's output blocks (head-interleaved channels,
    keys 2c*32 + lane real / (2c+1)*32 + lane imaginary, at slot r*t + lane);
  * ``fill_cache`` for n=197: 4 K pairs -> 4 K buckets, V -> 32 diagonal buckets (36 states), every real-key slot
    equal to ``weights.cross_cache_ref``;
  * the xkv block layout end to end: cross K / V matrices -> 4 chunk-pair K / V pair vectors per layer -> fill_cache ->
    cache_cts == weights.cross_cache_ref for all 12 layers, and perturbing the padded rows leaves the real-key slots
    unchanged (padded keys are masked).

The end-to-end fake encoder test runs ``encoder_runner --fake --check`` on a real image in a subprocess (needs the
compiled ``_pc`` extension, torch/transformers/scipy, the official checkpoint and an image); it checks all 12 blocks,
the 197x768 final LayerNorm output and the xkv cache slots against the float64 reference, and writes the fake cache.
"""
from __future__ import annotations

import contextlib
import importlib.util
import os
import re
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments.perseus_vit_gpt2 import weights as WG  # noqa: E402
from experiments.perseus_vit_gpt2.encoder_runner import real_slot_mask  # noqa: E402

HAVE_MODEL = os.path.exists(os.path.join(WG.snapshot(), "config.json"))
needs_model = pytest.mark.skipif(not HAVE_MODEL, reason=f"official checkpoint not at {WG.snapshot()}")


def _work_root():
    return Path(os.environ.get("VITGPT2_WORK", "/root/autodl-tmp/medveil-vitgpt2"))


def _have_pc():
    try:
        return importlib.util.find_spec("perseus._pc") is not None
    except (ImportError, ValueError):
        return False


def _dims():
    from perseus.impl.layout import Dims
    return Dims.gpt2()


class _VecOps:
    """The tiny numpy ciphertext surface ``impl.cross_attention.fill_cache`` uses (Rt + mult_mask_sum): no _pc."""
    inf = types.SimpleNamespace(step=lambda label: contextlib.nullcontext())

    def lvl(self, x):
        return 0

    def mult_pt(self, a, vec, key=None, kind=None):
        return np.asarray(a) * np.asarray(vec)

    def add_pt(self, a, vec, key=None, kind=None):
        return np.asarray(a) + np.asarray(vec)

    def conjugate(self, a):
        return np.conj(np.asarray(a))

    def add(self, a, b):
        return np.asarray(a) + np.asarray(b)

    def sub(self, a, b):
        return np.asarray(a) - np.asarray(b)

    def mult_i(self, a):
        return np.asarray(a) * 1j


def _fill_cache(Kpairs, Vpairs, n=WG.T_VISUAL):
    from perseus.impl.cross_attention import cache_cts, fill_cache
    from perseus.impl.rt import Rt
    kv = fill_cache(Rt(_VecOps(), _dims()), Kpairs, Vpairs, n)
    return kv, cache_cts(kv)


def _compare_cache(got, ref, n_layers=1, atol=1e-9, label=""):
    """Compare cache_cts slot vectors `got` with weights.cross_cache_ref on every real-key slot.
    `ref` is `n_layers` layers of cross_cache_ref (36 states each: 4 K buckets, 32 V buckets); K's real slots are the
    non-NaN lanes, V's are selected by the bucket geometry (real_slot_mask), which drops the padding-only blocks."""
    assert len(got) == len(ref), f"{label}: {len(got)} states vs {len(ref)} reference states"
    d = _dims()
    lanes = {"K": 0, "V": 0}
    per = len(ref) // n_layers
    nk = per - 32
    for i, (x, (re, im)) in enumerate(zip(got, ref)):
        x = np.asarray(x)
        kind = "K" if i % per < nk else "V"
        for axis, part, r in (("re", x.real, re), ("im", x.imag, im)):
            geo = real_slot_mask(d, WG.T_VISUAL, nk, per, i, axis)
            m = ~np.isnan(r) if geo is None else geo
            assert np.isfinite(r[m]).all(), f"{label}: reference {i} {axis} not finite on a real-key slot"
            assert np.allclose(part[m], r[m], atol=atol, rtol=0), f"{label}: state {i} ({kind}) {axis} differs"
            lanes[kind] += int(m.sum())
    return lanes


# ── layout (pure numpy) ─────────────────────────────────────────────────────────────────────────────────────────

def test_geometry_constants():
    """Dims.gpt2() gives the geometry encoder.py pins: N=32768, hid=1024 (dim 768), H=16 (12 real), E=4096 (3072)."""
    d = _dims()
    assert (d.N, d.hid, d.dim, d.H, d.H_real, d.E, d.E_real) == (32768, 1024, 768, 16, 12, 4096, 3072)
    assert (d.t, d.d_head, d.d_head_real, d.tH) == (32, 64, 64, 512)
    # n=197 keys at t=32: 7 groups -> 4 pairs -> 4 K buckets; V: d_head_real/2 = 32 diagonal buckets
    ng = -(-WG.T_VISUAL // d.t)
    assert ng == 7 and -(-ng // 2) == 4 and d.d_head_real // 2 == 32
    assert 4 + 32 == 36 and 12 * 36 == 432


@needs_model
def test_cross_kv_matrices_layout():
    """weights.cross_kv_matrices: 24 output blocks (K at 2l, V at 2l+1) in the decode's head order over padded 1024
    channels, equal to the decoder's K / V projections of weights.cross_kv."""
    dec = WG.VitGpt2Store("decoder")
    d = _dims()
    Wm, b = WG.cross_kv_matrices(dec, H=d.H)
    assert Wm.shape == (d.hid, 2 * WG.N_LAYERS * d.hid) and b.shape == (2 * WG.N_LAYERS * d.hid,)
    assert not np.any(Wm[d.dim:, :]), "padded input rows of the xkv matrix must be zero"
    rng = np.random.default_rng(0)
    enc = rng.standard_normal((WG.T_VISUAL, WG.DIM))
    kvs = WG.cross_kv(dec, enc)
    assert len(kvs) == WG.N_LAYERS
    for l, (K, V) in enumerate(kvs):
        for kind, X, idx in (("K", K, 2 * l), ("V", V, 2 * l + 1)):
            blk = Wm[:, idx * d.hid:(idx + 1) * d.hid]
            bias = b[idx * d.hid:(idx + 1) * d.hid]
            got = enc @ blk[:d.dim] + bias
            want = WG.rearrange_qkv_padded(X, d.H, d.hid)
            np.testing.assert_allclose(got, want, atol=1e-10, err_msg=f"layer {l} {kind}")


@needs_model
def test_decode_pairs_chunk_layout():
    """weights.decode_pairs: the chunk-pair slot layout the xkv PCMM output blocks have.  Pair c's real part holds
    group 2c (keys 64c..64c+31), its imaginary part group 2c+1 (keys 64c+32..64c+63); each key's head-interleaved
    1024 features sit at slot r*32 + lane."""
    d = _dims()
    rng = np.random.default_rng(1)
    K = rng.standard_normal((WG.T_VISUAL, WG.DIM))
    Kho = WG.rearrange_qkv_padded(K, d.H, d.hid)                     # (197, 1024), head-interleaved
    full = np.zeros((WG.PAD_VISUAL, d.hid), dtype=np.complex128)
    full[:WG.T_VISUAL] = Kho
    idx = np.arange(d.hid) * d.t
    pairs = WG.decode_pairs(K, d)
    assert len(pairs) == 4
    for c in range(4):
        want = np.zeros(d.N, dtype=np.complex128)
        for lane in range(d.t):
            want[idx + lane] = full[64 * c + lane] + 1j * full[64 * c + 32 + lane]
        np.testing.assert_allclose(pairs[c], want, atol=1e-12)


@needs_model
def test_fill_cache_n197_matches_reference():
    """fill_cache for n=197: 4 K pairs -> 4 K buckets, V -> 32 diagonal buckets; every real-key slot equals
    weights.cross_cache_ref (NaN on padding lanes)."""
    d = _dims()
    rng = np.random.default_rng(197)
    K, V = rng.standard_normal((2, WG.T_VISUAL, WG.DIM))
    kv, got = _fill_cache(WG.decode_pairs(K, d), WG.decode_pairs(V, d))
    ref = WG.cross_cache_ref(K, V, WG.T_VISUAL, d)
    assert (len(kv.k_buckets), len(kv.v_buckets)) == (4, 32)
    assert kv.k_count == kv.v_count == WG.T_VISUAL
    assert len(got) == len(ref) == 36
    lanes = _compare_cache(got, ref, 1, label="n=197")
    # every one of the 197 real keys' 1024 K channels once (both odd/even groups counted; group 7 is padding), and
    # every key's 1024 V channels once across the 32 diagonal buckets (re + im axes, the g=-1 block's real keys on im)
    assert lanes["K"] == WG.T_VISUAL * d.hid == 197 * 1024
    assert lanes["V"] == WG.T_VISUAL * d.hid == 197 * 1024


@needs_model
def test_xkv_layout_fill_cache_and_padding():
    """The xkv output-block layout end to end: cross_kv_matrices -> 4 chunk-pair K / V pair vectors per layer ->
    fill_cache -> cache_cts == weights.cross_cache_ref on every real key (12 layers); and padded rows cannot change a
    real-key slot (they only occupy padding lanes, which the masks drop)."""
    dec = WG.VitGpt2Store("decoder")
    d = _dims()
    Wm, b = WG.cross_kv_matrices(dec, H=d.H)
    rng = np.random.default_rng(7)
    enc = rng.standard_normal((WG.T_VISUAL, WG.DIM))
    kvs = WG.cross_kv(dec, enc)
    ref = [v for K, V in kvs for v in WG.cross_cache_ref(K, V, WG.T_VISUAL, d)]
    idx = np.arange(d.hid) * d.t

    def layer_blocks(l):
        K = enc @ Wm[:d.dim, (2 * l) * d.hid:(2 * l + 1) * d.hid] + b[(2 * l) * d.hid:(2 * l + 1) * d.hid]
        V = enc @ Wm[:d.dim, (2 * l + 1) * d.hid:(2 * l + 2) * d.hid] + b[(2 * l + 1) * d.hid:(2 * l + 2) * d.hid]
        return K, V

    def pairs(Y, pad):
        full = np.zeros((WG.PAD_VISUAL, d.hid), dtype=np.complex128)
        full[:WG.T_VISUAL] = Y
        full[WG.T_VISUAL:] = pad
        out = []
        for c in range(4):
            v = np.zeros(d.N, dtype=np.complex128)
            for lane in range(d.t):
                v[idx + lane] = full[64 * c + lane] + 1j * full[64 * c + 32 + lane]
            out.append(v)
        return out

    padA = (np.full((WG.PAD_VISUAL - WG.T_VISUAL, d.hid), 11.0), np.full((WG.PAD_VISUAL - WG.T_VISUAL, d.hid), -5.0))
    all_got, all_ref = [], []
    for l in range(WG.N_LAYERS):
        K, V = layer_blocks(l)
        kv, got = _fill_cache(pairs(K, padA[0]), pairs(V, padA[1]))
        assert (len(kv.k_buckets), len(kv.v_buckets)) == (4, 32)
        all_got += got
        all_ref += ref[l * 36:(l + 1) * 36]
    lanes = _compare_cache(all_got, all_ref, WG.N_LAYERS, label="xkv 12 layers")
    assert lanes["K"] == lanes["V"] == WG.N_LAYERS * WG.T_VISUAL * d.hid == 12 * 197 * 1024

    # different padding values: the real-key slots must be identical (padded keys are masked)
    padB = (np.full((WG.PAD_VISUAL - WG.T_VISUAL, d.hid), -3.0), np.full((WG.PAD_VISUAL - WG.T_VISUAL, d.hid), 7.0))
    for l in (0, 5, 11):
        K, V = layer_blocks(l)
        _, gotA = _fill_cache(pairs(K, padA[0]), pairs(V, padA[1]))
        _, gotB = _fill_cache(pairs(K, padB[0]), pairs(V, padB[1]))
        for i, (a, x) in enumerate(zip(gotA, gotB)):
            # compare on every real-key slot (both axes): padding rows only reach padding lanes / blocks
            re, im = ref[l * 36 + i]
            for axis, pa, px, r in (("re", np.asarray(a).real, np.asarray(x).real, re),
                                    ("im", np.asarray(a).imag, np.asarray(x).imag, im)):
                geo = real_slot_mask(d, WG.T_VISUAL, 4, 36, i, axis)
                m = ~np.isnan(r) if geo is None else geo
                assert np.allclose(pa[m], px[m], atol=0, rtol=0), f"padding changed layer {l} state {i} {axis}"


# ── end-to-end fake encoder (subprocess: compiled _pc + checkpoint + image) ─────────────────────────────────────

def _test_image():
    env = os.environ.get("VITGPT2_TEST_IMAGE")
    if env and os.path.exists(env):
        return env
    candidates = [
        _work_root() / "datasets" / "vitgpt2" / "validation" / "coco_dog_000000053529.jpg",
        _work_root() / "datasets" / "vitgpt2" / "calibration" / "coco_airplane_000000005477.jpg",
        _work_root() / "datasets" / "vitgpt2" / "test" / "coco_car_000000009891.jpg",
        _work_root() / "perseus" / "scripts" / "repro" / "data" / "vit_eurosat" / "eurosat000.npy",
    ]
    for p in candidates:
        if p.exists():
            return str(p)
    return None


def test_fake_encoder_end_to_end(tmp_path):
    """`encoder_runner --fake --check`: 12 blocks, the 197x768 final LayerNorm output against weights.encoder_ref
    within 1% rel_l2, the xkv slots against weights.cross_cache_ref, and `<stem>.xkv.npy` (432, N) complex."""
    if not HAVE_MODEL:
        pytest.skip(f"official checkpoint not at {WG.snapshot()}")
    if not _have_pc():
        pytest.skip("perseus._pc extension not built")
    if os.environ.get("VITGPT2_E2E", "1") in ("0", "", "false", "False"):
        pytest.skip("VITGPT2_E2E=0")
    img = _test_image()
    if img is None:
        pytest.skip("no test image (set VITGPT2_TEST_IMAGE)")
    from experiments.perseus_vit_gpt2 import encoder_runner
    cfg = encoder_runner.default_config_path()
    if not (os.path.isabs(cfg) or Path(cfg).exists() or (Path("/root/autodl-tmp/medveil-vitgpt2/perseus/python/perseus") / cfg).exists()):
        pytest.skip(f"no approximation configs ({cfg})")
    save = tmp_path / "caches"
    cmd = [sys.executable, "-m", "experiments.perseus_vit_gpt2.encoder_runner", "--fake", "--image", img,
           "--check", "--save", str(save), "--configs", cfg]
    env = dict(os.environ)
    pp = [str(REPO)]
    for p in (env.get("PERSEUS_PYTHONPATH"), str(_work_root() / "perseus" / "python")):
        if p and os.path.isdir(p) and p not in pp:
            pp.append(p)
    if env.get("PYTHONPATH"):
        pp.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(pp)
    env.setdefault("VITGPT2_MODEL_DIR", str(WG.snapshot()))
    r = subprocess.run(cmd, cwd=str(REPO), env=env, capture_output=True, text=True,
                       timeout=int(os.environ.get("VITGPT2_E2E_TIMEOUT", "3600")))
    out = (r.stdout or "") + (r.stderr or "")
    assert r.returncode == 0, "encoder_runner --fake --check failed:\n" + out[-6000:]
    m = re.search(r"CHECK final 197x768 rel_l2=([0-9.eE+-]+).*?-> PASS", out)
    assert m, "no final-output PASS line:\n" + out[-4000:]
    assert float(m.group(1)) < 0.01, f"final 197x768 rel_l2 {m.group(1)} >= 1%"
    # all 12 block reports and the xkv report were printed
    for b in range(12):
        assert re.search(rf"\[enc\] blk{b} .*rel_l2=", out), f"missing block {b} report"
    mx = re.search(r"\[enc\] xkv .*layers=12 K/V buckets=\[\(4, 32\)\].*K rel_l2=([0-9.eE+-]+).*V rel_l2=([0-9.eE+-]+)", out)
    assert mx, "no xkv report with 12 layers / (4, 32) buckets:\n" + out[-4000:]
    assert float(mx.group(1)) < 0.01 and float(mx.group(2)) < 0.01, f"xkv error too large: {mx.group(0)}"
    stem = os.path.splitext(os.path.basename(img))[0]
    arr = np.load(save / f"{stem}.xkv.npy")
    assert arr.shape == (432, 32768) and np.iscomplexobj(arr), arr.shape
    assert np.isfinite(arr).all()
