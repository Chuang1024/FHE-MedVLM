"""Tests for the ViT-GPT2 GPT-2 decoder, cross caches, CutMax/feedback and 16-step generation.

Run from the repository root with Perseus' venv (``_pc`` + the official weights are needed for the fake
model tests; the pure layout/weight-mapping tests only need numpy + the official weights):

    PYTHONPATH=python .venv/bin/python -m pytest experiments/perseus_vit_gpt2/tests/test_decoder.py -q
    # or:
    PERSEUS_PYTHON=/path/to/perseus/python .venv/bin/python -m unittest \
        experiments.perseus_vit_gpt2.tests.test_decoder -v

Config selection for the fake model: ``VITGPT2_DECODER_CONFIGS`` (JSON path), else the experiment's
``configs/decoder*.json`` (calibrated), else the synthesized fallback (gpt2_base_n32_cm + Whisper cross
sites).  The uncalibrated fallback NaNs (Whisper's cross ``ln_x`` is out of band for ViT-GPT2); set
``VITGPT2_DECODER_CONFIGS`` to the calibrated config (``configs/decoder_configs.json``) for the fake tests.

The fake 16-step generation is the acceptance test: plaintext cross caches -> 16 fixed steps -> the token
sequence equals the FP64 greedy reference (``weights.greedy(..., stop_at_eos=False)``), every step's LM
head produces all 50257 logits, CutMax's argmax agrees with the decrypted logits' argmax and no EOS stops
the server-side loop.  Test image: ``VITGPT2_TEST_IMAGE``, else the frozen test-set dog
(``coco_dog_000000053529.jpg``: FP64 greedy emits EOS at position 10 and continues to 16), else a
deterministic synthetic image.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]          # experiments/perseus_vit_gpt2
REPO = ROOT.parents[1]                              # FHE-MedVLM
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments.perseus_vit_gpt2 import decoder_runner as R  # noqa: E402  (also makes perseus importable)
from experiments.perseus_vit_gpt2 import decoder, generation, weights as W  # noqa: E402

try:
    import perseus._pc as _pc  # noqa: F401
    HAS_PC = True
except Exception:                                     # pragma: no cover - environment dependent
    HAS_PC = False


def _weights_ok():
    d = Path(W.model_dir())
    return (d / "model.safetensors").exists() or (d / "pytorch_model.bin").exists()


HAS_WEIGHTS = _weights_ok()
_IMAGE = {"path": None, "enc_out": None, "ref_toks": None, "ref_logits": None}


TEST_IMAGE_DEFAULT = os.path.join(W.WORK_DEFAULT, "datasets", "vitgpt2", "test", "coco_dog_000000052891.jpg")
TEST_IMAGE_FALLBACK = os.path.join(W.WORK_DEFAULT, "datasets", "vitgpt2", "calibration",
                                   "coco_airplane_000000005477.jpg")


def _synthetic_image_path():
    """The test image: ``VITGPT2_TEST_IMAGE``, else the frozen test-set dog (``coco_dog_000000052891.jpg``:
    FP64 greedy emits EOS at position 13 and continues to 16), else the calibration airplane
    (``coco_airplane_000000005477.jpg``: EOS at 13), else a deterministic synthetic 224x224 image."""
    env = os.environ.get("VITGPT2_TEST_IMAGE")
    if env and os.path.exists(env):
        return env
    if os.path.exists(TEST_IMAGE_DEFAULT):
        return TEST_IMAGE_DEFAULT
    if os.path.exists(TEST_IMAGE_FALLBACK):
        return TEST_IMAGE_FALLBACK
    if _IMAGE["path"] is None:
        from PIL import Image
        yy, xx = np.mgrid[0:224, 0:224]
        r = (xx * 255 // 223).astype(np.uint8)
        g = (yy * 255 // 223).astype(np.uint8)
        b = ((((xx // 16) + (yy // 16)) % 2) * 160 + 40).astype(np.uint8)
        arr = np.stack([r, g, b], axis=-1)
        arr[40:90, 60:150] = (200, 40, 40)             # a red block
        arr[130:190, 100:190] = (30, 60, 200)          # a blue block
        td = tempfile.mkdtemp(prefix="vitgpt2_test_img_")
        p = os.path.join(td, "synthetic.png")
        Image.fromarray(arr, "RGB").save(p)
        _IMAGE["path"] = p
    return _IMAGE["path"]


def _image_enc():
    """(test image path, float64 encoder output, FP64 greedy tokens, per-step logits) for the image."""
    if _IMAGE["enc_out"] is None:
        p = _synthetic_image_path()
        enc_store = W.VitGpt2Store("encoder")
        _, enc_out = W.encoder_ref(enc_store, W.image_rows(p))
        toks, lgs = generation.reference_steps(W.VitGpt2Store("decoder"), enc_out, W.MAX_NEW)
        _IMAGE.update(path=p, enc_out=np.asarray(enc_out, dtype=np.float64), ref_toks=toks, ref_logits=lgs)
    return _IMAGE["path"], _IMAGE["enc_out"], _IMAGE["ref_toks"], _IMAGE["ref_logits"]


def _fallback_configs():
    """The uncalibrated gpt2_base_n32_cm + whisper-cross placeholder (structure checks only)."""
    d = tempfile.mkdtemp(prefix="vitgpt2_cfg_")
    return R.build_fallback_configs(os.path.join(d, "decoder_fallback.json"))


def _decoder_configs():
    """The decoder configs for the fake model: VITGPT2_DECODER_CONFIGS, the experiment's calibrated config,
    else the synthesized fallback (the uncalibrated fallback NaNs: cross ln_x is out of band)."""
    env = os.environ.get("VITGPT2_DECODER_CONFIGS")
    if env:
        return env
    found = R.find_default_configs()
    if found:
        return found
    return _fallback_configs()


_MODEL = {}


def _fake_model():
    """One cached CPU twin with the decoder configs, and the float encoder output."""
    if "m" not in _MODEL:
        if not HAS_WEIGHTS:
            raise unittest.SkipTest(f"official weights not found at {W.model_dir()}")
        cfgs = _decoder_configs()
        model, inf = R.build_fake_model(cfgs)
        _MODEL.update(m=model, inf=inf, cfgs=cfgs)
    return _MODEL["m"], _MODEL["inf"], _MODEL["cfgs"]


# ── rules, configs, metrics, fixed-step loop (no weights / no _pc needed) ──────────────────────────────────────────

class TestRulesAndConfigs(unittest.TestCase):
    def test_generation_rules_full_vocab(self):
        self.assertEqual(W.VOCAB, 50257)
        self.assertEqual(W.BOS, 50256)
        self.assertEqual(W.EOS, 50256)
        self.assertEqual(W.DECODER_START, 50256)
        self.assertEqual(W.MAX_NEW, 16)
        self.assertEqual(W.T_VISUAL, 197)
        g = W.Generation()
        self.assertEqual(list(g.start), [50256])
        self.assertEqual(g.eot, 50256)
        allowed = g.allowed()
        self.assertEqual(len(allowed), 50257)
        self.assertTrue(bool(allowed.all()))            # no Whisper-style allowed-token slicing
        self.assertEqual(int(allowed.sum()), 50257)

    def test_fallback_configs_have_all_cross_sites(self):
        p = _fallback_configs()
        cfg = json.load(open(p))
        self.assertEqual(cfg["model"]["n_layers"], 12)
        self.assertEqual(cfg["model"]["n_embd"], 768)
        self.assertEqual(cfg["model"]["n_head"], 12)
        for b in range(12):
            self.assertIn(f"transformer.h.{b}.ln_x", cfg["norm"])
            self.assertIn(f"transformer.h.{b}.xattn", cfg["softmax"])
            self.assertNotIn("ref_keys", cfg["softmax"][f"transformer.h.{b}.xattn"])
        from perseus.impl.config import load_configs
        c = load_configs(p)
        self.assertEqual(c.model.n_layers, 12)
        self.assertIsNotNone(c.cutmax)
        for b in range(12):
            ln, sm = c.cross(b)
            self.assertEqual(ln.epsilon, 1e-5)
            self.assertFalse(sm.ref_keys)
        # build_fallback_configs must not silently write ref_keys from a source config
        self.assertTrue(cfg["norm"][f"transformer.h.0.ln_x"]["method"] in ("remez", "taylor"))

    def test_logits_metrics_and_compare_tokens(self):
        rng = np.random.default_rng(3)
        ref = rng.standard_normal(64)
        ours = ref + 1e-3 * rng.standard_normal(64)
        m = generation.logits_metrics(ours, ref)
        self.assertEqual(m["logits_len"], 64)
        self.assertTrue(m["hit"])
        self.assertEqual(m["ref_rank"], 0)
        self.assertLess(m["kl"], 1e-6)
        self.assertLess(m["rel_l2"], 1e-2)
        self.assertEqual(m["nonfinite"], 0)
        # a different argmax
        bad = ref.copy()
        bad[int(np.argmax(ref))] = -1e9
        bad[int(np.argmin(ref))] = 1e9
        m2 = generation.logits_metrics(bad, ref)
        self.assertFalse(m2["hit"])
        self.assertGreaterEqual(m2["ref_rank"], 1)
        # token comparison: EOS in the middle is reported, not treated as a stop
        out = [1, 50256, 3, 4]
        ref_t = [1, 50256, 3, 5]
        c = generation.compare_tokens(out, ref_t, eos=50256)
        self.assertFalse(c["all"])
        self.assertFalse(c["identical"])
        self.assertEqual(c["agree"], 3)
        self.assertEqual(c["first_divergence"], 3)
        self.assertEqual(c["eos_positions"], [1])
        self.assertTrue(c["first_token_match"])
        self.assertTrue(generation.compare_tokens(out, out, eos=50256)["all"])

    def test_cross_metas_io(self):
        with tempfile.TemporaryDirectory() as td:
            self.assertIsNone(generation.cross_metas(None))
            with self.assertRaises(FileNotFoundError):
                generation.cross_metas(td)
            metas = [[34 + i, 2] for i in range(6)]
            with open(os.path.join(td, generation.XKV_METAS), "w") as f:
                json.dump(metas, f)
            self.assertEqual(generation.cross_metas(td), [(34 + i, 2) for i in range(6)])

    def test_generate_fake_passes_stop_none_and_keeps_eos(self):
        """Our fake loop calls model.generate with ``stop=None`` and reports all fixed steps, even if token 0
        is EOS.  (The actual Gpt2Model.generate loop has no EOS check; the client may stop later.)"""

        class StubModel:
            gen = W.Generation()
            vocab = W.VOCAB

            def __init__(self):
                self.stop = "unset"
                self.filled = False
                self.prompt_seen = None

            def fill_plain(self, enc_out):
                self.filled = True

            def prompt_rows(self):
                return [np.zeros(768)]

            def token_of(self, col):
                return int(col)

            def generate(self, prompt_rows, n_tokens, gt_logits=None, on_step=None, stop=None):
                self.stop = stop
                self.prompt_seen = list(prompt_rows)
                recs = []
                for j in range(n_tokens):
                    tok = W.EOS if j == 0 else (j + 3)
                    lg = np.full(W.VOCAB, -8.0)
                    lg[tok] = 9.0
                    rec = {"pos": j, "cutmax": tok, "fhe_argmax": tok, "z_mass": 1.0, "z_off_sum": 0.0,
                           "z_off_max": 0.0, "logits": lg}
                    recs.append(rec)
                    if on_step:
                        on_step(rec)
                return recs

        m = StubModel()
        summary = generation.generate_fake(m, enc_out=np.zeros((197, 768)), n_tokens=16, ref=False,
                                           log=lambda *a: None)
        self.assertTrue(m.filled)
        self.assertIsNone(m.stop)                         # no server-side EOS stop
        self.assertEqual(len(summary["tokens"]), 16)
        self.assertEqual(summary["tokens"][0], W.EOS)     # EOS at step 0 is kept and the loop continues
        self.assertEqual(summary["tokens"][1], 4)
        self.assertTrue(summary["all_logits_50257"])
        self.assertTrue(summary["cutmax_is_argmax"])
        self.assertFalse(summary["eos_stopped"])
        self.assertNotIn("comparison", summary)

    def test_transcribe_fixed_steps_never_stop_at_eos(self):
        """The planned loop runs ``n_new`` steps and feeds every token back, even when the first is EOS."""
        calls, fbs = [], []

        class StubFhe:
            def device_sync(self):
                pass

            def mem_info(self):
                return (1 << 30, 2 << 30)

        class StubRun:
            FB_VARIANT = "block_0_feedback"

            def __init__(self):
                self.fhe = StubFhe()
                self.cfg = {"chain.preset": "n32"}
                self.closed = False

            def token(self, t, rows, argmax=True, entry=None, variant=None):
                calls.append((t, argmax, entry, variant))
                return (f"reg{t}", {})

            def ct(self, reg):
                return reg

            def argmax(self, pos):
                calls.append(("argmax", pos))
                return f"z{pos}"

            def feedback(self, pos):
                fbs.append(pos)
                return f"fb{pos}"

            def close(self):
                self.closed = True

        toks = [W.EOS] + list(range(10, 25))               # 16 tokens, EOS first

        class StubDModel:
            def logits(self, cts):
                j = int(str(cts[0]).replace("reg", ""))
                lg = np.full(W.VOCAB, -5.0)
                lg[toks[j]] = 6.0
                return lg

            def decode_z(self, cts):
                j = int(str(cts[0]).replace("z", ""))
                z = np.zeros(W.VOCAB)
                z[toks[j]] = 1.0
                return z

        class StubModel:
            gen = W.Generation()
            vocab = W.VOCAB

            def token_of(self, col):
                return int(col)

        run = StubRun()
        model = StubModel()
        rows = [None] * 17
        tr = generation.transcribe(run, model, StubDModel(), rows, n_new=16, ref=toks, log=lambda *a: None)
        self.assertEqual(tr["tokens"], toks)
        self.assertEqual(len(tr["tokens"]), 16)
        self.assertEqual(fbs, list(range(15)))             # 15 feedbacks: after every token except the last
        tok_calls = [c for c in calls if c[0] != "argmax"]
        self.assertEqual([c[0] for c in tok_calls], list(range(16)))
        self.assertEqual(tok_calls[0][2], None)            # prompt row at position 0
        for c in tok_calls[1:]:
            self.assertEqual(c[2], f"fb{c[0] - 1}")        # fed-back token entry
            self.assertEqual(c[3], run.FB_VARIANT)
        self.assertTrue(all(s["all_logits_50257"] for s in tr["steps"]))
        self.assertEqual(tr["steps"][0]["token"], W.EOS)
        self.assertEqual(tr["steps"][0]["ref"], W.EOS)
        self.assertTrue(tr["steps"][0]["hit"])


# ── weight mapping and cross-cache slot layout ──────────────────────────────────────────────────────────────────────

class TestCrossCacheLayout(unittest.TestCase):
    """fill_cache's K buckets / V pair buckets against weights.cross_cache_ref (inputs: random K/V pairs)."""

    def test_fill_cache_matches_cross_cache_ref_n197(self):
        import contextlib
        import types
        from perseus.examples.llama.prefix import PlainOps
        from perseus.impl.cross_attention import cache_cts, fill_cache
        from perseus.impl.layout import Dims
        from perseus.impl.rt import Rt

        class _Ops(PlainOps):
            inf = types.SimpleNamespace(step=lambda label: contextlib.nullcontext())

        d = Dims.gpt2()
        n = W.T_VISUAL
        rng = np.random.default_rng(n)
        K, V = rng.standard_normal((2, n, d.H_real * d.d_head))
        kv = fill_cache(Rt(_Ops(), d), W.decode_pairs(K, d), W.decode_pairs(V, d), n, tag="xkv")
        got = cache_cts(kv)
        ref = W.cross_cache_ref(K, V, n, d)
        self.assertEqual(len(got), 36)                     # 4 K buckets + 32 V buckets
        self.assertEqual(len(got), len(ref))
        lanes = 0
        for x, (re, im) in zip(got, ref):
            x = np.asarray(x)
            for part, r in ((x.real, re), (x.imag, im)):
                m = ~np.isnan(r)
                np.testing.assert_allclose(part[m], r[m], atol=1e-9, rtol=1e-9)
                lanes += int(m.sum())
        # K: 3 full group pairs (65536 lanes each) + the last partial group's 5 real keys (5120); V: 32 pair
        # buckets x 7328 lanes (the padding keys' lanes are NaN, the padding heads zero)
        self.assertEqual(lanes, 3 * 65536 + 5120 + 32 * 7328)
        self.assertGreaterEqual(lanes, 2 * n * d.H_real * d.d_head)

    def test_gpt2_dims_and_padded_key_groups(self):
        from perseus.impl.layout import Dims
        d = Dims.gpt2()
        self.assertEqual((d.N, d.hid, d.dim, d.H, d.H_real, d.E, d.E_real), (32768, 1024, 768, 16, 12, 4096, 3072))
        self.assertEqual((d.t, d.tH, d.d_head, d.d_head_real), (32, 512, 64, 64))
        ng = -(-W.T_VISUAL // d.t)
        self.assertEqual(ng, 7)
        self.assertEqual(-(-ng // 2), 4)                   # K bucket pairs
        self.assertEqual(d.d_head // 2, 32)                # V buckets
        self.assertEqual(4 + 32, 36)                       # cache_cts states per layer
        self.assertEqual(36 * W.N_LAYERS, 432)


@unittest.skipUnless(HAS_WEIGHTS, "official weights not found")
class TestWeightMapping(unittest.TestCase):
    """The official Conv1D (in, out) weights -> Perseus (in, out) padded head-order linears."""

    @classmethod
    def setUpClass(cls):
        from perseus.impl.config import load_configs
        from perseus.impl.layout import Dims
        cls.cfg_path = _decoder_configs()
        cls.cfgs = load_configs(cls.cfg_path)
        cls.store = W.VitGpt2Store("decoder")
        cls.dims = Dims.gpt2()

    def _raw(self, b, suffix):
        return self.store.r(f"decoder.transformer.h.{b}.{suffix}")

    def test_q_and_out_mapping_matches_raw_hf(self):
        from perseus.impl.layout import (rearrange_qkv_biases, rearrange_qkv_weights, rearrange_wo_weights)
        from perseus.impl.linear import EncodedLinear, linear  # noqa: F401
        from perseus.examples.gpt2 import weights as GW

        for b in (0, 5, 11):
            with self.subTest(block=b):
                cw = decoder.cross_weights(self.store, self.cfgs, b, self.dims)
                lnx = self.cfgs.cross(b)[0]
                raw_q = self._raw(b, "crossattention.q_attn.weight")        # Conv1D (in=768, out=768)
                raw_qb = self._raw(b, "crossattention.q_attn.bias")
                raw_lnw = self._raw(b, "ln_cross_attn.weight")
                raw_lnb = self._raw(b, "ln_cross_attn.bias")
                raw_o = self._raw(b, "crossattention.c_proj.weight")       # Conv1D (in=768, out=768)
                raw_ob = self._raw(b, "crossattention.c_proj.bias")
                self.assertEqual(raw_q.shape, (768, 768))
                self.assertEqual(raw_o.shape, (768, 768))
                g = raw_lnw * lnx.descale

                # q: ln_x's gamma folded into the query's input rows, x @ (raw_q * g[:, None])
                Q = np.zeros((1024, 1024))
                Q[:768, :768] = raw_q * g[:, None]
                Q = rearrange_qkv_weights(Q, self.dims.H)
                bq = np.zeros(1024)
                bq[:768] = raw_qb
                bq = rearrange_qkv_biases(bq, self.dims.H)
                q_ref = EncodedLinear.encode(Q, self.dims.N, self.dims.hid, self.dims.hid, bq, name=f"b{b}.xq")
                np.testing.assert_allclose(cw.q.pts, q_ref.pts, atol=1e-12, rtol=1e-12)
                np.testing.assert_allclose(cw.q.bias, q_ref.bias, atol=1e-12, rtol=1e-12)
                self.assertEqual((cw.q.d_in, cw.q.d_out, cw.q.name), (1024, 1024, f"b{b}.xq"))

                # out projection: head-reordered rows, padded bias
                O = np.zeros((1024, 1024))
                O[:768, :768] = raw_o
                O = rearrange_wo_weights(O, self.dims.H)
                bo = np.zeros(1024)
                bo[:768] = raw_ob
                o_ref = EncodedLinear.encode(O, self.dims.N, self.dims.hid, self.dims.hid, bo, name=f"b{b}.xout")
                np.testing.assert_allclose(cw.out.pts, o_ref.pts, atol=1e-12, rtol=1e-12)
                np.testing.assert_allclose(cw.out.bias, o_ref.bias, atol=1e-12, rtol=1e-12)

                # ln_x's shift: beta/gamma where gamma != 0
                np.testing.assert_allclose(cw.shift, GW.ln_input_shift(g, raw_lnb, 768), atol=1e-12, rtol=1e-12)
                self.assertEqual(cw.shift.shape, (768,))

    def test_kv_mapping_uses_kv_only_and_matches_encoder_matrices(self):
        rng = np.random.default_rng(11)
        enc_out = rng.standard_normal((W.T_VISUAL, 768))
        kvs = W.cross_kv(self.store, enc_out)
        self.assertEqual(len(kvs), W.N_LAYERS)
        Wm, bm = W.cross_kv_matrices(self.store, H=16)
        self.assertEqual(Wm.shape, (1024, 2 * W.N_LAYERS * 1024))
        self.assertEqual(bm.shape, (2 * W.N_LAYERS * 1024,))
        enc_pad = np.zeros((W.T_VISUAL, 1024))
        enc_pad[:, :768] = enc_out
        for b in (0, 5, 11):
            with self.subTest(block=b):
                K, V = kvs[b]
                raw_w = self._raw(b, "crossattention.c_attn.weight")       # Conv1D (in=768, out=1536)
                raw_b = self._raw(b, "crossattention.c_attn.bias")
                self.assertEqual(raw_w.shape, (768, 1536))                 # K and V only (2 * 768), no Q
                K_ref = enc_out @ raw_w[:, :768] + raw_b[:768]
                V_ref = enc_out @ raw_w[:, 768:] + raw_b[768:]
                np.testing.assert_allclose(K, K_ref, atol=1e-12, rtol=1e-12)
                np.testing.assert_allclose(V, V_ref, atol=1e-12, rtol=1e-12)
                # the encoder's xkv PCMM matrix (1024-padded, head order) computes the same K / V
                K_head = enc_pad @ Wm[:, b * 2048:b * 2048 + 1024] + bm[b * 2048:b * 2048 + 1024]
                V_head = enc_pad @ Wm[:, b * 2048 + 1024:(b + 1) * 2048] + bm[b * 2048 + 1024:(b + 1) * 2048]
                np.testing.assert_allclose(K_head, W.rearrange_qkv_padded(K, 16), atol=1e-12, rtol=1e-12)
                np.testing.assert_allclose(V_head, W.rearrange_qkv_padded(V, 16), atol=1e-12, rtol=1e-12)

    def test_teacher_rows_use_bos_and_position(self):
        class Stub:
            store = None
            gen = W.Generation()

        Stub.store = self.store
        rows = generation.teacher_rows(Stub(), [7, 9])
        self.assertEqual(len(rows), 3)
        np.testing.assert_allclose(rows[0], W.token_embedding(self.store, W.BOS, 0))
        np.testing.assert_allclose(rows[1], W.token_embedding(self.store, 7, 1))
        np.testing.assert_allclose(rows[2], W.token_embedding(self.store, 9, 2))
        self.assertEqual(len(generation.make_planned_rows(Stub(), [7, 9])), 3)
        self.assertEqual(len(generation.make_planned_rows(Stub(), None, n_new=16)), 17)


@unittest.skipUnless(HAS_WEIGHTS, "official weights not found")
class TestNativeRefAgreement(unittest.TestCase):
    """Our FP64 decoder reference / cross K/V against native-ref's frozen bundles (runs/ref/<image_id>/)."""

    def test_fp64_reference_and_cross_kv_match_bundle(self):
        img, enc_out, toks, lgs = _image_enc()
        bundle = os.path.join(W.WORK_DEFAULT, "runs", "ref", Path(img).stem)
        fp = os.path.join(bundle, "decoder_fp64.npz")
        if not os.path.exists(fp):
            self.skipTest(f"native-ref bundle not found: {fp}")
        d = np.load(fp)
        self.assertEqual(d["greedy_ids"].tolist(), toks)
        ours = np.stack(lgs)
        ref = np.asarray(d["logits_own_prefix"], dtype=np.float64)
        self.assertEqual(ours.shape, (W.MAX_NEW, W.VOCAB))
        self.assertEqual(ref.shape, (W.MAX_NEW, W.VOCAB))
        rel = float(np.linalg.norm(ours - ref) / np.linalg.norm(ref))
        self.assertLess(rel, 1e-10)
        self.assertLess(float(np.abs(ours - ref).max()), 1e-9)
        ck_path = os.path.join(bundle, "cross_kv_fp64.npz")
        if os.path.exists(ck_path):
            ck = np.load(ck_path)
            kvs = W.cross_kv(W.VitGpt2Store("decoder"), enc_out)
            for b in range(W.N_LAYERS):
                np.testing.assert_allclose(kvs[b][0], ck[f"k_{b:02d}"], atol=1e-10, rtol=1e-10)
                np.testing.assert_allclose(kvs[b][1], ck[f"v_{b:02d}"], atol=1e-10, rtol=1e-10)


# ── CPU twin: cross caches, full-vocab LM head/CutMax, 16-step fake generation ────────────────────────────────────

@unittest.skipUnless(HAS_WEIGHTS and HAS_PC, "needs the official weights and Perseus' compiled _pc (fakecap)")
class TestFakeDecoder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _image_enc()                                   # populates _IMAGE (enc_out, ref_toks, ref_logits)
        cls.image, cls.enc_out, cls.ref_toks, cls.ref_logits = _image_enc()
        cls.model, cls.inf, cls.cfgs = _fake_model()
        cls.dims = cls.model.rt.dims

    def _fill(self):
        self.model.cross_metas = None
        self.model.start()                              # reset the self-attention caches (shared model across tests)
        self.model.fill_plain(self.enc_out)

    def test_full_vocab_lm_head_and_feedback_tiles(self):
        m = self.model
        self.assertEqual(m.vocab, W.VOCAB)
        self.assertTrue(np.array_equal(m.tokens, np.arange(W.VOCAB)))     # token_of is the identity
        self.assertEqual(m.token_of(50256), 50256)
        self.assertTrue(m.gen.allowed(m.vocab).all())
        self.assertEqual(m.W_tile, self.dims.N)
        self.assertEqual(m.lm_matrix(False).shape, (self.dims.hid, W.VOCAB))
        tiles = m.lm_tiles()                                              # 2 tiles of 32768 -> 1 paired complex tile
        self.assertEqual(len(tiles), 1)
        self.assertEqual((tiles[0].d_in, tiles[0].d_out, tiles[0].name), (1024, 32768, "lm.c0"))
        self.assertEqual(tiles[0].pts.dtype.kind, "c")
        fb = m.fb_tiles()                                                 # tied embedding, packed feedback tile
        self.assertEqual(len(fb), 1)
        self.assertEqual((fb[0].d_in, fb[0].d_out, fb[0].name), (32768, 1024, "fb.c"))
        self.assertEqual(fb[0].pts.dtype.kind, "c")
        self.assertIsNotNone(m.cfgs.cutmax)
        self.assertGreaterEqual(len(m.cfgs.cutmax.iters), 2)
        # the 50257 vocabulary spills over W_tile: tile 0 = 32768, tile 1 = 17489 real columns
        K = (W.VOCAB + self.dims.N - 1) // self.dims.N
        self.assertEqual(K, 2)
        self.assertEqual(W.VOCAB - self.dims.N, 17489)

    def test_fill_plain_cache_slots_match_reference(self):
        m = self.model
        self._fill()
        self.assertEqual(m.cross_n, W.T_VISUAL)
        d = self.dims
        kvs = W.cross_kv(m.store, self.enc_out)
        xref = [v for K, V in kvs for v in W.cross_cache_ref(K, V, W.T_VISUAL, d)]
        per = 36
        self.assertEqual(len(xref), per * W.N_LAYERS)
        lanes = 0
        for b in range(m.n_layers):
            cts, keys = m.xkv[b].cts(f"impl.b{b}.x")
            self.assertEqual(len(cts), per)
            self.assertEqual(keys, [f"impl.b{b}.xkb.{i}" for i in range(4)] +
                             [f"impl.b{b}.xvb.{i}" for i in range(32)])
            self.assertEqual(m.fixed_cache_keys(b), set(keys))
            st_cts, st_keys = m.stage_caches(b)
            self.assertEqual(len(st_cts), per)             # self-attention cache empty before token 0
            self.assertTrue(set(keys).issubset(set(st_keys)))
            for x, (re, im) in zip(cts, xref[b * per:(b + 1) * per]):
                v = np.asarray(m.rt.ops.decrypt_slots_complex(x))
                for part, r in ((v.real, re), (v.imag, im)):
                    ok = ~np.isnan(r)
                    np.testing.assert_allclose(part[ok], r[ok], atol=1e-9, rtol=1e-9)
                    lanes += int(ok.sum())
        self.assertEqual(lanes, W.N_LAYERS * (3 * 65536 + 5120 + 32 * 7328))
        self.assertGreaterEqual(lanes, 2 * W.N_LAYERS * W.T_VISUAL * d.H_real * d.d_head)
        # cross masks are appended to the per-step masks (the cache is constant: no push masks)
        base = type(m).__mro__[1].step_masks(m, 0)
        items = m.step_masks(0)
        self.assertGreater(len(items), len(base))
        self.assertEqual(len({k for k, _ in items}), len(items))

    def test_adopt_values_and_cross_metas(self):
        m = self.model
        self._fill()
        d = self.dims
        vecs = [v for K, V in W.cross_kv(m.store, self.enc_out) for v in W.cross_cache_ref(K, V, W.T_VISUAL, d)]
        vecs = [np.nan_to_num(re) + 1j * np.nan_to_num(im) for re, im in vecs]
        # plain adopt_values (what the fake encoder's decrypted xkv vectors give)
        m.cross_metas = None
        m.adopt_values(vecs, n=W.T_VISUAL)
        self.assertEqual(m.cross_n, W.T_VISUAL)
        self.assertEqual(len(m.xkv[0].k_buckets), 4)
        self.assertEqual(len(m.xkv[0].v_buckets), 32)
        # the caches decode to the same reference (padding lanes zero)
        for b in (0, 7, 11):
            cts, keys = m.xkv[b].cts(f"impl.b{b}.x")
            for x, vref in zip(cts, vecs[b * 36:(b + 1) * 36]):
                v = np.asarray(m.rt.ops.decrypt_slots_complex(x))
                np.testing.assert_allclose(v, vref, atol=1e-9, rtol=1e-9)
        # handed metadata: states arrive at (level, deg) from encoder xkv_metas.json
        m.cross_metas = [(26, 2)] * len(vecs)
        m.adopt_values(vecs, n=W.T_VISUAL)
        for b in (0, 11):
            for c in m.xkv[b].cts(f"impl.b{b}.x")[0]:
                self.assertEqual((int(c.level), int(c.noise_deg)), (26, 2))
        # wrong state / meta counts are refused
        m.cross_metas = None
        with self.assertRaises(ValueError):
            m.adopt_values(vecs[:10], n=W.T_VISUAL)
        m.cross_metas = [(26, 2)]
        with self.assertRaises(ValueError):
            m.adopt_values(vecs, n=W.T_VISUAL)
        m.cross_metas = None

    def test_fake_generation_16_steps_matches_fp64_greedy(self):
        m = self.model
        m.cross_metas = None
        logs = []
        summary = generation.generate_fake(m, enc_out=self.enc_out, n_tokens=W.MAX_NEW, ref=True,
                                           keep_logits=False, log=logs.append)
        out = summary["tokens"]
        comp = summary["comparison"]
        self.assertEqual(len(out), 16)
        self.assertEqual(len(summary["steps"]), 16)
        self.assertTrue(summary["all_logits_50257"])
        for s in summary["steps"]:
            self.assertEqual(s["logits_len"], W.VOCAB)
            self.assertEqual(s["logits"]["logits_len"], W.VOCAB)
        self.assertTrue(all(s["cutmax_is_argmax"] for s in summary["steps"]))
        self.assertTrue(all(s["fhe_argmax_is_top1"] for s in summary["steps"]))
        self.assertEqual(summary["ref_tokens"], self.ref_toks)
        self.assertEqual(summary["eos"], W.EOS)
        self.assertFalse(summary["eos_stopped"])
        # the float reference itself has all 50257 logits per step
        self.assertTrue(all(len(l) == W.VOCAB for l in self.ref_logits))
        self.assertTrue(comp["first_token_match"], f"first token {out[:1]} vs {self.ref_toks[:1]}")
        self.assertEqual(comp["agree"], 16, f"tokens {out} vs {self.ref_toks}; "
                                            f"step hits {[s.get('logits', {}).get('hit') for s in summary['steps']]}")
        self.assertTrue(comp["all"])
        for s in summary["steps"]:
            self.assertTrue(s["logits"]["hit"], f"pos {s['pos']}: logits argmax differs from FP64")
            self.assertLess(s["logits"]["kl"], 5.0)     # the upstream dist gate's KL bound
        # no EOS early stop: if the reference emits EOS, it is retained; either way 16 steps ran
        self.assertEqual(len(out), W.MAX_NEW)

    def test_capture_writes_plan_graphs(self):
        """capture at position 0 writes on-disk graphs for blocks 0..11, tail 12, CutMax 13."""
        m = self.model
        self._fill()
        rows = generation.teacher_rows(m, [W.EOS] * 16)
        with tempfile.TemporaryDirectory() as td:
            cap = os.path.join(td, "graphs")
            generation.capture_decoder(m, rows, cap, capture_pos=0, structure_only=True, log=lambda *a: None,
                                       extra={"test": True})
            for b in range(m.n_layers + 2):
                p = os.path.join(cap, f"block_{b}", "graph.json")
                self.assertTrue(os.path.exists(p), f"missing {p}")
                nodes = json.load(open(p))["nodes"]
                self.assertGreater(len(nodes), 0, f"block {b}: empty graph")
            self.assertTrue(os.path.exists(os.path.join(cap, "capture_env.json")))
            self.assertTrue(os.path.exists(os.path.join(cap, "capture_config.json")))
            self.assertTrue(os.path.exists(os.path.join(cap, "capture_manifest.json")))
            self.assertTrue(os.path.exists(os.path.join(cap, "rot_steps.json")))
        m.start()

    def test_recorder_fixed_cross_states(self):
        """The recorder keeps the cross caches as fixed inputs (in kv_pre/final, read every token)."""
        from perseus.impl.driver import Recorder, diff_block
        m, _inf, _cfgs = _fake_model()
        m.cross_metas = None
        self._fill()
        rows = generation.teacher_rows(m, [11, 12, 13, 14])
        rec = Recorder(m, m.n_layers)
        rec.values = False
        rec.token(0, rows[0], argmax=False)
        rec.token(1, rows[1], argmax=False)
        r = rec.blocks[0]
        fixed = m.fixed_cache_keys(0)
        inputs = r.inputs()
        objs = r.objs
        fixed_inputs = {n for n in inputs if n in objs and id(objs[n]) in r.kv_pre
                        and r.kv_pre[id(objs[n])] in fixed}
        self.assertEqual(len(fixed_inputs), 36)
        self.assertEqual({r.kv_pre[id(objs[n])] for n in fixed_inputs}, fixed)
        # fixed states are read inputs, not outputs (not part of live-out) and are identical objects across tokens
        self.assertTrue(fixed.isdisjoint(set(r.out_names)))
        self.assertTrue(fixed.issubset({r.kv_pre[k] for k in r.kv_pre}))
        # token 0: the self-attention cache is empty; the cross states are still read (fixed)
        rec2 = Recorder(m, m.n_layers)
        rec2.values = False
        rec2.token(0, rows[0], argmax=False)
        r0 = rec2.blocks[0]
        f0 = {r0.kv_pre[id(r0.objs[n])] for n in r0.inputs() if n in r0.objs and id(r0.objs[n]) in r0.kv_pre
              and r0.kv_pre[id(r0.objs[n])] in fixed}
        self.assertEqual(f0, fixed)
        # diff_block compares fixed states by cache key (not by position): token 1's stream against token 1's ref
        # is trivially identical; and a missing fixed key is caught by _cache_keys
        s, k, z = diff_block(r, r, fixed)
        self.assertEqual((s, k, z), ({}, {}, set()))


if __name__ == "__main__":
    unittest.main(verbosity=2)
