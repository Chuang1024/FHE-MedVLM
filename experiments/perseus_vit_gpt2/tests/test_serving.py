"""Tests for the isolated client/evaluator serving path (``client.py``, ``evaluator.py``).

Pure tests (run anywhere with numpy):
  * image rows (197,768) -> 256 padded rows -> the 4 blocked encoder input slot vectors: the layout is
    reconstructed exactly (chunk pairs g real / imaginary, lane t=32, feature r at slot r*32 + lane),
    padded rows 197..255 are copies of rows 138..196, features 768..1023 are zero;
  * the BOS row packing (``pack_token_rows`` layout: feature i at slot i*32, real);
  * EOS text truncation; manifest/contract validation helpers;
  * static isolation: the client source never opens a ``Session`` / calls ``from_bundle`` /
    ``key_manifest`` / ``import_ct`` / ``export_ct``; the evaluator source never builds a ``Client`` /
    ``ClientSecret`` / keygen and has no image or secret-file argument.

Server/GPU tests (skipped without ``perseus._pc``):
  * the client secret cache file is mode 0600 in a mode-0700 directory and is never logged;
  * config/contract formulas agree between client and evaluator (and with Perseus' ``plan_config``);
  * a no-model two-process transport probe: keygen -> bundle -> ``Session.from_bundle`` ->
    ``complete_setup`` holds no secret and refuses decryption; the client's ``open_remote`` /
    ``check_manifest`` / round-trip work.  (Mechanics only; the real plans are covered by the
    gated end-to-end test and by ``scripts/run_e2e.sh``.)
  * gated end-to-end smoke with the real plans when ``VITGPT2_SERVING_E2E=1`` and both plans exist.

Run from the repository root with the Perseus venv::

    PYTHONPATH=$WORK/perseus/python $WORK/perseus/.venv/bin/python -m pytest \
        experiments/perseus_vit_gpt2/tests/test_serving.py -q
"""
from __future__ import annotations

import ast
import importlib.util
import json
import os
import stat
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments.perseus_vit_gpt2 import client, evaluator, generation, weights as W  # noqa: E402

try:
    import perseus  # noqa: F401
    HAVE_PERSEUS = True
except Exception:                                        # pragma: no cover - environment dependent
    HAVE_PERSEUS = False
try:
    import perseus._pc  # noqa: F401
    HAVE_PC = True
except Exception:                                        # pragma: no cover - environment dependent
    HAVE_PC = False

ENC_PLAN = os.environ.get("VITGPT2_ENC_PLAN", os.path.join(W.WORK_DEFAULT, "plans", "vitgpt2_encoder"))
DEC_PLAN = os.environ.get("VITGPT2_DEC_PLAN", os.path.join(W.WORK_DEFAULT, "plans", "vitgpt2_decoder"))
HAVE_PLANS = (os.path.isfile(os.path.join(ENC_PLAN, "block_0_placement.json"))
              and os.path.isfile(os.path.join(DEC_PLAN, "block_0_placement.json"))
              and os.path.isfile(os.path.join(ENC_PLAN, "xkv_metas.json")))
HAVE_WEIGHTS = os.path.exists(os.path.join(W.snapshot(), "config.json"))
needs_pc = pytest.mark.skipif(not HAVE_PC, reason="perseus._pc is not built/importable")
needs_perseus = pytest.mark.skipif(not HAVE_PERSEUS, reason="perseus is not importable")
needs_plans = pytest.mark.skipif(not HAVE_PLANS, reason=f"plans not ready ({ENC_PLAN}, {DEC_PLAN})")
needs_weights = pytest.mark.skipif(not HAVE_WEIGHTS, reason=f"official checkpoint not at {W.snapshot()}")


def _ast_names(path: Path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names, attrs = set(), set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Name):
            names.add(n.id)
        elif isinstance(n, ast.Attribute):
            attrs.add(n.attr)
    return names, attrs


# ── pure layout / text / manifest tests ────────────────────────────────────────────────────────────────────────────

def test_pad_image_rows():
    rows = np.random.default_rng(0).standard_normal((W.T_VISUAL, W.DIM))
    p = client.pad_image_rows(rows)
    assert p.shape == (W.PAD_VISUAL, W.DIM)
    assert np.array_equal(p[:W.T_VISUAL], rows)
    assert np.array_equal(p[W.T_VISUAL:], rows[W.T_VISUAL - (W.PAD_VISUAL - W.T_VISUAL):])
    assert np.array_equal(p, W.pad_rows(rows, W.PAD_VISUAL))
    with pytest.raises(ValueError):
        client.pad_image_rows(rows[:100], full=64)


@needs_perseus
def test_blocked_image_slots_layout():
    rows = np.random.default_rng(1).standard_normal((W.T_VISUAL, W.DIM))
    vecs, padded = client.blocked_image_slots(rows)
    assert len(vecs) == 4
    assert padded.shape == (W.PAD_VISUAL, W.DIM)
    assert all(v.shape == (32768,) and v.dtype == np.complex128 for v in vecs)
    # the packed rows: chunk pair g carries tokens 64g..64g+63 (even chunk real, odd imaginary)
    rec = np.zeros((W.PAD_VISUAL, 1024))
    idx = np.arange(1024) * 32
    for g, v in enumerate(vecs):
        for half, part in ((0, v.real), (1, v.imag)):
            for lane in range(32):
                p = 64 * g + 32 * half + lane
                rec[p] = part[idx + lane]
    assert np.allclose(rec[:, :W.DIM], padded)
    assert np.allclose(rec[:, W.DIM:], 0.0)
    # the last 59 rows are copies of rows 138..196 (padding, masked as keys)
    assert np.array_equal(padded[W.T_VISUAL:], rows[W.T_VISUAL - (W.PAD_VISUAL - W.T_VISUAL):])
    assert np.array_equal(padded[W.T_VISUAL:], padded[W.T_VISUAL - (W.PAD_VISUAL - W.T_VISUAL):W.T_VISUAL])


@needs_perseus
@needs_weights
def test_bos_vector_pack_token_rows():
    d = None
    from perseus.impl.layout import Dims
    d = Dims.gpt2()
    store = W.VitGpt2Store("decoder")
    row = np.asarray(W.token_embedding(store, W.BOS, 0), dtype=np.float64)
    v, row2 = client.bos_vector(store)
    assert v.shape == (d.N,) and v.dtype == np.complex128
    assert np.allclose(row2, row)
    expect = np.zeros(d.N)
    expect[np.arange(d.dim) * d.t] = row[:d.dim]
    assert np.allclose(v.real, expect)
    assert np.allclose(v.imag, 0.0)
    # position 0: wte[BOS] + wpe[0]
    assert np.allclose(row, store.tensor("transformer.wte.weight")[W.BOS] + store.tensor("transformer.wpe.weight")[0])


class _EchoTokenizer:
    def decode(self, ids, skip_special_tokens=True):
        return " ".join(f"t{int(i)}" for i in ids)


def test_step_record_single_step_reference():
    """The 1-token path: ref_lg is the step's own (50257,) array; ref_toks is the full list (regression test)."""
    lg = np.random.default_rng(2).standard_normal(W.VOCAB)
    lg[64] += 10.0
    ref_lg = lg.copy()
    ref_lg[64] += 5.0
    z = np.zeros(W.VOCAB)
    z[64] = 1.0
    r = client.step_record(0, lg, z, 0.12, ref_lg, [64])
    assert r["token"] == 64 and r["ref"] == 64 and r["hit"] is True
    assert r["all_logits_50257"] and r["logits"]["logits_len"] == W.VOCAB
    assert "top1" in r["logits"] and r["logits"]["ref"] == 64 and r["hit_logits_argmax"] is True
    assert r["logits_metrics_ok"] is True
    # a genuine shape mismatch is recorded, not a KeyError, and does not stop the result JSON
    r2 = client.step_record(0, lg, z, 0.12, ref_lg[:10], [64])
    assert r2["logits_metrics_ok"] is False and "shape_mismatch" in r2["logits"]


def test_text_truncates_at_first_eos():
    tok = _EchoTokenizer()
    text, pos, after = client.text_of(tok, [10, 11, W.EOS, 12, 13])
    assert text == "t10 t11"
    assert pos == 2 and after == [12, 13]
    text, pos, after = client.text_of(tok, [10, 11])
    assert text == "t10 t11" and pos is None and after == []
    text, pos, after = client.text_of(tok, [W.EOS, 10])
    assert text == "" and pos == 0 and after == [10]


def test_dec_entry_from_plan(tmp_path):
    plan = tmp_path / "dec_plan"
    plan.mkdir()
    (plan / "PLAN_CMD.txt").write_text(
        "graph=/x/graph\n"
        "tool=python/perseus/examples/gpt2/make_plan.sh (blocks, argmax, then feedback)\n"
        "recipe=BLOCKS_ENTRY_LEVEL=26 BLOCKS_ENTRY_DEG=2 MAX_LEVEL=50 BTS_LEVEL=28\n"
        "runtime=CHAIN_PRESET=n32a4\n", encoding="utf-8")
    assert evaluator.dec_entry_from_plan(str(plan)) == (26, 2)
    assert evaluator.dec_entry_from_plan(str(plan), "30:1") == (30, 1)
    (plan / "PLAN_CMD.txt").write_text("graph=/x/graph\nrecipe=MAX_LEVEL=50\n", encoding="utf-8")
    assert evaluator.dec_entry_from_plan(str(plan)) is None
    with pytest.raises(SystemExit):
        evaluator.dec_entry_from_plan(str(plan), "26")


def _spec(contract="abc", params="h"):
    return json.dumps({"contract": contract, "params_hash": params, "keys": []})


def test_manifest_checks():
    good = {"spec": _spec(), "phase": "encode", "has_secret": False, "fhe_has_secret": False,
            "input": {"layout": "blocked", "n_inputs": 4, "metas": [[44, 1]] * 4, "rows": W.PAD_VISUAL}}
    assert client.check_manifest(good, "abc", "encode")["contract"] == "abc"
    assert client.encoder_input_metas(good, 4) == [(44, 1)] * 4
    with pytest.raises(RuntimeError):
        client.check_manifest({**good, "spec": _spec("other")}, "abc", "encode")
    with pytest.raises(RuntimeError):
        client.check_manifest({**good, "phase": "decode"}, "abc", "encode")
    with pytest.raises(RuntimeError):
        client.check_manifest({**good, "has_secret": True}, "abc", "encode")
    with pytest.raises(RuntimeError):
        client.check_manifest({**good, "fhe_has_secret": True}, "abc", "encode")
    with pytest.raises(RuntimeError):
        client.encoder_input_metas(good, 3)
    with pytest.raises(RuntimeError):
        client.encoder_input_metas({**good, "input": {**good["input"], "layout": "token"}}, 4)
    with pytest.raises(RuntimeError):
        client.encoder_input_metas({**good, "input": {**good["input"], "rows": 197}}, 4)
    with pytest.raises(RuntimeError):
        client.encoder_input_metas({**good, "input": {**good["input"], "metas": [[44, 0]] * 4}}, 4)

    dec = {"spec": _spec(), "phase": "decode", "has_secret": False, "fhe_has_secret": False,
           "input": {"layout": "token", "level": 46, "deg": 1}}
    assert client.decoder_input_meta(dec) == (46, 1)
    with pytest.raises(RuntimeError):
        client.decoder_input_meta({"input": {"layout": "token", "level": 46}})
    with pytest.raises(RuntimeError):
        client.decoder_input_meta({"input": {"layout": "blocked", "level": 46, "deg": 1}})
    with pytest.raises(RuntimeError):
        client.decoder_input_meta({"input": {"layout": "token", "level": -1, "deg": 1}})


def test_static_key_isolation():
    """The client never opens a Session; the evaluator never builds a Client / keygen / secret file."""
    c_names, c_attrs = _ast_names(Path(client.__file__))
    for forbidden in ("Session", "from_bundle", "key_manifest", "import_ct", "export_ct", "import_limbs",
                      "export_limbs", "reg_ct"):
        assert forbidden not in c_names, f"client references {forbidden}"
        assert forbidden not in c_attrs, f"client references .{forbidden}"
    assert "Client" in c_names and "Remote" in c_names
    assert "decrypt" in c_attrs

    e_names, e_attrs = _ast_names(Path(evaluator.__file__))
    for forbidden in ("ClientSecret", "keygen", "Client"):
        assert forbidden not in e_names, f"evaluator references {forbidden}"
    assert "key_manifest" in e_attrs and "from_bundle" in e_attrs
    assert "import_ct" in e_attrs and "export_limbs" in e_attrs and "decrypt_slots_complex" in e_attrs
    src = Path(evaluator.__file__).read_text(encoding="utf-8")
    assert "--secret-file" not in src and "serving_client_secret" not in src
    # the evaluator's parser has no user-image or secret-file argument
    parser = evaluator.build_parser()
    opts = {s for a in parser._actions for s in a.option_strings}
    assert "--image" not in opts
    assert "--secret-file" not in opts
    cparser = client.build_parser()
    copts = {s for a in cparser._actions for s in a.option_strings}
    assert "--image" in copts and "--secret-file" in copts and "--zero-vision" in copts


# ── server-side tests ───────────────────────────────────────────────────────────────────────────────────────────────

@needs_pc
def test_secret_cache_file_mode_and_no_log(tmp_path):
    from perseus.client import ClientSecret
    logs = []
    path = str(tmp_path / "priv" / "serving_client_secret_n32.bin")
    sec, generated = client.load_or_create_secret(path, "n32", log=logs.append)
    assert generated is True
    assert os.path.exists(path)
    st = os.stat(path)
    assert stat.S_IMODE(st.st_mode) == 0o600
    assert stat.S_IMODE(os.stat(os.path.dirname(path)).st_mode) == 0o700
    raw = open(path, "rb").read()
    assert raw == sec.to_bytes()
    assert len(raw) > 0
    joined = "\n".join(logs)
    assert raw.hex() not in joined and str(len(raw)) in joined
    sec2, generated2 = client.load_or_create_secret(path, "n32", log=logs.append)
    assert generated2 is False and sec2.to_bytes() == raw
    assert ClientSecret.from_bytes(raw).to_bytes() == raw


@needs_pc
@needs_perseus
@needs_plans
def test_configs_contracts_chain():
    from perseus.client import contract_hash
    from perseus.examples.bert.planned import plan_config
    e_client, e_eval = client.enc_config(ENC_PLAN), evaluator.enc_config(ENC_PLAN)
    d_client, d_eval = client.dec_config(DEC_PLAN), evaluator.dec_config(DEC_PLAN)
    assert e_client.to_json() == e_eval.to_json()
    assert d_client.to_json() == d_eval.to_json()
    assert client.chain_of(e_client) == evaluator.chain_of(e_eval)
    assert client.chain_of(d_client) == evaluator.chain_of(d_eval)
    assert client.chain_of(e_client) == client.chain_of(d_client), "limb hand-off needs one chain"
    assert contract_hash(e_client) == contract_hash(e_eval)
    assert contract_hash(d_client) == contract_hash(d_eval)
    # our pure config form equals Perseus' canonical plan_config (only the encoder side has one)
    assert plan_config(ENC_PLAN, False).to_json() == e_eval.to_json()
    # the encoder plan's xkv_metas.json is the hand-off metadata and must be well-formed
    metas = json.load(open(os.path.join(ENC_PLAN, "xkv_metas.json")))
    assert len(metas) == 432 and all(len(m) == 2 for m in metas)


@needs_pc
def test_transport_keygen_bundle_no_secret(tmp_path):
    """No-model two-process probe of the mechanics our handlers rely on: keygen -> bundle -> from_bundle ->
    complete_setup (no secret, decryption refused) -> run with echoed blobs.  Uses our ``open_remote`` /
    ``check_manifest`` helpers and the same config/contract formula as the real client."""
    from perseus import _pc, config as pcfg
    from perseus.client import Client, ClientSecret, contract_hash
    from perseus.serve import private_dir
    from perseus.serve.server import serve_one
    from perseus._paths import resolve

    cfg = pcfg.plan_runtime(resolve("bootstrap_placements/gpt2_decode"), "n32", base=pcfg.preset("n32_gpt2_decode"))
    chain = client.chain_of(cfg)
    state = {}

    class H:
        def __init__(self):
            self.cfg = cfg
            self.keys = _pc.KeySource.generate([], conj=True, layout="packed")
            self.sess = None

        def manifest(self, hello):
            spec = _pc.Session.key_manifest(self.cfg, self.keys)
            specj = json.loads(spec)
            if hello.get("phase") != "decode" or hello.get("contract") != specj["contract"]:
                raise ValueError("bad hello")
            return {"spec": spec, "phase": "decode", "input": {"layout": "token", "level": 44, "deg": 1},
                    "has_secret": False, "fhe_has_secret": False}

        def load(self, path):
            self.sess = _pc.Session.from_bundle(self.cfg, self.keys, path)
            self.sess.complete_setup()
            assert not self.sess.has_secret and not self.sess.fhe.has_secret_key
            probe = None
            try:
                ct = self.sess.fhe.encrypt(np.zeros(32768, dtype=np.complex128), 44, 1)
                try:
                    self.sess.fhe.decrypt_slots_complex(ct)
                except Exception as e:
                    probe = str(e)
                else:
                    probe = "DECRYPTED"
            except Exception as e:                       # pragma: no cover - depends on the build
                probe = f"encrypt-skipped: {e}"
            state["probe"] = probe
            return {"phase": "decode", "keys": int(self.sess.n_keys()),
                    "has_secret": bool(self.sess.has_secret),
                    "fhe_has_secret": bool(self.sess.fhe.has_secret_key)}

        def run(self, h, blobs):
            return {"echo": len(blobs), "has_secret": bool(self.sess.has_secret),
                    "fhe_has_secret": bool(self.sess.fhe.has_secret_key)}, list(blobs)

    work = private_dir(str(tmp_path / "run"))
    addr = os.path.join(work, "probe.sock")
    h = H()
    done = {}

    def serve():
        try:
            done["st"] = serve_one(addr, h, os.path.join(work, "srv"), log=lambda *a: None)
        except Exception as e:                           # pragma: no cover - surfaced below
            done["err"] = e
        finally:
            if h.sess is not None:
                try:
                    h.sess.close()
                except Exception:
                    pass
                h.sess = None                        # drop the unsendable Session on its owning thread

    th = threading.Thread(target=serve, daemon=True)
    th.start()
    try:
        sec = ClientSecret.generate(chain=chain)
        cl = Client(sec, chain=chain, complex=True)
        remote = client.open_remote(addr, cl, os.path.join(work, "cli"), timeout=60, log=lambda *a: None)
        try:
            man = remote.handshake(contract_hash(cfg), phase="decode", tokens=1)
            spec = client.check_manifest(man, contract_hash(cfg), "decode")
            assert spec["params_hash"] == cl.params_hash
            assert client.decoder_input_meta(man) == (44, 1)
            kg = remote.provide_keys(threads=4)
            assert kg["ready"]["has_secret"] is False and kg["ready"]["fhe_has_secret"] is False
            assert (kg["info"] or {}).get("bytes", 0) > 0
            payload = [b"hello", b"world"]
            hdr, outs = remote.run(payload, phase="decode", tokens=1)
            assert hdr["echo"] == 2 and hdr["has_secret"] is False and hdr["fhe_has_secret"] is False
            assert outs == payload
            assert remote.conn.sent > 0 and remote.conn.received > 0
        finally:
            remote.close()
    finally:
        th.join(timeout=30)
    assert "err" not in done, done.get("err")
    assert state.get("probe") and ("no secret" in state["probe"].lower()), state.get("probe")
    assert state["probe"] != "DECRYPTED"


# ── gated end-to-end test with the real plans ───────────────────────────────────────────────────────────────────────

@needs_pc
@needs_plans
@needs_weights
@pytest.mark.skipif(os.environ.get("VITGPT2_SERVING_E2E") not in ("1", "true", "yes"),
                    reason="set VITGPT2_SERVING_E2E=1 to run the real two-process encrypted pipeline (~10-30 min)")
def test_e2e_two_process_real_plans(tmp_path):
    """The acceptance test: scripts/run_e2e.sh with the real encoder/decoder plans, 1 token."""
    import subprocess
    run_dir = str(tmp_path / "e2e")
    image = os.environ.get("VITGPT2_SERVING_IMAGE")
    if not image:
        for cand in (os.path.join(W.WORK_DEFAULT, "datasets", "vitgpt2", "calibration",
                                  "coco_airplane_000000005477.jpg"),
                     os.path.join(W.WORK_DEFAULT, "datasets", "vitgpt2", "test", "coco_dog_000000053529.jpg")):
            if os.path.exists(cand):
                image = cand
                break
    if not image or not os.path.exists(image):
        pytest.skip("no public test/calibration image")
    env = dict(os.environ)
    env.update({"RUN_DIR": run_dir, "TOKENS": "1", "IMAGE": image, "NO_FORCE": "1"})
    script = os.path.join(str(REPO), "experiments", "perseus_vit_gpt2", "scripts", "run_e2e.sh")
    r = subprocess.run(["bash", script], env=env, capture_output=True, text=True, timeout=3600)
    assert r.returncode == 0, f"run_e2e.sh rc={r.returncode}\nSTDOUT:\n{r.stdout[-4000:]}\nSTDERR:\n{r.stderr[-4000:]}"
    res = json.load(open(os.path.join(run_dir, "client_result.json")))
    assert res["checks"]["pass"] is True
    assert res["n_tokens"] == 1 and len(res["tokens"]) == 1
    assert res["all_logits_50257"] is True
    assert res["steps"][0]["logits"]["logits_len"] == W.VOCAB
    ev = json.load(open(os.path.join(run_dir, "evaluator_result.json")))
    assert ev["pass"] is True
    assert ev["checks"]["encoder_no_secret"] and ev["checks"]["decoder_no_secret"]


@needs_pc
@needs_plans
@needs_weights
@pytest.mark.skipif(os.environ.get("VITGPT2_SERVING_E2E_16") not in ("1", "true", "yes"),
                    reason="set VITGPT2_SERVING_E2E_16=1 to run the real 16-step two-process pipeline")
def test_e2e_two_process_16_steps(tmp_path):
    """The full 16 fixed encrypted steps: the test dog emits EOS at step 13 and steps 14-16 still run."""
    import subprocess
    image = os.path.join(W.WORK_DEFAULT, "datasets", "vitgpt2", "test", "coco_dog_000000052891.jpg")
    if not os.path.exists(image):
        pytest.skip("test dog image missing")
    run_dir = str(tmp_path / "e2e16")
    env = dict(os.environ)
    env.update({"RUN_DIR": run_dir, "TOKENS": "16", "IMAGE": image})
    script = os.path.join(str(REPO), "experiments", "perseus_vit_gpt2", "scripts", "run_e2e.sh")
    r = subprocess.run(["bash", script], env=env, capture_output=True, text=True, timeout=7200)
    assert r.returncode == 0, f"run_e2e.sh rc={r.returncode}\nSTDOUT:\n{r.stdout[-4000:]}\nSTDERR:\n{r.stderr[-4000:]}"
    res = json.load(open(os.path.join(run_dir, "client_result.json")))
    assert res["checks"]["pass"] is True
    assert res["n_tokens"] == 16 and len(res["tokens"]) == 16
    assert res["eos_position"] == 13 and res["tokens"][13] == W.EOS
    assert len(res["tokens_after_eos"]) == 2        # fixed steps continue after EOS (no server-side stop)
    assert res["all_logits_50257"] is True and len(res["steps"]) == 16
    assert all(s["logits"]["logits_len"] == W.VOCAB for s in res["steps"])
    assert res["comparison"]["all"] is True
    ev = json.load(open(os.path.join(run_dir, "evaluator_result.json")))
    assert ev["pass"] is True and ev["checks"]["decoder_frames"] is True
