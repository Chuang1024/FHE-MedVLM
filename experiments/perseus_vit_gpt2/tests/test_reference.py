"""Tests for the MedVeil-I2T reference stack (metrics, frozen data, HF/FP64 reference).

Run with pytest, or directly as a script (``python tests/test_reference.py``) on the server
where torch/transformers and the private checkpoint/images exist.  Heavy tests skip cleanly
when the checkpoint or the frozen images are not available (e.g. on a laptop).

The native-reference test pins the lead-verified fixed-16 greedy sequence of
``coco_airplane_000000005477``: [64, 1588, 12644, 24683, 5586, 319, 1353, 286, 281, 9003,
256, 32813, 220, 50256, 64, 1588] (EOS at step 13), and HF generate stopped at the EOS.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

_TESTS_DIR = Path(__file__).resolve().parent
_EXP_DIR = _TESTS_DIR.parent
if str(_EXP_DIR) not in sys.path:
    sys.path.insert(0, str(_EXP_DIR))

import data as D  # noqa: E402
import metrics as M  # noqa: E402

W = None
R = None

AIRPLANE = "coco_airplane_000000005477"
AIRPLANE_LEAD_FIXED_IDS = [64, 1588, 12644, 24683, 5586, 319, 1353, 286, 281, 9003, 256, 32813, 220, 50256, 64, 1588]
CAPTION = "a large jetliner sitting on top of an airport tarmac "  # tokenizer keeps the trailing space

_CACHE: dict = {}


def _skip(reason: str):
    try:
        import pytest
        pytest.skip(reason)
    except ImportError:
        print(f"SKIP: {reason}")
        return "skip"


def _has_model() -> bool:
    try:
        import weights as _W
        md = Path(_W.snapshot())
        return (md / "model.safetensors").exists() or (md / "pytorch_model.bin").exists()
    except Exception:
        return False


def _image_path(image_id: str) -> Path | None:
    try:
        m = D.load_manifest()
        p = D.image_path(image_id, manifest=m)
        return p if p.exists() else None
    except Exception:
        return None


def _bundle():
    global W, R
    if "bundle" not in _CACHE:
        import weights as _W
        import reference as _R
        W, R = _W, _R
        _CACHE["bundle"] = R.HFBundle()
    return _CACHE["bundle"]


def _airplane_result():
    """One full run_image on coco_airplane_000000005477 (cached across tests)."""
    if "airplane" in _CACHE:
        return _CACHE["airplane"]
    global W, R
    p = _image_path(AIRPLANE)
    if p is None or not _has_model():
        return None
    bundle = _bundle()
    rec = D.record(AIRPLANE)
    tmp = Path(tempfile.mkdtemp(prefix="vitgpt2_ref_test_"))
    res = R.run_image(rec, p, bundle, out_dir=tmp / AIRPLANE, verify_greedy=True)
    res["_out_dir"] = tmp / AIRPLANE
    _CACHE["airplane"] = res
    return res


# ── metrics ─────────────────────────────────────────────────────────────────────────────────────────────────────────

def test_metrics_tensor_basics():
    ref = np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]])
    cand = ref.copy()
    c = M.compare(cand, ref)
    assert c["max_abs"] == 0.0 and c["rmse"] == 0.0 and c["rel_l2"] == 0.0
    assert c["rel_linf"] == 0.0 and c["cosine"] == 1.0
    assert c["non_finite_candidate"] == 0 and c["non_finite_reference"] == 0 and c["numel"] == 6

    b = np.array([1.0, 0.0, 0.0])
    a = np.array([1.0, 1.0, 0.0])
    assert M.max_abs(a, b) == 1.0
    assert abs(M.rel_l2(a, b) - 1.0) < 1e-15          # ||a-b||=1, ||b||=1
    assert abs(M.rel_linf(a, b) - 1.0) < 1e-15
    assert abs(M.cosine(a, b) - 1.0 / np.sqrt(2.0)) < 1e-15
    assert M.non_finite_count(np.array([1.0, np.nan, np.inf])) == 2
    # rel_l2 is a flattened vector norm, not a mean of per-row norms
    a2 = np.array([[1.0, 0.0], [0.0, 1.0]])
    b2 = np.array([[1.0, 0.0], [0.0, 0.0]])
    assert abs(M.rel_l2(a2, b2) - 1.0) < 1e-15
    assert abs(M.rmse(a2, b2) - 0.5) < 1e-15   # one nonzero of four entries: sqrt(1/4)
    # zero reference
    assert M.rel_l2(np.zeros(3), np.zeros(3)) == 0.0
    assert M.rel_l2(np.ones(3), np.zeros(3)) == float("inf")


def test_metrics_logits_and_tokens():
    rng = np.random.default_rng(0)
    ref = rng.normal(size=(4, 7))
    cand = ref + 1e-3 * rng.normal(size=(4, 7))
    rep = M.logits_report(ref, cand)
    assert rep["aggregate"]["steps"] == 4 and rep["aggregate"]["vocab"] == 7
    assert len(rep["per_step"]) == 4
    assert rep["aggregate"]["top1_agreement"] == 1.0
    assert rep["aggregate"]["mean_rel_l2"] < 1e-2

    lg = np.array([[5.0, 1.0, 3.0, 0.0, -1.0, 2.0, 4.0]])
    assert int(M.top1(lg)[0]) == 0
    assert list(M.top5(lg)[0]) == [0, 6, 2, 5, 1]
    assert abs(float(M.argmax_margin(lg)[0]) - 1.0) < 1e-12   # 5 - 4
    assert M.top5_overlap(lg, lg) == 1.0

    assert M.first_divergence([1, 2, 3, 4], [1, 2, 9, 4]) == 2
    assert M.first_divergence([1, 2, 3], [1, 2, 3]) is None
    assert M.first_divergence([1, 2], [1, 2, 3]) == 2
    tr = M.token_report([1, 2, 3, 4], [1, 2, 9, 9])
    assert tr["first_divergence"] == 2 and tr["common_prefix_len"] == 2 and tr["equal"] is False
    assert M.token_report([1, 2, 3], [1, 2, 3])["equal"] is True

    rep2 = M.logits_report(ref, cand, reference_ids=[1, 2, 3, 4], candidate_ids=[1, 2, 3, 5])
    assert rep2["aggregate"]["first_divergence"] == 3
    assert rep2["aggregate"]["tokens_equal"] is False


# ── frozen manifest ──────────────────────────────────────────────────────────────────────────────────────────────────

def test_frozen_manifest():
    m = D.load_manifest()
    assert m["schema"] == "medveil-vitgpt2-images/v1"
    assert m["counts"] == {"calibration": 32, "validation": 8, "test": 8}
    recs = m["images"]
    assert len(recs) == 48
    ids = [r["id"] for r in recs]
    assert len(set(ids)) == 48
    for s, n in D.SPLIT_COUNTS.items():
        assert len(m["splits"][s]) == n == len(D.records(s))
        assert set(m["splits"][s]) <= set(ids)
    # splits are disjoint
    a, b, c = (set(m["splits"][s]) for s in D.SPLITS)
    assert not (a & b) and not (a & c) and not (b & c)
    # content coverage: every required tag appears, and every split has several tags
    tags = {r["content_tag"] for r in recs}
    assert set(D.CONTENT_TAGS) <= tags
    assert m["content_tags"] == {t: sum(1 for r in recs if r["content_tag"] == t) for t in D.CONTENT_TAGS}
    for s in D.SPLITS:
        assert len({r["content_tag"] for r in D.records(s)}) >= 4
    # every record carries provenance, sha256, license, and evidence
    for r in recs:
        assert len(r["sha256"]) == 64 and r["bytes"] > 0
        assert r["path"] == f"{r['split']}/{r['id']}.jpg"
        assert r["url"].startswith("https://hf-mirror.com/datasets/")
        assert r["license"] and r["evidence"]
        assert r["source"] in m["sources"]
        if r["source"] == "coco-val2017-mini500":
            assert r["evidence"]["target_category"] in r["evidence"]["coco_categories"]
            assert r["evidence"]["target_area_frac"] >= 0.04
            assert r["original_url"] and r["license"].get("name")
        else:
            assert r["evidence"]["places_class"] == r["content_subtag"]
    # all 10 tags covered across the 48; food subtags include 5 dishes
    subs = {r["content_subtag"] for r in recs if r["content_tag"] == "food"}
    assert {"pizza", "sandwich", "cake", "donut", "hot dog"} <= subs
    # sources pinned
    assert m["sources"]["coco-val2017-mini500"]["revision"] == "6c5d8d10dab92cf6f2cd476e1d5509ab5786cb88"
    assert m["sources"]["places365-val"]["revision"] == "9cbdeadc785f7fe6ef39ba79e40d71a05d3a0db7"
    # selection rule recorded
    assert m["selection"]["visual_review_rejects"]
    assert m["selection"]["seed_prefix"]


def test_manifest_images_verify_if_present():
    m = D.load_manifest()
    root = D.data_root()
    if not (root / "manifest.json").exists():
        return _skip("private image root not mounted here (server-only images)")
    errs = D.verify(root=root, manifest=m)
    assert errs == [], f"image verification errors: {errs[:5]}"
    assert len(D.records("calibration")) == 32 and len(D.records("validation")) == 8 and len(D.records("test")) == 8


def test_data_helpers():
    m = D.load_manifest()
    rec = D.record(AIRPLANE, m)
    assert rec["split"] == "calibration" and rec["content_tag"] == "airplane"
    assert AIRPLANE in D.split_ids("calibration", m)
    p = D.image_path(rec, root="/tmp/some-root", manifest=m)
    assert str(p).replace("\\", "/").endswith(f"calibration/{AIRPLANE}.jpg")
    got = list(D.iter_split("validation", root="/tmp/some-root", manifest=m))
    assert len(got) == 8 and all(g[0]["split"] == "validation" for g in got)


# ── checkpoint ───────────────────────────────────────────────────────────────────────────────────────────────────────

def test_checkpoint_verified():
    if not _has_model():
        return _skip("official checkpoint not present")
    global R
    if R is None:
        import reference as _R
        R = _R
    rep = R.verify_checkpoint(full_compare=True)
    assert rep["verified"] is True
    assert rep["pytorch_model_bin"]["sha256"] == "2605a69b760d0b218c3b5d2069ba070d28f279a16ce4bc87bf019b75a91553e6"
    assert rep["lm_head_tie"]["bitwise_equal"] is True
    assert rep["lm_head_tie"]["bin_bitwise_equal"] is True
    assert rep["bin_vs_safetensors"]["bitwise_equal"] is True
    assert rep["n_tensors"] == 493
    assert rep["top_level_prefixes"] == ["decoder", "encoder"]


# ── preprocessing / native HF + FP64 reference ───────────────────────────────────────────────────────────────────────

def test_preprocessing_matches_weights():
    p = _image_path(AIRPLANE)
    if p is None or not _has_model():
        return _skip("checkpoint or frozen images not present")
    bundle = _bundle()
    px = bundle.preprocess(p)
    assert px["pixel_values_hf"].shape == (3, 224, 224)
    assert px["pixels_weights"].shape == (3, 224, 224)
    assert px["patch_rows"].shape == (197, 768)
    assert px["patch_rows"][0].sum() == 0.0
    # ViTImageProcessor (ViTImageProcessorPil, resample=2 bilinear) vs weights.preprocess_image
    assert M.max_abs(px["pixel_values_hf"], px["pixels_weights"]) < 1e-5
    assert M.rel_l2(px["pixel_values_hf"], px["pixels_weights"]) < 1e-6
    # patch_rows reproduces weights.image_rows exactly
    assert np.array_equal(px["patch_rows"], W.image_rows(p))
    assert "ViTImageProcessor" in px["processor_class"]


def test_native_reference_bundle():
    res = _airplane_result()
    if res is None:
        return _skip("checkpoint or frozen images not present")
    hf, fp64, met, meta = res["hf"], res["fp64"], res["metrics"], res["meta"]
    fixed = hf["fixed"]
    seq = hf["sequences"]

    # --- lead-verified sequence pin ---
    assert [int(v) for v in fixed["ids"]] == AIRPLANE_LEAD_FIXED_IDS
    assert [int(v) for v in fixed["step_input_ids"]] == [50256] + AIRPLANE_LEAD_FIXED_IDS[:-1]
    assert seq["fixed16"]["eos_step"] == 13
    assert seq["hf_generate"]["ids"] == AIRPLANE_LEAD_FIXED_IDS[:14]
    assert seq["hf_generate"]["ended_with_eos"] is True
    assert seq["hf_generate"]["text"] == CAPTION
    assert seq["fixed16"]["client_caption"] == CAPTION
    assert seq["consistency"]["generate_ids_match_fixed_prefix"] is True
    assert seq["consistency"]["generate_stopped_at_first_eos"] is True
    assert [int(v) for v in fp64["greedy_ids"]] == AIRPLANE_LEAD_FIXED_IDS
    assert fp64["greedy_ids_match_greedy_fn"] is True      # slow weights.greedy == one-pass fast path
    assert fp64["greedy_stepwise_used"] is False
    assert fp64["one_pass_argmax_ids"] == AIRPLANE_LEAD_FIXED_IDS
    # one teacher-forced pass row s must equal the step-by-step decoder_ref logits on [BOS]+ids[:s]
    enc_store, dec_store = R.weight_stores()
    enc_ln = fp64["ln"]
    for s in (0, 7, 15):
        prefix = [50256] + AIRPLANE_LEAD_FIXED_IDS[:s]
        step_lg = W.decoder_ref(dec_store, enc_ln, prefix)[-1]
        assert M.max_abs(fp64["logits_on_hf_prefix"][s], step_lg) < 1e-9
        assert M.rel_l2(fp64["logits_on_hf_prefix"][s], step_lg) < 1e-9

    # --- shapes / finiteness ---
    assert hf["encoder"]["patch_embed"].shape == (196, 768)
    assert hf["encoder"]["embeddings"].shape == (197, 768)
    assert hf["encoder"]["ln"].shape == (197, 768)
    for li in range(12):
        assert hf["encoder"][f"block_{li:02d}"].shape == (197, 768)
        assert np.isfinite(hf["encoder"][f"block_{li:02d}"]).all()
    assert fixed["logits"].shape == (16, 50257)
    assert fixed["self_attn"].shape == (16, 12, 768)
    assert fixed["cross_attn"].shape == (16, 12, 768)
    assert fixed["mlp"].shape == (16, 12, 768)
    assert fixed["block_out"].shape == (16, 12, 768)
    assert fixed["ln_f"].shape == (16, 768)
    assert fixed["input_embeds"].shape == (16, 768)
    assert np.isfinite(fixed["logits"]).all()
    assert fixed["cross_kv"] is not None and fixed["cross_kv"]["k_11"].shape == (197, 768)
    assert fp64["logits_on_hf_prefix"].shape == (16, 50257)
    assert fp64["own_logits"].shape == (16, 50257)

    # --- reference reaches: HF fixed step logits reproduce the greedy argmax ---
    for s, tok in enumerate(AIRPLANE_LEAD_FIXED_IDS):
        assert int(np.argmax(fixed["logits"][s])) == tok
        assert int(np.argmax(fp64["logits_on_hf_prefix"][s])) == tok

    # --- FP64 vs HF metrics within expected float32 tolerance ---
    assert met["pixels_hf_vs_weights"]["max_abs"] < 1e-5
    assert met["encoder_fp64_vs_hf"]["patch_embed"]["rel_l2"] < 2e-5
    assert met["encoder_fp64_vs_hf"]["embeddings"]["rel_l2"] < 2e-5
    assert met["encoder_fp64_vs_hf"]["worst_block_rel_l2"] < 2e-4
    assert met["encoder_fp64_vs_hf"]["ln"]["rel_l2"] < 2e-4
    assert met["cross_kv_fp64_vs_hf"]["hook_available"] is True
    assert met["cross_kv_fp64_vs_hf"]["worst_rel_l2"] < 2e-4
    # HF cross K/V hook matches the weights.py formula applied to the HF encoder LN
    for li in range(12):
        f = met["cross_kv_fp64_vs_hf"]["hf_hook_vs_weights_formula_on_hf_ln"][f"layer_{li:02d}"]
        assert f["k"]["rel_l2"] < 2e-4 and f["v"]["rel_l2"] < 2e-4
    lr = met["decoder_logits_fp64_vs_hf"]["aggregate"]
    assert lr["mean_rel_l2"] < 2e-3, lr["mean_rel_l2"]
    assert lr["top1_agreement"] == 1.0
    assert lr["first_divergence"] is None
    assert met["tokens_fp64_vs_hf"]["equal"] is True
    # HF generate scores are the same logits as the fixed-16 loop on the shared steps
    g = met["hf_generate_scores_vs_fixed_logits"]["aggregate"]
    assert g["mean_rel_l2"] < 1e-4 and g["top1_agreement"] == 1.0

    # --- saved files ---
    out = res["_out_dir"]
    expected = ["pixels.npz", "encoder_hf.npz", "encoder_fp64.npz", "cross_kv_hf.npz",
                "cross_kv_fp64.npz", "decoder_hf.npz", "decoder_fp64.npz", "meta.json"]
    for f in expected:
        assert (out / f).exists(), f"missing {f}"
    assert meta["schema"] == "medveil-vitgpt2-reference-image/v1"
    saved = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert saved["sequences"]["fixed16"]["ids"] == AIRPLANE_LEAD_FIXED_IDS
    assert saved["image"]["id"] == AIRPLANE
    dec = np.load(out / "decoder_hf.npz")
    assert dec["logits"].shape == (16, 50257) and dec["logits"].dtype == np.float32
    assert dec["self_attn"].shape == (16, 12, 768)
    enc = np.load(out / "encoder_fp64.npz")
    assert enc["ln"].shape == (197, 768) and enc["ln"].dtype == np.float64
    pix = np.load(out / "pixels.npz")
    assert pix["pixel_values_hf"].shape == (3, 224, 224) and pix["patch_rows"].shape == (197, 768)
    kv = np.load(out / "cross_kv_hf.npz")
    assert kv["k_00"].shape == (197, 768) and kv["v_11"].shape == (197, 768)


def test_teacher_forced_step_consistency():
    """Saved decoder inputs/embeddings/outputs reconstruct the residual stream and ln_f."""
    res = _airplane_result()
    if res is None:
        return _skip("checkpoint or frozen images not present")
    hf = res["hf"]
    fixed = hf["fixed"]
    # step 0 input is BOS; input embedding equals wte[BOS] + wpe[0]
    store = R.weight_stores()[1]
    bos_emb = store.tensor("transformer.wte.weight")[50256] + store.tensor("transformer.wpe.weight")[0]
    assert M.max_abs(fixed["input_embeds"][0], bos_emb) < 1e-5
    # per-step reconstruction: after_cross + mlp = block_out; final layer block_out + ln_f
    block_in = fixed["input_embeds"][0]
    for li in range(12):
        after_self = block_in + fixed["self_attn"][0, li]
        after_cross = after_self + fixed["cross_attn"][0, li]
        block_out = after_cross + fixed["mlp"][0, li]
        assert M.max_abs(block_out, fixed["block_out"][0, li]) < 5e-4
        block_in = fixed["block_out"][0, li]
    # final LN output reproduces the HF logits at step 0 through the tied LM head
    logits0 = fixed["ln_f"][0] @ store.tensor("transformer.wte.weight").T
    assert M.max_abs(logits0, fixed["logits"][0]) < 1e-2
    assert int(np.argmax(logits0)) == int(fixed["ids"][0])


def _trim_perseus_config(cfg, max_block: int, fields=("norm", "softmax", "gelu")):
    """Keep only the block sites 0..max_block of a parsed Perseus Configs (the shipped vit_base
    configs were fitted on a different ViT; this model's exact encoder block outputs reach
    +-1300 by block 11, far outside those norm bands, so only low blocks stay in range)."""
    keep = {}
    for f in fields:
        keep[f] = {k: v for k, v in getattr(cfg, f).items()
                   if k.startswith("transformer.h.") and int(k.split(".")[2]) <= max_block}
    return type(cfg)(model=cfg.model, norm=keep["norm"], softmax=keep["softmax"], gelu=keep["gelu"],
                     cutmax=cfg.cutmax, lnf_fold=cfg.lnf_fold)


def test_approx_reference_smoke():
    """Approx reference: exact fallback equals weights.py; Perseus-config path runs and is sane."""
    p = _image_path(AIRPLANE)
    if p is None or not _has_model():
        return _skip("checkpoint or frozen images not present")
    global R
    if R is None:
        import reference as _R
        R = _R
    if not hasattr(R, "approx_reference"):
        return _skip("approx_reference not implemented yet")
    rows = W.image_rows(p)

    # 1. no configs -> every site exact: must reproduce the weights.py FP64 reference
    out = R.approx_reference(rows, max_new=2, use_cutmax=False)
    assert out["tokens"] == [64, 1588]
    assert out["logits"].shape == (2, 50257)
    enc_store, dec_store = R.weight_stores()
    exact_logits = W.decoder_ref(dec_store, W.encoder_ref(enc_store, rows)[1], [50256, 64]).astype(np.float64)
    assert M.max_abs(out["logits"], exact_logits) < 1e-9
    assert out["sites"]["enc"] == {"norm": 0, "softmax": 0, "gelu": 0}
    assert out["sites"]["dec"] == {"norm": 0, "softmax": 0, "gelu": 0}

    # 2. Perseus-format configs: encoder blocks 0..4 from vit_base (blocks >=5 would overflow the
    #    shipped bands), decoder from gpt2_base (cross-attention sites fall back to exact)
    vit_cfg = _EXP_DIR.parents[2] / "perseus" / "python" / "perseus" / "configs" / "model" / "approximation" / "vit_base" / "configs.json"
    gpt_cfg = _EXP_DIR.parents[2] / "perseus" / "python" / "perseus" / "configs" / "model" / "approximation" / "gpt2_base" / "configs.json"
    if not vit_cfg.exists() or not gpt_cfg.exists():
        return _skip("Perseus approximation configs not present")
    try:
        from perseus.impl.config import load_configs
        enc_trim = _trim_perseus_config(load_configs(str(vit_cfg)), 4)
        dec_cfg = load_configs(str(gpt_cfg))
    except ImportError as e:
        return _skip(f"Perseus plaintext mirror unavailable: {e}")
    out2 = R.approx_reference(rows, enc_configs=enc_trim, dec_configs=dec_cfg, max_new=2, use_cutmax=False)
    assert out2["tokens"] == [64, 1588], out2["tokens"]
    assert out2["logits"].shape == (2, 50257) and np.isfinite(out2["logits"]).all()
    assert out2["sites"]["enc"] == {"norm": 10, "softmax": 5, "gelu": 5}
    # decoder counts are per application: 2 greedy steps x (25 norms, 12 self-attn softmax, 12 GELUs)
    assert out2["sites"]["dec"]["norm"] == 50 and out2["sites"]["dec"]["softmax"] == 24
    assert out2["sites"]["dec"]["gelu"] == 24
    assert out2["sites"]["cutmax"] == 0
    # teacher-forced prefix mode on the exact greedy ids returns logits for the same prefixes
    ap_tf = R.approx_reference(rows, enc_configs=enc_trim, dec_configs=dec_cfg, max_new=2,
                               prefix_tokens=[64, 1588], use_cutmax=False)
    assert ap_tf["mode"] == "teacher_forced_prefix"
    assert ap_tf["logits"].shape == (2, 50257)
    assert M.max_abs(ap_tf["logits"], out2["logits"]) < 1e-9
    # logits stay close to the exact FP64 reference (shipped configs are fitted for other activations)
    assert M.rel_l2(out2["logits"][0], exact_logits[0]) < 1e-2
    # approx_report against exact FP64 on the same prefixes
    rep = R.approx_report(rows, enc_configs=enc_trim, dec_configs=dec_cfg, max_new=2,
                          use_cutmax=False, exact_tokens=[64, 1588])
    assert rep["tokens_approx_vs_exact"]["equal"] is True
    assert rep["encoder_approx_vs_exact"]["worst_block_rel_l2"] < 2e-2
    assert rep["logits_approx_vs_exact_on_exact_prefix"]["aggregate"]["top1_agreement"] == 1.0
    assert rep["sites"]["enc"] == {"norm": 10, "softmax": 5, "gelu": 5}


# ── minimal runner (no pytest required) ──────────────────────────────────────────────────────────────────────────────

def _main() -> int:
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = []
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except Exception as e:  # noqa: BLE001
            import traceback
            failed.append(name)
            print(f"FAIL {name}: {type(e).__name__}: {e}")
            traceback.print_exc()
    print(f"\n{len(tests) - len(failed)}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(_main())
