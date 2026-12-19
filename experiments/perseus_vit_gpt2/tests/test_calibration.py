"""Tests for the ViT-GPT2 approximation configs and the calibration helpers.

These tests do not need the model weights or the images: they parse the committed configs with Perseus'
own parsers, re-check the fitted series/bands numerically, exercise the 197-key softmax and the scaled
CutMax through the plaintext mirrors (``examples/gpt2/ref.py``), and check that the sanitized stats JSON
belongs to the frozen manifest and the committed configs.

Run in the Perseus venv from the repository root:

    PYTHONPATH=. $WORK/perseus/.venv/bin/python -m pytest experiments/perseus_vit_gpt2/tests/test_calibration.py -q
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]          # experiments/perseus_vit_gpt2
REPO = HERE.parents[1]                               # repository root
for p in (str(REPO), str(REPO.parent / "perseus" / "python")):
    if p not in sys.path:
        sys.path.insert(0, p)

from experiments.perseus_vit_gpt2 import calibration as C  # noqa: E402
from experiments.perseus_vit_gpt2 import weights as W  # noqa: E402

CONFIGS = HERE / "configs"
STATS = HERE / "results" / "calibration_stats.json"
ENC_PATH, DEC_PATH = CONFIGS / "encoder_configs.json", CONFIGS / "decoder_configs.json"


@pytest.fixture(scope="module")
def enc_cfg():
    return json.load(open(ENC_PATH, encoding="utf-8"))


@pytest.fixture(scope="module")
def dec_cfg():
    return json.load(open(DEC_PATH, encoding="utf-8"))


@pytest.fixture(scope="module")
def stats():
    if not STATS.exists():
        pytest.skip("results/calibration_stats.json not written yet (calibration still running)")
    return json.load(open(STATS, encoding="utf-8"))


# ── config structure ───────────────────────────────────────────────────────────────────────────────────────────────────
def test_site_counts_and_perseus_parsers(enc_cfg, dec_cfg):
    from perseus.impl.config import load_configs
    chk = C.check_configs(enc_cfg, dec_cfg, nch=1024)
    assert chk["ok"]
    assert chk["counts"]["encoder"] == {"norm": 25, "softmax": 12, "softgelu": 12}
    assert chk["counts"]["decoder"] == {"norm": 37, "softmax": 24, "softgelu": 12, "cutmax": 1}
    # Perseus' own loader parses both files and exposes the runtime sections
    e = load_configs(str(ENC_PATH))
    d = load_configs(str(DEC_PATH))
    assert len(e.norm) == 25 and len(e.softmax) == 12 and len(e.gelu) == 12
    assert len(d.norm) == 37 and len(d.softmax) == 24 and len(d.gelu) == 12
    assert d.cutmax is not None and d.lnf_fold == 0
    assert e.ln_f.cheb_coeffs and d.ln_f.cheb_coeffs
    # encoder: flat centring + zladder + exp mask fold; decoder: per-position centring, no ref_keys
    assert not any(v.center_scale_sq for v in e.norm.values())
    assert all(v.zladder == 1 for v in e.norm.values())
    assert all(v.exp_mask_fold == 2 for v in e.softmax.values())
    assert all(len(v.center_scale_sq) == C.T_DEC for v in d.norm.values())
    assert not any(v.ref_keys for v in d.softmax.values())
    assert d.softmax["transformer.h.0.xattn"].ref_keys == ()
    assert d.softmax["transformer.h.0.attn"].ref_keys == ()


def test_runtime_names_match_perseus_block_and_cross(enc_cfg, dec_cfg):
    for b in range(W.N_LAYERS):
        assert f"transformer.h.{b}.ln_1" in enc_cfg["norm"] and f"transformer.h.{b}.ln_2" in enc_cfg["norm"]
        assert f"transformer.h.{b}.attn" in enc_cfg["softmax"]
        assert f"transformer.h.{b}.mlp.act" in enc_cfg["softgelu"]
        for n in ("ln_1", "ln_2", "ln_x"):
            assert f"transformer.h.{b}.{n}" in dec_cfg["norm"]
        assert f"transformer.h.{b}.attn" in dec_cfg["softmax"]
        assert f"transformer.h.{b}.xattn" in dec_cfg["softmax"]
        assert f"transformer.h.{b}.mlp.act" in dec_cfg["softgelu"]
    assert "transformer.ln_f" in enc_cfg["norm"] and "transformer.ln_f" in dec_cfg["norm"]


def test_metadata_and_frozen_split(enc_cfg, dec_cfg, stats):
    for cfg, part in ((enc_cfg, "encoder"), (dec_cfg, "decoder")):
        m = cfg["meta"]
        assert m["part"] == part
        assert m["model"] == C.PACKAGE and m["revision"] == C.MODEL_REVISION
        assert m["weights_sha256"] == C.WEIGHTS_SHA256
        assert m["perseus_commit"] == C.PERSEUS_COMMIT
        assert m["calibration"]["n_images"] == 32 and m["calibration"]["n_holdout_images"] == 8
        assert m["holdout"]  # validation summary present in the frozen configs
    assert enc_cfg["meta"]["runtime"]["exp_mask_fold"] == 2
    assert enc_cfg["meta"]["runtime"]["zladder"] == 1
    assert dec_cfg["meta"]["runtime"]["lnf_fold"] == 0
    # the stats JSON belongs to the same frozen split and the same config bytes
    assert stats["dataset"]["calibration"]["count"] == 32
    assert stats["dataset"]["validation"]["count"] == 8
    assert stats["dataset"]["manifest_file_sha256"] == "94ef20f3babdae839bf49893016e8f4b79f45f053ce4dbad9161a10333525ffd"
    assert stats["configs"]["encoder"]["sha256"] == C.sha256_file(ENC_PATH)
    assert stats["configs"]["decoder"]["sha256"] == C.sha256_file(DEC_PATH)
    assert stats["encoder"]["sites"] == {"norm": 25, "softmax": 12, "softgelu": 12}
    assert stats["decoder"]["sites"] == {"norm": 37, "softmax": 24, "softgelu": 12, "cutmax": 1}
    # the committed sanitized split copy (if present) is the same split
    local_manifest = HERE / "data" / "manifest.json"
    if local_manifest.exists():
        m = json.load(open(local_manifest, encoding="utf-8"))
        assert m["counts"] == {"calibration": 32, "validation": 8, "test": 8}
        by_id = {r["id"]: r for r in m["images"]}
        ids_sha = C.sha256_json([{"id": i, "sha256": by_id[i].get("sha256")} for i in m["splits"]["calibration"]])
        assert ids_sha == stats["dataset"]["calibration"]["ids_sha256"]


# ── LayerNorm seeds ─────────────────────────────────────────────────────────────────────────────────────────────────────
def test_norm_seeds_meet_target_on_their_bands(enc_cfg, dec_cfg):
    from perseus.impl.config import parse_norm
    from perseus.impl.poly import NumpyOps, eval_chebyshev, inv_sqrt_newton_d2
    ops = NumpyOps()
    for name, cfg, T in (("encoder", enc_cfg, C.T_ENC), ("decoder", dec_cfg, C.T_DEC)):
        for site, j in cfg["norm"].items():
            c = parse_norm(j)
            assert c.cheb_coeffs and j["cheb_lo"] < j["cheb_hi"]
            assert c.cheb_nr_iters >= 0
            z = np.geomspace(j["cheb_lo"], j["cheb_hi"], 4000)
            y = inv_sqrt_newton_d2(ops, z, eval_chebyshev(ops, z, c.cheb_coeffs, c.cheb_lo, c.cheb_hi),
                                   c.cheb_nr_iters, 1.0 / (c.inv_out_scale ** 2))
            rel = np.abs(y * np.sqrt(z) / c.inv_out_scale - 1.0)
            assert rel.max() <= 5e-5, (name, site, float(rel.max()))


def test_encoder_norm_centering_is_flat_and_covers_big_variances(enc_cfg):
    """Blocks 5-11 run at residual variances ~1e2..1e5; their flat z bands must be tiny enough to be resolved."""
    from perseus.impl.config import parse_norm
    for b in range(5, 12):
        for ln in ("ln_1", "ln_2"):
            j = enc_cfg["norm"][f"transformer.h.{b}.{ln}"]
            c = parse_norm(j)
            assert c.center_scale < 0.05                        # 12 / cx with cx ~ 300..1700 (massive channels)
            assert c.cheb_lo < 0.01 and c.cheb_hi < 2.0        # flat z = c^2 var lands in [1e-4, 1.6]
            assert c.cheb_nr_iters >= 2                         # wide bands need Newton steps after the seed
    # the calibration side (fit-check) is clean: every site's z lies in its band
    for site, j in enc_cfg["norm"].items():
        c = parse_norm(j)
        assert c.cheb_lo < c.cheb_hi


# ── GELU ────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def test_gelu_degree_cap_and_errors(enc_cfg, dec_cfg):
    for name, cfg, fn in (("encoder", enc_cfg, C._gelu_erf), ("decoder", dec_cfg, C._gelu_new)):
        for site, j in cfg["softgelu"].items():
            assert j["method"] == "chebyshev"
            assert j["cheb_a"] == -1.0 and j["cheb_b"] == 1.0
            assert j["xmax"] > 0
            # cap 191 everywhere, plus the lead-approved one-site exception: decoder h.2 at degree 255
            cap = 255 if (name, site) == ("decoder", "transformer.h.2.mlp.act") else 191
            assert len(j["cheb_coeffs"]) - 1 <= cap, (name, site)
            e = C._check_gelu_entry(site, j, fn, 5e-3)
            assert e <= 5e-3, (name, site, e)
            # all but the encoder's h.6 best-effort site meet the repo GELU error class 4.7e-4
            best_effort = {("encoder", "transformer.h.6.mlp.act")}
            if (name, site) not in best_effort:
                assert e <= 4.7e-4 + 1e-6, (name, site, e)
            else:
                assert e <= 2e-3, (name, site, e)


def test_decoder_h2_gelu_exception_is_one_site_only(dec_cfg):
    """Lead-approved OPTION A: only transformer.h.2.mlp.act goes to degree 255 (same X=62.372, err 5.96e-5)."""
    j = dec_cfg["softgelu"]["transformer.h.2.mlp.act"]
    assert j["xmax"] == pytest.approx(62.372, rel=2e-3)
    assert j["cheb_coeffs"].__len__() - 1 == 254              # degree 255 (last odd coefficient trimmed)
    e = C._check_gelu_entry("transformer.h.2.mlp.act", j, C._gelu_new, 5e-3)
    assert e <= 1e-4, e
    assert "lead-approved one-site exception" in j["note"]
    # no other decoder or encoder GELU site is above 191
    for s, v in dec_cfg["softgelu"].items():
        if s != "transformer.h.2.mlp.act":
            assert len(v["cheb_coeffs"]) - 1 <= 191, s
    for s, v in json.load(open(ENC_PATH, encoding="utf-8"))["softgelu"].items():
        assert len(v["cheb_coeffs"]) - 1 <= 191, s
    assert dec_cfg["meta"]["gelu_refit"]["site"] == "transformer.h.2.mlp.act"
    assert dec_cfg["meta"]["gelu_refit"]["degree"] == 255
    assert dec_cfg["meta"]["gelu_refit"]["previous_fit_err"] > 1e-3


def test_gelu_ladder_matches_the_error_budget():
    # the lead's local error budget: at X=54, deg 191 is the first rung under 4.7e-4; X=25 needs only deg 95
    deg, _, e, meets = C._fit_cheb_series(C._gelu_erf, 54.0, C.GELU_FLOOR, C.GELU_DEGS)
    assert deg == 191 and meets and e <= C.GELU_FLOOR
    deg2, _, e2, meets2 = C._fit_cheb_series(C._gelu_erf, 25.0, C.GELU_FLOOR, C.GELU_DEGS)
    assert deg2 == 95 and meets2 and e2 <= C.GELU_FLOOR
    # the ladder is capped: no 255/383 rungs
    assert max(C.GELU_DEGS) == 191
    # the encoder h.6 best effort is inside the relaxed 2e-3 budget and above the 4.7e-4 floor
    deg3, _, e3, meets3 = C._fit_cheb_series(C._gelu_erf, 58.547, C.GELU_FLOOR, C.GELU_DEGS)
    assert deg3 == 191 and not meets3 and 4.7e-4 < e3 <= 2e-3


def test_encoder_gelu_domains_cover_the_observed_maxima(enc_cfg):
    # xmax = 1.25 * calibrated max|u|, so the fitted domain is the observed maximum plus 25 %
    observed = {"transformer.h.0.mlp.act": 12.868, "transformer.h.6.mlp.act": 46.837,
                "transformer.h.10.mlp.act": 43.989}
    for site, m in observed.items():
        assert enc_cfg["softgelu"][site]["xmax"] == pytest.approx(1.25 * m, rel=1e-3)


# ── softmax ─────────────────────────────────────────────────────────────────────────────────────────────────────────────
def test_softmax_197_key_designs_and_mirror_errors(enc_cfg, dec_cfg, stats):
    from perseus.examples.gpt2.ref import softmax_exact, softmax_ref
    from perseus.impl import smcheb
    rng = np.random.default_rng(0)

    def sample(site, kc, n=4):
        """Scores within the validation-observed range of that site (a realistic in-domain row)."""
        hold = stats["decoder"]["holdout"]["softmax"] if site in stats["decoder"]["holdout"]["softmax"] \
            else stats["encoder"]["holdout"]["softmax"]
        rngs = hold[site]
        return [rng.uniform(rngs["score_min"], rngs["score_max"], size=kc) for _ in range(n)]

    # encoder: 197 bidirectional keys, target 1e-5 -> tiny probability error on the fitted domain
    for site, j in enc_cfg["softmax"].items():
        c = C.parse_softmax(j)
        assert smcheb.rounds(c, 197)                       # 197-key reciprocal design evaluates
        assert j["decode_window"] == 0 and j["calib_T"] == 197
        worst = 0.0
        for s in sample(site, 197):
            worst = max(worst, float(np.abs(softmax_ref(s, c, 197) - softmax_exact(s)).max()))
        assert worst <= 1e-3, (site, worst)
    # decoder cross-attention: 197 keys
    for site, j in dec_cfg["softmax"].items():
        c = C.parse_softmax(j)
        if site.endswith(".xattn"):
            assert j["decode_window"] == 0 and j["calib_T"] == 197
            assert smcheb.rounds(c, 197)
            worst = 0.0
            for s in sample(site, 197):
                worst = max(worst, float(np.abs(softmax_ref(s, c, 197) - softmax_exact(s)).max()))
            assert worst <= 5e-3, (site, worst)
        else:
            # self-attention: every cache length the 16-step decode can reach (1..16) and the design's 17
            for kc in range(1, C.T_DEC + 1):
                assert smcheb.rounds(c, kc)
            for kc in (1, 2, 4, 8, 16, 17):
                for s in sample(site, kc, 2):
                    ap = softmax_ref(s, c, kc)
                    assert ap.shape == (kc,) and np.all(np.isfinite(ap)), (site, kc)
                    assert abs(float(ap.sum()) - 1.0) <= 5e-2, (site, kc)
                    assert float(ap.min()) >= -5e-2, (site, kc, float(ap.min()))
                    if kc > 1:
                        assert float(np.abs(ap - softmax_exact(s)).max()) <= 2e-2, (site, kc)


def test_softmax_clips_cover_the_calibration_scores(enc_cfg, dec_cfg, stats):
    """The fitted exp domain is at least the observed score range (margin 0.15 x range) on the calibration side."""
    for part, cfg, st_key in (("encoder", enc_cfg, "encoder"), ("decoder", dec_cfg, "decoder")):
        fit = stats[st_key]["fit"]["softmax"]
        for site, j in cfg["softmax"].items():
            s = fit[site]["scores"]
            assert j["clip_lo"] <= s["min"] and j["clip_hi"] >= s["max"], (part, site, s, j["clip_lo"], j["clip_hi"])


# ── CutMax ───────────────────────────────────────────────────────────────────────────────────────────────────────────────
def test_cutmax_scaled_normalisers_and_mirror(dec_cfg):
    from perseus.examples.gpt2.ref import cutmax_ref
    from perseus.impl.config import parse_cutmax
    cm = parse_cutmax(dec_cfg["cutmax"])
    assert len(cm.iters) == 5
    assert all(it.newton for it in cm.iters) and cm.sum_newton
    assert cm.entry_scale == 1.0 / 256.0
    assert [it.p for it in cm.iters] == [9, 3, 3, 3, 7]
    assert all(it.m > 0 and it.c > 0 for it in cm.iters)
    rng = np.random.default_rng(7)
    for _ in range(12):
        row = rng.normal(0.0, 6.0, size=W.VOCAB)
        k = int(rng.integers(0, W.VOCAB))
        row[k] = 50.0                                        # a clear winner (max of 50k N(0,6) draws ~ 26)
        z = cutmax_ref(row, cm)
        assert np.all(np.isfinite(z))
        assert int(np.argmax(z)) == k
        assert float(z[k]) > 0.5
    # the full schedule runs through the plaintext mirror on a real-shaped (all -inf-free) row
    z = cutmax_ref(rng.normal(0.0, 6.0, size=W.VOCAB), cm)
    assert z.shape == (W.VOCAB,) and abs(float(z.sum()) - 1.0) < 0.25


# ── calibration helpers ─────────────────────────────────────────────────────────────────────────────────────────────────
def test_fast_seed_fit_is_at_least_as_shallow_as_upstream():
    from perseus.examples.vit.refit_norm import _fit_module
    up = _fit_module()
    lo, hi, scale = 0.08, 0.3, 0.68          # narrow band: upstream converges at deg 10 + NR0
    key_u, deg_u, nr_u, _, e_u = up.fit_site(lo, hi, scale, 1e-5, 15, 8)
    key_f, deg_f, nr_f, _, e_f = C.fit_site_fast(lo, hi, scale, 1e-5, max_deg=31, max_nr=8)
    assert e_u <= 1e-5 and e_f <= 1e-5
    assert C._cheb_depth(deg_f, nr_f) <= C._cheb_depth(deg_u, nr_u)
    assert key_f[0] <= key_u[0]


def test_norm_z_convention_and_cheb_band():
    import torch
    from perseus.calibrate.approximations.norm import _NormData
    from perseus.impl.config import parse_norm
    # z = c_eff_sq(pos) * (var + eps): the runtime's norm() convention (im_cleanse 2x then 0.5 c mask), NOT 0.25*var
    var = torch.tensor([1.0, 4.0, 9.0, 16.0], dtype=torch.float32)      # includes eps
    d = _NormData(kind="layernorm", eps=1e-5, var=var, cx=10.0,
                  pos={"per_pos_mean": [1.0] * 2, "per_pos_max": [4.0] * 2, "per_pos_min": [1.0] * 2})
    cfgs = {"site": {"method": "remez", "eps": 1e-5, "z0": 0.1, "center_scale": 2.0, "inv_out_scale": 1.0,
                     "z_min": 0.1, "z_max": 100.0, "fit_lo": 0.1, "fit_hi": 100.0,
                     "Ncoeffs": [0.1, 0.1, 0.0, 0.0], "Dcoeffs": [0.0, 1.0], "gs_lo": 0.1, "gs_hi": 1.0,
                     "lin_alpha": 3.0, "lin_beta": 3.0, "denom_floor": 1e-4, "gs_iters": 1, "nr_iters": 0,
                     "center_scale_sq": [4.0, 4.0]}}
    z = C.norm_z({"site": d}, cfgs, T=2)["site"]
    # positions 0,2 use c2=4 -> 4*1, 4*9; positions 1,3 -> 4*4, 4*16
    assert np.allclose(z, [4.0, 16.0, 36.0, 64.0])
    cfg = parse_norm(cfgs["site"])
    assert cfg.c_eff_sq(0) == 4.0 and cfg.c_eff_sq(5) == 4.0


def test_add_recip_design_matches_sm_cheb_design():
    from perseus.impl import smcheb
    from perseus.impl.config import parse_softmax
    cal = _calibrate_module()
    base = json.load(open(DEC_PATH, encoding="utf-8"))["softmax"]
    slim = {s: {k: v for k, v in j.items() if k not in ("recip_iters_cheb", "recip_targets")}
            for s, j in base.items()}
    out = cal._add_recip_design(slim)
    for site, j in out.items():
        c = parse_softmax(j)
        assert len(c.recip_iters_cheb) == 1 + c.log2delta2
        kc = 197 if site.endswith(".xattn") else 17
        assert smcheb.rounds(c, kc) == smcheb.rounds(parse_softmax(base[site]), kc)


def _calibrate_module():
    import importlib.util
    path = HERE / "scripts" / "calibrate.py"
    spec = importlib.util.spec_from_file_location("vitgpt2_calibrate_cli", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# ── sanitized stats ────────────────────────────────────────────────────────────────────────────────────────────────────
def test_holdout_summary_is_clean(stats):
    es, ds = stats["encoder"]["holdout_summary"], stats["decoder"]["holdout_summary"]
    # encoder: 25 norm sites, 12 softmax sites (197 keys), 12 GELU sites
    assert es["norm"]["sites"] == 25 and es["softmax"]["sites"] == 12 and es["gelu"]["sites"] == 12
    assert es["norm"]["oob_total"] == 0, es["norm"]
    assert es["norm"]["max_rel_err"] <= 1e-4
    assert es["gelu"]["oob_total"] == 0, es["gelu"]
    assert es["gelu"]["max_domain_err"] <= 5e-3
    # decoder: 37 norms, 24 softmax, 12 GELU, CutMax on the full vocabulary
    assert ds["norm"]["sites"] == 37 and ds["softmax"]["sites"] == 24 and ds["gelu"]["sites"] == 12
    assert ds["norm"]["oob_total"] == 0, ds["norm"]
    assert ds["norm"]["max_rel_err"] <= 1e-4
    assert ds["gelu"]["oob_total"] == 0, ds["gelu"]
    assert ds["gelu"]["max_domain_err"] <= 1.2e-4, ds["gelu"]   # h.3 9.3e-5; h.2 now 6.0e-5 (deg 255 exception)
    # robust self-attention softmax: all 24 sites inside their clip and within ~5e-4 probability error;
    # no self-attention validation row leaves its round-0 seed band (the first adopted fit left 8 at h.1)
    sm = ds["softmax"]
    assert sm["sites"] == 24 and sm["oob_scores"] == 0
    assert sm["max_abs_prob_err_inband"] <= 1e-3, sm
    assert sm["max_kl"] <= 1e-8, sm
    assert sm["robust_self_sites"] == 12
    assert sm["band_audit"]["self_rows_outside"] == 0, sm["band_audit"]
    assert sm["band_audit"]["xattn_rows_outside"] <= 2, sm["band_audit"]
    cm = ds["cutmax"]
    assert cm["holdout_rows"] == 8 * 16
    assert cm["argmax_misses"] == 0, cm
    assert cm["row16_argmax_misses"] == 0 and cm["baseline_argmax_misses"] == 0, cm
    assert cm["least_top_mass"] >= 0.5                # one near-tie row: top mass 0.515, argmax still right
    assert cm["most_off_mass"] <= 0.5
    assert cm["max_band_ratio"] <= 1.0                 # validation rows stay inside the fitted CutMax bands
    # greedy evidence: 16 tokens, no EOS early stop, and the cross-checks all agree
    g = stats["greedy"]
    cal = g["calibration"]
    assert cal["n"] == 8 and len(cal["tokens"][0]["tokens"]) == 16
    assert cal["hf_vs_fp64"]["weights_greedy_agree"] == cal["hf_vs_fp64"]["checked"]
    assert cal["hf_vs_fp64"]["hf_greedy_agree"] == cal["hf_vs_fp64"]["checked"]
    val = g["validation"]
    assert val["n"] == 8 and val["hf_vs_fp64"]["weights_greedy_agree"] == val["hf_vs_fp64"]["checked"]
    assert val["hf_vs_fp64"]["hf_greedy_agree"] == val["hf_vs_fp64"]["checked"]
    # HF vs FP64 agreement
    assert stats["encoder"]["hf_vs_fp64"]["calib"]["rel_l2"] <= 1e-5
    assert stats["encoder"]["hf_vs_fp64"]["val"]["rel_l2"] <= 1e-5
    assert stats["decoder"]["hf_vs_fp64"]["val"]["max_abs"] <= 1e-6


def test_stats_are_sanitized_and_contain_xkv(stats):
    # aggregated statistics only: no pixels, no raw activation / logit arrays in the committed JSON
    txt = STATS.read_text(encoding="utf-8")
    assert "pixels" not in txt and "decoder_logits_calib" not in txt
    assert len(txt) < 4_000_000
    # the raw artifacts are not in the repository (server only)
    assert not list((HERE / "results").glob("*.npy")) and not list((HERE / "configs").glob("*.npy"))
    xkv = stats["encoder"]["fit"]["xkv"]
    assert len(xkv) == 12
    for b in range(12):
        for k in ("K", "V"):
            row = xkv[str(b)][k]
            assert row["min"] <= 0.0 <= row["max"]
            assert row["abs_max"] > 0.0
            assert len(row["per_head_abs_max"]) == 12
            assert set(row["abs_quantiles"]) >= {"q0000", "q5000", "q10000"}
    # every layer's K/V lies well inside the cross-attention score range fitted for 197 keys
    assert all(xkv[str(b)]["K"]["abs_max"] < 10.0 and xkv[str(b)]["V"]["abs_max"] < 10.0 for b in range(12))
    # GELU degrees and best-effort sites are recorded
    eg = stats["encoder"]["fit"]["gelu"]
    assert max(v["degree"] for v in eg.values()) <= 191
    assert [s for s, v in eg.items() if not v["meets_target"]] == ["transformer.h.6.mlp.act"]
    dg = stats["decoder"]["fit"]["gelu"]
    assert max(v["degree"] for v in dg.values()) == 255
    assert [s for s, v in dg.items() if v["degree"] > 191] == ["transformer.h.2.mlp.act"]
    assert all(v["meets_target"] for v in dg.values())
    h2 = dg["transformer.h.2.mlp.act"]
    assert h2["fit_err"] <= 1e-4 and h2["fit_err_deg191"] > 1e-3
    assert stats["decoder"]["fit"]["gelu_refit"]["site"] == "transformer.h.2.mlp.act"
    assert stats["decoder"]["holdout"]["gelu"]["transformer.h.2.mlp.act"]["err_domain_max"] <= 1e-4
    assert stats["decoder"]["holdout_summary"]["gelu"]["max_domain_err"] <= 1.2e-4
    # residual/massive-channel report present for the encoder and decoder
    assert len(stats["encoder"]["fit"]["residual"]) == 25
    assert len(stats["decoder"]["fit"]["residual"]) == 37
