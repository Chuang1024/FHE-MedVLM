"""Calibration of the Perseus approximation configs for ViT-GPT2 (MedVeil-I2T).

Target model: ``nlpconnect/vit-gpt2-image-captioning`` (revision dc68f91) on Perseus
(fdf59984): a ViT-B/16 encoder (197 tokens, hidden 768, 12 layers, eps 1e-12, exact GELU,
bidirectional attention, final LayerNorm -> 12 decoder layers' cross-attention K/V) and a
GPT-2 decoder with cross attention (17 positions, hidden 768, 12 layers, eps 1e-5,
``gelu_new``, full 50257-token vocabulary, BOS = EOS = 50256, tied LM head).

This module taps the *official HuggingFace model* in float64 (``transformers`` eager
attention) and fits Perseus' runtime configs on real activations of the frozen calibration
split.  It reuses Perseus' own calibration machinery rather than re-deriving it:

* LayerNorm sites: Perseus ``calibrate.approximations.norm._NormCollector`` +
  ``fit_norm_section`` (Remez + Goldschmidt numbers, per-site bands), then
  ``examples/vit/refit_norm``'s Chebyshev seed + Newton fit (``refit_norm_cheb.fit_site``)
  on the observed ``z = c_eff_sq(pos) (var + eps)`` band, exactly as ``examples/whisper/
  calibrate.py`` and ``examples/vit/refit_norm.py`` do for the shipped configs;
* softmax sites: pre-softmax scores captured by patching ``torch.nn.functional.softmax``
  while inside the attention modules (the same tap as Perseus' ``_SoftmaxCollector``) and
  ``calibrate.approximations.softmax.fit_softmax`` (the exact fit that produced
  ``vit_base_224`` / ``gpt2_base_n32_cm``), then ``impl.smcheb.design``
  (``scripts/utils/sm_cheb_design.py``) for the SM_CHEB_GS reciprocal counts;
* GELU sites: the GELU input is the output of the MLP's first linear (``fc1`` / ``c_fc``).
  Perseus' GELU target and error class (FLOOR = 4.7e-4, the repo's THOR level) are used
  with ``scripts/utils/fit_gelu_series.py``'s Chebyshev degree ladder, X = 1.25 x the
  calibrated ``xmax`` (the THOR ``raw_max_safety`` 1.5 x observed max |input|).  The
  encoder's target is the exact erf GELU (``hidden_act="gelu"``); the decoder's target is
  the official ``gelu_new`` (tanh) -- the function the runtime actually has to match (the
  erf-GELU fit of the GPT-2 base configs differs from gelu_new by up to 4.73e-4, exactly
  the FLOOR; fitting gelu_new removes that bias, cf. docs/CALIBRATION.md);
* CutMax: the frozen GPT-2 decode schedule (``gpt2_base_n32_cm``'s entry_scale / p / c / m)
  with its scaled normalisers refitted on the decoder's full-vocabulary logit rows by
  ``calibrate.approximations.cutmax.fit_scaled`` -- the same recipe as
  ``examples/whisper/calibrate.py:fit_cutmax`` -- and held-out rows checked through
  ``examples/gpt2/ref.cutmax_ref``;
* xkv: the encoder's final LayerNorm is the last encoder norm site; the decoder's
  cross-attention K/V magnitudes (``weights.cross_kv``) are reported per layer for the
  planner / documentation (no separate nonlinearity).

Site names are the runtime config names (``transformer.h.N.ln_1``, ``.ln_2``, ``.ln_x``,
``.attn``, ``.xattn``, ``.mlp.act``, ``transformer.ln_f``), matching
``perseus.impl.config.Configs.block/cross`` and ``examples/whisper/decoder.py``.

Nothing here edits weights.py, encoder.py, decoder.py or reference.py.  Raw per-image
logits / residual channel maxima are written to a private directory on the server (never
committed); the committed stats JSON contains only aggregated statistics.
"""
from __future__ import annotations

import dataclasses
import glob
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

# The box is a 25-CPU cgroup shared by several agents: keep BLAS/torch thread pools modest (the lead's 8-thread
# guidance) so one calibration pass does not starve the encoder/decoder fake runs.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "8")

import numpy as np

try:  # package import (tests, scripts)
    from . import weights as W
except ImportError:  # pragma: no cover - direct execution
    import weights as W  # type: ignore

ROOT = Path(__file__).resolve().parent
CONFIGS_DIR = ROOT / "configs"
RESULTS_DIR = ROOT / "results"

WORK_DEFAULT = "/root/autodl-tmp/medveil-vitgpt2"
PACKAGE = "nlpconnect/vit-gpt2-image-captioning"
MODEL_REVISION = W.MODEL_REV
WEIGHTS_SHA256 = W.WEIGHTS_SHA256
PERSEUS_COMMIT = "fdf599841c78d27ac921aef655f67bef02f6ff79"
CALIBRATION_TOOL = "experiments.perseus_vit_gpt2.scripts.calibrate"

# ── runtime site names ───────────────────────────────────────────────────────────────────────────────────────────────
N_LAYERS = W.N_LAYERS
ENC_NORM_SITES = ["transformer.ln_f"] + [f"transformer.h.{b}.ln_{i}" for b in range(N_LAYERS) for i in (1, 2)]
ENC_ATTN_SITES = [f"transformer.h.{b}.attn" for b in range(N_LAYERS)]
ENC_GELU_SITES = [f"transformer.h.{b}.mlp.act" for b in range(N_LAYERS)]
DEC_NORM_SITES = (["transformer.ln_f"]
                  + [f"transformer.h.{b}.{n}" for b in range(N_LAYERS) for n in ("ln_1", "ln_2", "ln_x")])
DEC_ATTN_SITES = [f"transformer.h.{b}.attn" for b in range(N_LAYERS)]
DEC_XATTN_SITES = [f"transformer.h.{b}.xattn" for b in range(N_LAYERS)]
DEC_GELU_SITES = [f"transformer.h.{b}.mlp.act" for b in range(N_LAYERS)]
T_DEC = W.MAX_NEW + 1          # [BOS] + 16 generated tokens: positions 0..16
T_ENC = W.T_VISUAL              # 197
VOCAB = W.VOCAB

# ── calibration knobs, transcribed from perseus/python/perseus/configs/model/approximation/ ──────────────────────────
# gpt2.yaml + vit_base.yaml / gpt2_cutmax.yaml + examples/whisper/calibrate.py defaults.
_NORM_COMMON = dict(
    per_layer=True, center_target=12.0, range_q_lo=0.0, range_q_hi=1.0, pos_q_lo=0.0, pos_q_hi=1.0,
    pos_floor_band=False, range_margin=0.15, z_max_safety=2.0, remez_d_num=3, remez_d_den=1,
    gs_init_method="linear", gs_target_err=1.0e-3, chain_noise=0.0, gs_max_iters=18, gs_iters=12,
    gs_drift_margin=1.0, nr_iters=3, nr_max_iters=8, denom_floor_frac=1.0e-3,
    rescale_target_df=0.35, rescale_basin_safety=0.85,
)
# vit_base.yaml: rescale_max_var_scaled 5.0, rescale_min_var_scaled_nl 0.03, rescale_min_var_scaled 0.35,
# z_min_safety 6.0, inv_y_max 2.5.
VIT_NORM = {**_NORM_COMMON, "inv_y_max": 2.5, "z_min_safety": 6.0, "rescale_max_var_scaled": 5.0,
            "rescale_min_var_scaled": 0.35, "rescale_min_var_scaled_nl": 0.03}
GPT2_NORM = {**_NORM_COMMON, "inv_y_max": 3.0, "z_min_safety": 1.0, "rescale_max_var_scaled": 1.0e9,
             "rescale_min_var_scaled": 0.0, "rescale_min_var_scaled_nl": 0.0}

# gpt2.yaml softmax; vit_base.yaml overrides bidirectional=true, decode_window=null.
_SOFTMAX_COMMON = dict(
    per_layer=True, fixed_delta_per_layer=False, rows_per_batch=2048,
    range_q_lo=0.0, range_q_hi=1.0, range_margin=0.15, delta0=None, delta1=4, delta2=16,
    delta1_min=1, delta1_max=16, delta2_min=2, delta2_max=32, poly_degree=8, target_delta0=2.5,
    magnitude_cap=2885.0, gs_init_method="chebyshev", init_q_lo=0.01, init_q_hi=1.0, d_safety=3.0,
    gs_target_err=1.0e-3, chain_noise=0.0, gs_max_iters=16, gs_iters=8, refine_drift_margin=1.0,
    denom_floor_frac=1.0e-3,
)
VIT_SOFTMAX = {**_SOFTMAX_COMMON, "bidirectional": True, "decode_window": None}
GPT2_SOFTMAX = {**_SOFTMAX_COMMON, "bidirectional": False, "decode_window": 160}

# GELU domain and degree ladder (lead decision 2026-12-19): S = max|u| (raw_max_safety 1.0, no range margin),
# X = 1.25 * S; GELU(x) = x/2 + even, so the Chebyshev series needs only even terms past T_1.  Degree ladder
# (63, 95, 127, 159, 191), error class 4.7e-4 (the repo's THOR level / max|gelu_new - gelu_erf|), hard cap 191:
# 255/383 were ~2x the plans' GELU graph cost (lead measured the local error budget: at X=54, deg 191 -> 3.25e-4,
# 159 -> 2.7e-3, 127 -> 1.6e-2).  A site whose 191-degree best effort is still above 5e-3 is range-split (encoder).
GELU_KNOBS = dict(d1=31, d2=27, range_q_hi=1.0, range_margin=0.0, raw_max_safety=1.0)

# scripts/utils/fit_gelu_series.py (ladder capped at 191 per the lead's decision)
GELU_XS = 1.25
GELU_FLOOR = 4.7e-4
GELU_EPS = 1e-9
GELU_DEGS = (63, 95, 127, 159, 191)
GELU_SPLIT_ERR = 5e-3             # encoder: only range-split when the capped 191-degree series cannot do better

# Softmax reciprocal-design targets: vit_base_224 (the default ViT plan's config) uses 1e-5 for the encoder;
# gpt2_base_n32_cm and whisper_base_en_dec_500 use smcheb.TGT_LAST = 1e-3 for the decode.
ENC_SM_TGT_LAST = 1.0e-5
DEC_SM_TGT_LAST = 1.0e-3

# LayerNorm Chebyshev seed target and safety (examples/whisper/calibrate.py defaults).
LN_SAFETY = 2.0
LN_TARGET_ERR = 1.0e-5
LN_DEGS = (63, 127, 255)
LN_MAX_NR = 8

CUTMAX_BASE = "configs/model/approximation/gpt2_base_n32_cm/configs.json"


# ── Perseus import bootstrap ────────────────────────────────────────────────────────────────────────────────────────
def _ensure_perseus():
    """Make the Perseus worktree importable when the venv has no editable install."""
    try:
        import perseus  # noqa: F401
        return
    except ImportError:
        pass
    cands = [os.environ.get("PERSEUS_PYTHON"), f"{WORK_DEFAULT}/perseus/python",
             str(ROOT.parents[2] / "perseus" / "python") if len(ROOT.parents) > 2 else None]
    for cand in cands:
        if cand and (Path(cand) / "perseus").is_dir():
            sys.path.insert(0, str(Path(cand)))
            return
    raise ImportError("perseus not importable: install it or set PERSEUS_PYTHON")


_ensure_perseus()

from perseus.calibrate.approximations.cutmax import fit_scaled  # noqa: E402
from perseus.calibrate.approximations.gelu import fit_thor_gelu  # noqa: E402
from perseus.calibrate.approximations.norm import (  # noqa: E402
    _NormCollector, _site_var_bounds, fit_norm, fit_norm_section,
)
from perseus.calibrate.approximations.softmax import fit_softmax  # noqa: E402
from perseus.impl import smcheb  # noqa: E402
from perseus.impl.config import parse_cutmax, parse_norm, parse_softmax  # noqa: E402
from perseus.impl.poly import (  # noqa: E402
    NumpyOps, eval_chebyshev, inv_sqrt_newton_d2, inv_sqrt_newton_scaled, pow_odd,
)

# The runtime's defaults for the shipped n32 plans (examples/gpt2/env.py ENV, examples/bert/run_bert.py ARM):
# the Chebyshev LayerNorm seed and the SM_CHEB_GS softmax reciprocal.  The reference mirrors read these env vars.
os.environ.setdefault("LN_CHEB", "1")
os.environ.setdefault("SM_CHEB_GS", "1")
os.environ.setdefault("SM_GS_FIRST", "1")

TOOL_VERSION = "medveil-vitgpt2-calibration/v1"


# ── small helpers ────────────────────────────────────────────────────────────────────────────────────────────────────
def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_json(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _jsonable(o):
    """numpy / torch scalars and arrays -> plain JSON types (lists / floats / ints)."""
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, Path):
        return str(o)
    if isinstance(o, float):
        return None if (math.isnan(o) or math.isinf(o)) else o
    return o


def _round(o, sig=6):
    """Round floats for the committed stats JSON (configs are written unrounded)."""
    if isinstance(o, dict):
        return {k: _round(v, sig) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_round(v, sig) for v in o]
    if isinstance(o, float):
        if math.isnan(o) or math.isinf(o):
            return None
        if o == 0.0:
            return 0.0
        return float(f"{o:.{sig}g}")
    return o


def _q(x, qs=(0.0, 1e-4, 0.01, 0.5, 0.99, 0.9999, 1.0)):
    x = np.asarray(x, dtype=np.float64).ravel()
    out = {}
    for q in qs:
        key = f"q{int(round(q * 10000)):04d}"
        out[key] = float(np.quantile(x, q))
    return out


def _kl(p, q):
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    p = p / p.sum()
    q = np.maximum(q, 0.0)
    q = q / q.sum()
    return float(np.sum(p * (np.log(np.maximum(p, 1e-300)) - np.log(np.maximum(q, 1e-300)))))


# ── frozen split loading ─────────────────────────────────────────────────────────────────────────────────────────────
def manifest_path(path=None) -> Path:
    return Path(path or os.environ.get("VITGPT2_MANIFEST") or f"{WORK_DEFAULT}/datasets/vitgpt2/manifest.json")


def load_manifest(path=None) -> dict:
    p = manifest_path(path)
    with open(p, "r", encoding="utf-8") as f:
        m = json.load(f)
    if "splits" not in m or "images" not in m:
        raise ValueError(f"not a MedVeil-I2T image manifest: {p}")
    return m


def load_split(split: str, manifest=None, data_root=None, manifest_path=None, limit=None, verify=True):
    """[(id, path, sha256_bytes)] in frozen manifest order."""
    if manifest is None:
        manifest = load_manifest(manifest_path)
    root = Path(data_root or os.environ.get("VITGPT2_DATA_ROOT") or f"{WORK_DEFAULT}/datasets/vitgpt2")
    by_id = {r["id"]: r for r in manifest["images"]}
    ids = list(manifest["splits"][split])
    if limit is not None:
        ids = ids[: int(limit)]
    out = []
    for iid in ids:
        rec = by_id[iid]
        p = root / rec["path"]
        if not p.exists():
            raise FileNotFoundError(f"{split}: {iid} missing at {p}")
        digest = sha256_file(p) if verify else None
        if verify and rec.get("sha256") and digest != rec["sha256"]:
            raise ValueError(f"{split}: {iid} sha256 mismatch ({digest} != {rec['sha256']})")
        out.append((iid, str(p), rec.get("sha256") or digest))
    return out


def split_provenance(manifest, splits=("calibration", "validation")):
    """Sanitized provenance of the frozen split: manifest sha, ids, per-image sha256."""
    by_id = {r["id"]: r for r in manifest["images"]}
    out = {"schema": manifest.get("schema"), "frozen_at": manifest.get("frozen_at"),
           "manifest_sha256": sha256_json(manifest)}
    for sp in splits:
        ids = list(manifest["splits"][sp])
        recs = [by_id[i] for i in ids]
        out[sp] = {"count": len(ids), "ids": ids,
                   "ids_sha256": sha256_json([{"id": r["id"], "sha256": r.get("sha256")} for r in recs]),
                   "image_sha256": {r["id"]: r.get("sha256") for r in recs}}
    return out


def load_dir_split(directory, limit=None):
    """Fallback for bring-up on a directory of images (no manifest): sorted *.jpg/*.png."""
    files = []
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
        files += glob.glob(os.path.join(str(directory), ext))
    files = sorted(files)
    if limit is not None:
        files = files[: int(limit)]
    if not files:
        raise FileNotFoundError(f"no images in {directory}")
    return [(Path(f).stem, f, sha256_file(f)) for f in files]


# ── HuggingFace float64 taps ─────────────────────────────────────────────────────────────────────────────────────────
def load_hf_model(model_dir=None):
    """The official model in float64 with eager attention (the softmax tap needs eager)."""
    import torch
    from transformers import VisionEncoderDecoderModel
    torch.set_num_threads(max(1, int(os.environ.get("OMP_NUM_THREADS", "8"))))
    path = str(model_dir or W.model_dir())
    m = VisionEncoderDecoderModel.from_pretrained(path, local_files_only=True, attn_implementation="eager")
    m = m.double().eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def encoder_site_modules(model):
    """Runtime-named encoder modules: norms, attention modules (the softmax tap's stack), GELU-input modules."""
    enc = model.encoder
    layers = getattr(enc, "layers", None)
    if layers is None:                                    # transformers 4.x: enc.encoder.layer
        inner = getattr(enc, "encoder", None)
        layers = getattr(inner, "layers", None) or getattr(inner, "layer", None)
    if layers is None:
        raise RuntimeError(f"cannot resolve ViT layers on {type(enc).__name__}")
    ln_f = getattr(enc, "layernorm", None) or getattr(getattr(enc, "encoder", None), "layernorm", None)
    norms, attn, gelu_in = {"transformer.ln_f": ln_f}, {}, {}
    for b, layer in enumerate(layers):
        norms[f"transformer.h.{b}.ln_1"] = layer.layernorm_before
        norms[f"transformer.h.{b}.ln_2"] = layer.layernorm_after
        attn[f"transformer.h.{b}.attn"] = layer.attention        # ViTAttention (v5) / v4: contains the softmax
        mlp = getattr(layer, "mlp", None)
        if mlp is not None and hasattr(mlp, "fc1"):              # transformers >= 5
            gelu_in[f"transformer.h.{b}.mlp.act"] = mlp.fc1
        else:                                                    # transformers 4.x: intermediate.dense
            gelu_in[f"transformer.h.{b}.mlp.act"] = layer.intermediate.dense
    return {"norms": norms, "attn": attn, "gelu_in": gelu_in}


def decoder_site_modules(model):
    """Runtime-named decoder modules: norms (ln_1, ln_2, ln_x, ln_f), attn/crossattention, GELU-input c_fc."""
    tr = model.decoder.transformer
    norms = {"transformer.ln_f": tr.ln_f}
    attn, xattn, gelu_in = {}, {}, {}
    for b, blk in enumerate(tr.h):
        norms[f"transformer.h.{b}.ln_1"] = blk.ln_1
        norms[f"transformer.h.{b}.ln_2"] = blk.ln_2
        norms[f"transformer.h.{b}.ln_x"] = blk.ln_cross_attn
        attn[f"transformer.h.{b}.attn"] = blk.attn
        xattn[f"transformer.h.{b}.xattn"] = blk.crossattention
        gelu_in[f"transformer.h.{b}.mlp.act"] = blk.mlp.c_fc
    return {"norms": norms, "attn": attn, "xattn": xattn, "gelu_in": gelu_in}


class SoftmaxCollector:
    """Capture pre-softmax scores of the tapped attention modules (patched ``torch.nn.functional.softmax``).

    ``modes[site]``: "bi" (bidirectional encoder rows, every key valid), "causal" (decoder self-attention,
    rows [B H Tq T] with query position = row % Tq) or "cross" (decoder cross-attention, every key valid).
    """

    def __init__(self, modes):
        self.modes = dict(modes)
        self._stack = []
        self._orig = None
        self.rows = {s: [] for s in modes}
        self.row_q = {s: [] for s in modes}
        self.T = {}
        self.Tq = {}

    def _patch(self):
        if self._orig is not None:
            return
        import torch
        self._orig = torch.nn.functional.softmax
        orig = self._orig

        def tapped(input, *args, **kwargs):
            if self._stack and input.dim() >= 2:
                dim = kwargs.get("dim", args[0] if args else None)
                if dim in (-1, input.dim() - 1):
                    self._record(self._stack[-1], input)
            return orig(input, *args, **kwargs)

        torch.nn.functional.softmax = tapped

    def _restore(self):
        if self._orig is not None:
            import torch
            torch.nn.functional.softmax = self._orig
            self._orig = None

    def attach(self, site, module):
        self._patch()

        def push(mod, args, kwargs):
            self._stack.append(site)

        def pop(mod, args, kwargs, output):
            if self._stack and self._stack[-1] == site:
                self._stack.pop()

        return [module.register_forward_pre_hook(push, with_kwargs=True),
                module.register_forward_hook(pop, with_kwargs=True)]

    def _record(self, site, x):
        T = int(x.shape[-1])
        Tq = int(x.shape[-2])
        mode = self.modes[site]
        rows = x.detach().cpu().numpy().reshape(-1, T).astype(np.float64)
        if mode == "causal":
            rq = np.tile(np.arange(Tq, dtype=np.int32), rows.shape[0] // Tq)
        else:                                             # "bi" / "cross": all keys valid (fit_softmax sees row_q < 0)
            rq = np.full(rows.shape[0], -1, dtype=np.int32)
        self.rows[site].append(rows)
        self.row_q[site].append(rq)
        self.T[site] = T
        self.Tq[site] = Tq

    def finalize(self):
        self._restore()
        out = {}
        for site in self.modes:
            if not self.rows[site]:
                continue
            out[site] = {"rows": self.rows[site], "row_q": self.row_q[site],
                         "T": self.T[site], "Tq": self.Tq.get(site, self.T[site])}
            self.rows[site] = []
            self.row_q[site] = []
        return out


class ResidualCollector:
    """Massive-activation / range statistics at the LayerNorm inputs (the residual stream).

    Hooks the norm modules' inputs (float64): per-channel max |x| with its position/image, per-position variance
    profile, top-variance tokens, and quantiles of the per-token variance.  These are aggregated statistics only.
    """

    def __init__(self, sites, T, dim, seed=0):
        self.T, self.dim = int(T), int(dim)
        self._img = 0
        self._rng = np.random.default_rng(seed)
        self.data = {
            s: {"ch_max": np.zeros(self.dim), "ch_pos": np.full(self.dim, -1, np.int32),
                "ch_img": np.full(self.dim, -1, np.int32), "var": [], "pos_max": np.zeros(self.T),
                "pos_var_max": np.zeros(self.T), "pos_var_sum": np.zeros(self.T), "n": 0,
                "cx": 0.0, "max_abs": 0.0, "top": []}
            for s in sites
        }

    def set_image(self, i):
        self._img = int(i)

    def attach(self, site, module):
        def hook(mod, inp, out, site=site):
            import torch
            x = inp[0]
            if not torch.is_tensor(x):
                return
            x = x.detach().to(torch.float64).cpu().numpy()
            x = x.reshape(-1, self.T, self.dim)
            d = self.data[site]
            for row in x:                                   # usually batch 1; a loop keeps it general
                cen = row - row.mean(axis=1, keepdims=True)
                absx = np.abs(row)
                ch = absx.max(axis=0)
                upd = ch > d["ch_max"]
                if upd.any():
                    arg = absx.argmax(axis=0)
                    d["ch_max"][upd] = ch[upd]
                    d["ch_pos"][upd] = arg[upd]
                    d["ch_img"][upd] = self._img
                var = (cen * cen).mean(axis=1)
                d["var"].append(var)
                pm = absx.max(axis=1)
                d["pos_max"] = np.maximum(d["pos_max"], pm)
                d["pos_var_max"] = np.maximum(d["pos_var_max"], var)
                d["pos_var_sum"] += var
                d["n"] += 1
                d["cx"] = max(d["cx"], float(np.abs(cen).max()))
                d["max_abs"] = max(d["max_abs"], float(absx.max()))
                for j in np.argsort(var)[-3:]:
                    d["top"].append((float(var[j]), int(j), self._img, float(pm[j])))
            return None

        return [module.register_forward_hook(hook)]

    def finalize(self, top_k=8, thresholds=(50.0, 100.0, 500.0, 1000.0)):
        out = {}
        for site, d in self.data.items():
            var = np.concatenate(d["var"]) if d["var"] else np.zeros(0)
            ch = d["ch_max"]
            order = np.argsort(ch)[::-1]
            big = {}
            for th in thresholds:
                sel = order[ch[order] > th]
                big[str(float(th))] = {"count": int(len(sel)),
                                       "channels": [int(c) for c in sel[:64]],
                                       "max_abs": float(ch[sel].max()) if len(sel) else 0.0}
            top_ch = [{"channel": int(c), "max_abs": float(ch[c]), "pos": int(d["ch_pos"][c]),
                       "img": int(d["ch_img"][c])} for c in order[:top_k] if ch[c] > 0]
            tops = sorted(d["top"], reverse=True)[:top_k]
            out[site] = {
                "n_tokens": int(d["n"] * self.T),
                "cx": float(d["cx"]), "max_abs": float(d["max_abs"]),
                "var_quantiles": _q(var) if var.size else {},
                "per_position": {
                    "var_max": [float(v) for v in d["pos_var_max"]],
                    "var_mean": [float(v) for v in (d["pos_var_sum"] / max(d["n"], 1))],
                    "abs_max": [float(v) for v in d["pos_max"]],
                },
                "channels_over": big,
                "top_channels": top_ch,
                "top_tokens": [{"var": t[0], "pos": t[1], "img": t[2], "abs_max": t[3]} for t in tops],
                "full": {"per_channel_max": ch, "per_channel_pos": d["ch_pos"], "per_channel_img": d["ch_img"],
                         "var": var},
            }
        return out


class GeluCollector:
    """GELU inputs: forward output of the MLP's first linear (the runtime's up-projection output).

    Records exact max |u|, per-hidden-unit maxima (for range-split decisions), a uniform random value sample,
    and -- when ``xmax`` (the fitted series domain) is given -- the exact out-of-band count of the validation pass.
    """

    def __init__(self, sites, units=3072, sample_per_image=2048, seed=0, xmax=None):
        self.units = int(units)
        self.sample_per_image = int(sample_per_image)
        self._rng = np.random.default_rng(seed)
        self._img = 0
        self.xmax = dict(xmax or {})
        self.data = {s: {"max_abs": 0.0, "unit_max": np.zeros(self.units), "sample": [],
                         "argmax_pos": -1, "argmax_img": -1, "total": 0, "oob": 0} for s in sites}

    def set_image(self, i):
        self._img = int(i)

    def attach(self, site, module):
        def hook(mod, inp, out, site=site):
            import torch
            if not torch.is_tensor(out):
                return
            u = out.detach().to(torch.float64).cpu().numpy().reshape(-1, self.units)
            absu = np.abs(u)
            d = self.data[site]
            flat = int(np.argmax(absu))
            m = float(absu.reshape(-1)[flat])
            if m > d["max_abs"]:
                d["max_abs"] = m
                d["argmax_pos"] = flat // self.units
                d["argmax_img"] = self._img
            np.maximum(d["unit_max"], absu.max(axis=0), out=d["unit_max"])
            flat_u = u.reshape(-1)
            n = flat_u.size
            k = min(self.sample_per_image, n)
            idx = self._rng.choice(n, size=k, replace=False)
            d["sample"].append(flat_u[idx])
            d["total"] += n
            xm = self.xmax.get(site)
            if xm:
                d["oob"] += int((absu > float(xm)).sum())
            return None

        return [module.register_forward_hook(hook)]

    def finalize(self):
        out = {}
        for site, d in self.data.items():
            out[site] = {"max_abs": d["max_abs"], "unit_max": d["unit_max"],
                         "sample": np.concatenate(d["sample"]),
                         "argmax_pos": int(d["argmax_pos"]), "argmax_img": int(d["argmax_img"]),
                         "total": int(d["total"]), "oob": int(d["oob"])}
        return out


# ── collection passes ─────────────────────────────────────────────────────────────────────────────────────────────────
def collect_encoder(model, store, paths, *, xmax=None, sample_seed=0, sample_per_image=2048):
    """One pass over images through the HF ViT encoder; returns norms, residual, gelu, scores and FP64 refs."""
    import torch
    mods = encoder_site_modules(model)
    ncol = _NormCollector(SimpleNamespace(pos_q_lo=0.0, pos_q_hi=1.0))
    res = ResidualCollector(mods["norms"].keys(), T=T_ENC, dim=W.DIM, seed=sample_seed)
    gel = GeluCollector(ENC_GELU_SITES, units=3072, sample_per_image=sample_per_image, seed=sample_seed, xmax=xmax)
    sm = SoftmaxCollector({s: "bi" for s in ENC_ATTN_SITES})
    handles = []
    for site, mod in mods["norms"].items():
        handles += ncol.attach(site, mod)
        handles += res.attach(site, mod)
    for site, mod in mods["gelu_in"].items():
        handles += gel.attach(site, mod)
    for site, mod in mods["attn"].items():
        handles += sm.attach(site, mod)
    enc_refs, diffs = [], []
    try:
        with torch.no_grad():
            for i, p in enumerate(paths):
                px = W.preprocess_image(p)
                x = torch.tensor(px[None], dtype=torch.float64)
                hf_out = model.encoder(pixel_values=x).last_hidden_state[0].numpy()
                _, ref = W.encoder_ref(store, W.patch_rows(px))
                enc_refs.append(ref)
                d = hf_out - ref
                diffs.append({"max_abs": float(np.abs(d).max()),
                              "rel_l2": float(np.linalg.norm(d) / np.linalg.norm(ref))})
                res.set_image(i)
                gel.set_image(i)
    finally:
        for h in handles:
            h.remove()
    return {"paths": [str(p) for p in paths], "norms": ncol.finalize(),
            "residual": res.finalize(), "gelu": gel.finalize(), "scores": sm.finalize(),
            "enc_refs": enc_refs, "hf_vs_fp64": diffs}


def collect_decoder(model, store, paths, enc_refs, tokens_list, *, xmax=None, sample_seed=0,
                    sample_per_image=2048, record_fp64_ref=False, ref_limit=2):
    """One teacher-forced pass over the decoder prefixes; returns norms, residual, gelu, scores and logits.

    ``record_fp64_ref`` compares the HF logits with ``weights.decoder_ref`` on the first ``ref_limit`` images only:
    the decoder's HF-vs-FP64 agreement is already ~1e-13 and a full recompute would be O(T^2) per image.
    """
    import torch
    mods = decoder_site_modules(model)
    T = len(tokens_list[0])
    if any(len(t) != T for t in tokens_list):
        raise ValueError("ragged teacher-forced prefixes")
    ncol = _NormCollector(SimpleNamespace(pos_q_lo=0.0, pos_q_hi=1.0))
    res = ResidualCollector(mods["norms"].keys(), T=T, dim=W.DIM, seed=sample_seed)
    gel = GeluCollector(DEC_GELU_SITES, units=3072, sample_per_image=sample_per_image, seed=sample_seed, xmax=xmax)
    modes = {**{s: "causal" for s in DEC_ATTN_SITES}, **{s: "cross" for s in DEC_XATTN_SITES}}
    sm = SoftmaxCollector(modes)
    handles = []
    for site, mod in mods["norms"].items():
        handles += ncol.attach(site, mod)
        handles += res.attach(site, mod)
    for site, mod in mods["gelu_in"].items():
        handles += gel.attach(site, mod)
    for site, mod in mods["attn"].items():
        handles += sm.attach(site, mod)
    for site, mod in mods["xattn"].items():
        handles += sm.attach(site, mod)
    logits, diffs = [], []
    try:
        with torch.no_grad():
            for i, (p, enc_ref, toks) in enumerate(zip(paths, enc_refs, tokens_list)):
                ids = torch.tensor([list(map(int, toks))], dtype=torch.long)
                enc_t = torch.tensor(enc_ref[None], dtype=torch.float64)
                out = model.decoder(input_ids=ids, encoder_hidden_states=enc_t,
                                    attention_mask=torch.ones_like(ids))
                lg = out.logits[0].numpy().astype(np.float64)
                logits.append(lg)
                if record_fp64_ref and i < ref_limit:
                    ref = W.decoder_ref(store, enc_ref, list(map(int, toks)))
                    d = lg - ref
                    diffs.append({"max_abs": float(np.abs(d).max()),
                                  "rel_l2": float(np.linalg.norm(d) / np.linalg.norm(ref))})
                res.set_image(i)
                gel.set_image(i)
    finally:
        for h in handles:
            h.remove()
    return {"paths": [str(p) for p in paths], "norms": ncol.finalize(),
            "residual": res.finalize(), "gelu": gel.finalize(), "scores": sm.finalize(),
            "logits": logits, "hf_vs_fp64": diffs}


# ── greedy prefixes ───────────────────────────────────────────────────────────────────────────────────────────────────
def _ln_row(x, g, b, eps):
    mu = x.mean(-1, keepdims=True)
    return (x - mu) / np.sqrt(((x - mu) ** 2).mean(-1, keepdims=True) + eps) * g + b


def fast_greedy(store, enc_out, max_new=W.MAX_NEW):
    """Incremental FP64 greedy (K/V caches, one forward per step), equal to ``weights.greedy(stop_at_eos=False)``.

    ``weights.greedy`` recomputes the full prefix at every step (O(T^2) forwards); the calibration only needs the
    same token sequence, and this is the same arithmetic with the causal cache: the self-attention key set at step
    ``pos`` is keys 0..pos, the cross-attention keys are the 197 encoder K/V.  The CLI cross-checks it against
    ``weights.greedy`` on ``--greedy-check-n`` images of each split (and the HF decoder's greedy on the same ones).
    """
    t = store.tensor
    wte, wpe = t("transformer.wte.weight"), t("transformer.wpe.weight")
    cross = W.cross_kv(store, enc_out)
    Ks = [[] for _ in range(W.N_LAYERS)]
    Vs = [[] for _ in range(W.N_LAYERS)]
    toks, out = [int(W.BOS)], []
    for pos in range(max_new):
        x = (wte[toks[-1]] + wpe[pos])[None, :]
        for b in range(W.N_LAYERS):
            nm, p = W._block_names(b), f"transformer.h.{b}."
            h = _ln_row(x, t(nm["ln1_w"]), t(nm["ln1_b"]), W.DEC_LN_EPS)
            q, k, v = np.split(h @ t(nm["qkv_w"]).T + t(nm["qkv_b"]), 3, axis=-1)
            Ks[b].append(k[0])
            Vs[b].append(v[0])
            K, V = np.stack(Ks[b], 0), np.stack(Vs[b], 0)
            o = np.zeros_like(q)
            for hh in range(W.HEADS):
                sl = slice(hh * W.HEAD_DIM, (hh + 1) * W.HEAD_DIM)
                s = q[:, sl] @ K[:, sl].T / math.sqrt(W.HEAD_DIM)
                pr = np.exp(s - s.max(1, keepdims=True))
                pr /= pr.sum(1, keepdims=True)
                o[:, sl] = pr @ V[:, sl]
            x = x + o @ t(nm["out_w"]).T + t(nm["out_b"])
            h = _ln_row(x, t(p + "ln_x.weight"), t(p + "ln_x.bias"), W.DEC_LN_EPS)
            q = h @ t(p + "xattn.q.weight").T + t(p + "xattn.q.bias")
            Kc, Vc = cross[b]
            o = np.zeros_like(q)
            for hh in range(W.HEADS):
                sl = slice(hh * W.HEAD_DIM, (hh + 1) * W.HEAD_DIM)
                s = q[:, sl] @ Kc[:, sl].T / math.sqrt(W.HEAD_DIM)
                pr = np.exp(s - s.max(1, keepdims=True))
                pr /= pr.sum(1, keepdims=True)
                o[:, sl] = pr @ Vc[:, sl]
            x = x + o @ t(p + "xattn.c_proj.weight").T + t(p + "xattn.c_proj.bias")
            h = _ln_row(x, t(nm["ln2_w"]), t(nm["ln2_b"]), W.DEC_LN_EPS)
            x = x + W.gelu_new(h @ t(nm["up_w"]).T + t(nm["up_b"])) @ t(nm["down_w"]).T + t(nm["down_b"])
        hf = _ln_row(x, t("transformer.ln_f.weight"), t("transformer.ln_f.bias"), W.DEC_LN_EPS)
        tok = int(np.argmax((hf @ wte.T)[0]))
        out.append(tok)
        toks.append(tok)
    return out


def greedy_tokens(store, enc_ref, max_new=W.MAX_NEW, reference=False):
    """Greedy sequence without EOS early stop: [BOS] + 16 generated tokens (incremental, or weights.greedy)."""
    if reference:
        out = W.greedy(store, enc_ref, max_new=max_new, stop_at_eos=False)
    else:
        out = fast_greedy(store, enc_ref, max_new=max_new)
    return [int(W.BOS)] + [int(t) for t in out]


def hf_greedy_tokens(model, enc_ref, max_new=W.MAX_NEW):
    """Greedy on the HF float64 decoder (a cross-check of the FP64 token sequence)."""
    import torch
    toks = [int(W.BOS)]
    enc_t = torch.tensor(enc_ref[None], dtype=torch.float64)
    with torch.no_grad():
        for _ in range(max_new):
            ids = torch.tensor([toks], dtype=torch.long)
            lg = model.decoder(input_ids=ids, encoder_hidden_states=enc_t,
                               attention_mask=torch.ones_like(ids)).logits[0, -1].numpy()
            toks.append(int(np.argmax(lg)))
    return toks


# ── LayerNorm fitting ────────────────────────────────────────────────────────────────────────────────────────────────
def fit_norm_configs(collected, knob_dict, flat=False, bounds_override=None, only=None):
    """Perseus norm fit (Remez + Goldschmidt numbers) per site; ``flat`` drops per-position centring."""
    knobs = SimpleNamespace(**knob_dict)
    out, info = {}, {}
    for name in sorted(collected):
        if only is not None and name not in only:
            continue
        d = collected[name]
        pos = None if flat else d.pos
        max_vs, min_vs = _site_var_bounds(name, knobs)
        if not math.isfinite(max_vs):
            # the calibration's non-absolute branch: fit band from the observed z range (ln_f; optional floor)
            mode = "data-driven (floor)" if min_vs > 0.0 else "data-driven"
        else:
            mode = "absolute"
        if bounds_override and name in bounds_override:
            max_vs, min_vs = bounds_override[name]
            mode = "data-driven (override)"
        cfg = fit_norm(d.var, d.kind, d.eps, d.cx, pos, knobs, max_vs, min_vs)
        if flat:
            cfg.pop("center_scale_sq", None)
        out[name] = cfg
        info[name] = {"fit_mode": mode, "bounds": [float(max_vs), float(min_vs)]}
    return out, info


def norm_z(collected, cfgs, T):
    """Per-token ``z = c_eff_sq(pos) * (var + eps)`` in the runtime's convention (``_NormData.var`` includes eps)."""
    out = {}
    for site, d in collected.items():
        cfg = parse_norm(cfgs[site])
        var = d.var.numpy().astype(np.float64)
        if var.size % T:
            raise ValueError(f"{site}: {var.size} tokens for T={T}")
        pos = np.arange(var.size) % T
        c2 = np.array([cfg.c_eff_sq(int(p)) for p in range(T)], dtype=np.float64)
        out[site] = c2[pos] * var
    return out


def _cheb_depth(deg, nr):
    """refit_norm_cheb.depth: affine + T_deg + coefficient, two levels per Newton iteration."""
    return 2 + math.ceil(math.log2(deg)) + 2 * nr if deg > 1 else 2 + 2 * nr


def fit_site_fast(lo, hi, scale, target, max_deg=255, max_nr=8, reweight=8, max_nodes=400):
    """``scripts/utils/refit_norm_cheb.fit_site``'s seed fit, searched by depth instead of scanning every degree.

    Same construction as the upstream helper (weighted Chebyshev least squares on Chebyshev nodes, reweighted toward
    minimax relative error, then ``inv_sqrt_newton_d2`` on a 4001-point log grid; the candidate with the smallest
    ``(depth, deg + 3 nr)`` wins).  Upstream scans every degree 2..max_deg and costs 12-50 s per site; here, for each
    Newton count the smallest degree meeting the target is bracketed by a binary search over the (monotone) band,
    and Newton counts whose minimum possible depth cannot beat the incumbent are skipped.  The returned seed's error
    is always verified against ``target``.  Cross-checked against the upstream helper in tests/test_calibration.py.
    """
    ops = NumpyOps()
    grid = np.geomspace(lo, hi, 4001)
    exact = scale / np.sqrt(grid)
    cache = {}

    def seed(deg):
        if deg not in cache:
            n = int(min(max_nodes, max(140, 1.8 * deg + 24)))
            t = np.cos(np.pi * (np.arange(n) + 0.5) / n)
            xs = (t + 1.0) / 2.0 * (hi - lo) + lo
            f = scale / np.sqrt(xs)
            w = 1.0 / f
            c = np.polynomial.chebyshev.chebfit(t, f, deg, w=w)
            for _ in range(reweight):
                r = np.abs(np.polynomial.chebyshev.chebval(t, c) / f - 1.0)
                c = np.polynomial.chebyshev.chebfit(t, f, deg, w=w * (r / r.max() + 0.05))
            cache[deg] = c
        return cache[deg]

    def err(deg, nr):
        c = seed(deg)
        y = inv_sqrt_newton_d2(ops, grid, eval_chebyshev(ops, grid, c, lo, hi), nr, 1.0 / (scale * scale))
        return float(np.max(np.abs(y / exact - 1.0)))

    best = None
    for nr in range(0, max_nr + 1):
        if best is not None and 3 + 2 * nr > best[0][0]:
            break                                     # cannot beat or tie the incumbent's depth
        if err(max_deg, nr) > target:
            continue
        if err(2, nr) <= target:
            d = 2
        else:
            lo_d, hi_d = 2, max_deg
            while lo_d + 1 < hi_d:
                mid = (lo_d + hi_d) // 2
                if err(mid, nr) <= target:
                    hi_d = mid
                else:
                    lo_d = mid
            d = hi_d
        e = err(d, nr)
        if e > target:
            continue
        key = (_cheb_depth(d, nr), d + 3 * nr)
        if best is None or key < best[0]:
            best = (key, d, nr, seed(d), e)
    if best is None:
        raise RuntimeError(f"no chain up to degree {max_deg} + NR{max_nr} meets {target} on [{lo:.3g}, {hi:.3g}]")
    return best


def fit_norm_cheb_seeds(cfgs, z_cal, z_val, safety=LN_SAFETY, target_err=LN_TARGET_ERR,
                        degs=LN_DEGS, max_nr=LN_MAX_NR, use_upstream=False):
    """``examples/vit/refit_norm.fit_sites``' Chebyshev seed + Newton fit, per site (fast depth-ordered search)."""
    ops = NumpyOps()
    stats = {}
    upstream = None
    if use_upstream:
        from perseus.examples.vit.refit_norm import _fit_module
        upstream = _fit_module()
    for site in sorted(cfgs):
        cj = cfgs[site]
        cfg = parse_norm(cj)
        lo, hi = float(z_cal[site].min()) / safety, float(z_cal[site].max()) * safety
        pick = None
        for md in degs:
            try:
                if upstream is not None:
                    best = upstream.fit_site(lo, hi, cfg.inv_out_scale, target_err, md, max_nr)
                else:
                    best = fit_site_fast(lo, hi, cfg.inv_out_scale, target_err, md, max_nr)
                (depth, _), deg, nr, coeff, err = best
                pick = (int(depth), int(deg), int(nr), coeff, float(err))
                break
            except RuntimeError:
                continue
        if pick is None:
            raise RuntimeError(f"{site}: no Chebyshev seed within deg {degs} + NR{max_nr} meets {target_err} "
                               f"on [{lo:.3g}, {hi:.3g}]")
        depth, deg, nr, coeff, err = pick
        cj.update(cheb_coeffs=[float(v) for v in coeff], cheb_lo=lo, cheb_hi=hi, cheb_nr_iters=nr)
        h = np.asarray(z_val[site], dtype=np.float64)
        y = inv_sqrt_newton_d2(ops, h, eval_chebyshev(ops, h, coeff, lo, hi), nr, 1.0 / (cfg.inv_out_scale ** 2))
        rel = np.abs(y * np.sqrt(h) / cfg.inv_out_scale - 1.0)
        oob = (h < lo) | (h > hi)
        stats[site] = {
            "deg": deg, "nr": nr, "depth": depth, "fit_err": err,
            "z_calib": [float(z_cal[site].min()), float(z_cal[site].max())],
            "cheb_band": [lo, hi],
            "check_z": [float(h.min()), float(h.max())],
            "check_max_rel_err": float(rel.max()), "check_mean_rel_err": float(rel.mean()),
            "check_p99_rel_err": float(np.quantile(rel, 0.99)),
            "check_oob": int(oob.sum()), "check_n": int(h.size),
            "check_oob_ratio": float(oob.mean()),
        }
    return stats


def validate_norms(cfgs, collected, T):
    """Held-out LayerNorm error: the inverse-sqrt relative error on ``z`` and the out-of-band count."""
    ops = NumpyOps()
    out = {}
    for site in sorted(cfgs):
        cfg = parse_norm(cfgs[site])
        var = collected[site].var.numpy().astype(np.float64)
        pos = np.arange(var.size) % T
        c2 = np.array([cfg.c_eff_sq(int(p)) for p in range(T)], dtype=np.float64)
        z = c2[pos] * var
        seed = eval_chebyshev(ops, z, cfg.cheb_coeffs, cfg.cheb_lo, cfg.cheb_hi)
        y = inv_sqrt_newton_d2(ops, z, seed, cfg.cheb_nr_iters, 1.0 / (cfg.inv_out_scale ** 2))
        exact = cfg.inv_out_scale / np.sqrt(z)
        rel = np.abs(y / exact - 1.0)
        oob = (z < cfg.cheb_lo) | (z > cfg.cheb_hi)
        out[site] = {"n": int(z.size), "z_min": float(z.min()), "z_max": float(z.max()),
                     "oob": int(oob.sum()), "oob_ratio": float(oob.mean()),
                     "max_rel_err": float(rel.max()), "mean_rel_err": float(rel.mean()),
                     "p99_rel_err": float(np.quantile(rel, 0.99))}
    return out


# ── softmax fitting ───────────────────────────────────────────────────────────────────────────────────────────────────
def _valid_mask(rows, rq, T):
    if (rq < 0).all():
        return np.ones(rows.shape, dtype=bool)
    return np.arange(T, dtype=np.int64)[None, :] <= rq[:, None]


def _score_stats(rows, rq, T, Tq, n_quant=1_000_000, seed=0):
    """Valid-score ranges/quantiles and per-head ranges for one attention site."""
    valid = _valid_mask(rows, rq, T)
    vals = rows[valid]
    rng = np.random.default_rng(seed)
    qv = vals if vals.size <= n_quant else vals[rng.choice(vals.size, size=n_quant, replace=False)]
    H = rows.shape[0] // Tq if Tq else 0
    head = {}
    if H and H * Tq == rows.shape[0]:
        v3 = valid.reshape(H, Tq, T)
        r3 = rows.reshape(H, Tq, T)
        for h in range(H):
            vh = r3[h][v3[h]]
            if vh.size:
                head[str(h)] = {"min": float(vh.min()), "max": float(vh.max()),
                                "abs_max": float(np.abs(vh).max())}
    return {"min": float(vals.min()), "max": float(vals.max()),
            "abs_max": float(np.abs(vals).max()),
            "quantiles": _q(qv), "per_head": head, "n_valid": int(vals.size)}


def fit_softmax_section(scores, knob_dict, tgt_last, kcs, exp_mask_fold=None, seed=0, robust=False):
    """fit_softmax per site (calibration rows), then smcheb.design for the reciprocal counts.

    ``robust`` (decoder self-attention): the round-0 reciprocal seed is data-independent and covers the whole
    theoretical denominator range.  Round 0 sees ``S_mean = mean_k exp((s_k - mid) / delta2)`` with every score in
    the clip, i.e. ``S_mean`` in ``[e^{-M/(2 delta2)}, e^{M/(2 delta2)}]`` (M = clip width, delta2 = 2^refinement_iters).
    Perseus' data-quantile seed band (``fit_softmax``: 1st..100th percentile x d_safety) can be left by a
    small-key-count row whose scores are all low or high (measured on the validation split: decoder h.1.attn at
    delta2=2 had 8/1632 rows below its band, one with a 0.394 probability overshoot).  Here delta2 is chosen so
    that the theoretical range ratio is <= 16 (delta2 = next_pow2(M / (2 ln 16)), delta1 = next_pow2(M/(2.5 delta2))),
    the seed is the minimax seed of that whole band (``smcheb.cheb_seed``), and the reciprocal counts come from
    ``smcheb.design``; the round-0 seed is then valid for every in-clip row.  Costs only +1..2 levels per site.
    """
    knobs = SimpleNamespace(**knob_dict)
    out, stats = {}, {}
    for site in sorted(scores):
        d = scores[site]
        T, Tq = d["T"], d["Tq"]
        rows = np.concatenate(d["rows"], axis=0)
        rq = np.concatenate(d["row_q"], axis=0)
        st = _score_stats(rows, rq, T, Tq, seed=seed)
        import torch
        rows_t, rq_t = torch.from_numpy(rows), torch.from_numpy(rq).long()
        extra = {}
        if robust:
            sec0 = fit_softmax(rows_t, rq_t, T, knobs)
            M = float(sec0["clip_hi"] - sec0["clip_lo"])
            delta2 = 1 << max(1, int(math.ceil(math.log2(max(2.0, M / (2.0 * math.log(16.0)))))))
            delta1 = 1 << max(0, int(math.ceil(math.log2(max(1.0, M / (2.5 * delta2))))))
            kn2 = SimpleNamespace(**{**knob_dict, "delta1_min": delta1, "delta1_max": delta1,
                                      "delta2_min": delta2, "delta2_max": delta2})
            sec = fit_softmax(rows_t, rq_t, T, kn2)
            lo_b, hi_b = math.exp(-M / (2.0 * delta2)), math.exp(M / (2.0 * delta2))
            a, b = smcheb.cheb_seed(lo_b, hi_b)
            sec["init_alpha"], sec["init_beta"] = float(a), float(b)
            sec["robust_seed"] = {"M": M, "delta1": int(delta1), "delta2": int(delta2),
                                  "band": [float(lo_b), float(hi_b)], "seed": [float(a), float(b)]}
            extra["robust"] = sec["robust_seed"]
        else:
            sec = fit_softmax(rows_t, rq_t, T, knobs)
        ks, tg = smcheb.design(sec["init_alpha"], sec["init_beta"], sec["refinement_iters"], tgt_last, kcs)
        sec["recip_iters_cheb"] = [int(k) for k in ks]
        sec["recip_targets"] = [float(t) for t in tg]
        if exp_mask_fold:
            sec["exp_mask_fold"] = int(exp_mask_fold)
        out[site] = sec
        valid = _valid_mask(rows, rq, T)
        vals = rows[valid]
        oob = int(((vals < sec["clip_lo"]) | (vals > sec["clip_hi"])).sum())
        stats[site] = {
            "scores": st,
            "T": int(T), "keys": int(T if (rq < 0).all() else T),
            "n_rows": int(rows.shape[0]),
            "fit": {
                "mid_x": float(sec["mid_x"]), "input_scale": float(sec["input_scale"]),
                "clip": [float(sec["clip_lo"]), float(sec["clip_hi"])],
                "n_squarings": int(sec["n_squarings"]), "refinement_iters": int(sec["refinement_iters"]),
                "delta0": float(sec["delta0"]), "delta1": int(sec["delta1"]), "delta2": int(sec["delta2"]),
                "exp_deg": len(sec["cheb_coeffs"]) - 1,
                "gs_iters_scaled": int(sec["gs_iters_scaled"]),
                "per_step_refine_iters": [int(x) for x in sec["per_step_refine_iters"]],
                "recip_iters_cheb": [int(k) for k in ks], "recip_targets": [float(t) for t in tg],
                "recip_levels": int(sum(ks)),
                "exp_mask_fold": int(sec.get("exp_mask_fold", 0)),
                "calib_oob": oob, "calib_oob_ratio": float(oob / max(vals.size, 1)),
                "kcs": [int(k) for k in kcs],
                **extra,
            },
        }
        print(f"[softmax] {site:26s} T={T:3d} rows={rows.shape[0]:6d} scores [{st['min']:.3g}, {st['max']:.3g}] "
              f"clip [{sec['clip_lo']:.3g}, {sec['clip_hi']:.3g}] delta {sec['delta1']}x{sec['delta2']} "
              f"GS {ks} = {sum(ks)}", flush=True)
    return out, stats


def validate_softmax(cfgs, scores, n_sample=128, seed=0):
    """Held-out: score out-of-band counts (all rows) and softmax_ref vs exact on sampled rows."""
    from perseus.examples.gpt2.ref import softmax_exact, softmax_ref
    out = {}
    rng = np.random.default_rng(seed)
    for site in sorted(cfgs):
        cfg = parse_softmax(cfgs[site])
        d = scores[site]
        T = d["T"]
        rows = np.concatenate(d["rows"], axis=0)
        rq = np.concatenate(d["row_q"], axis=0)
        valid = _valid_mask(rows, rq, T)
        vals = rows[valid]
        oob = (vals < cfg.clip_lo) | (vals > cfg.clip_hi)
        idx = rng.choice(rows.shape[0], size=min(n_sample, rows.shape[0]), replace=False)
        errs, kls, row_oob = [], [], []
        for i in idx:
            kc = T if rq[i] < 0 else int(rq[i]) + 1
            s = rows[i, :kc]
            ex = softmax_exact(s)
            ap = softmax_ref(s, cfg, kc)
            errs.append(float(np.abs(ap - ex).max()))
            kls.append(_kl(ex, ap))
            row_oob.append(bool(((s < cfg.clip_lo) | (s > cfg.clip_hi)).any()))
        errs = np.array(errs)
        kls = np.array(kls)
        inb = ~np.array(row_oob)
        out[site] = {
            "n_rows": int(rows.shape[0]),
            "score_min": float(vals.min()), "score_max": float(vals.max()),
            "oob": int(oob.sum()), "oob_ratio": float(oob.mean()),
            "n_sampled": int(len(idx)), "n_sampled_rows_oob": int(np.sum(row_oob)),
            "max_abs_prob_err": float(errs.max()),
            "max_abs_prob_err_inband": float(errs[inb].max()) if inb.any() else None,
            "mean_abs_prob_err": float(errs.mean()),
            "max_kl": float(kls.max()),
            "max_kl_inband": float(kls[inb].max()) if inb.any() else None,
            "mean_kl": float(kls.mean()),
        }
    return out


# ── GELU fitting ──────────────────────────────────────────────────────────────────────────────────────────────────────
def _gelu_erf(x):
    from scipy.special import erf
    return 0.5 * x * (1.0 + erf(x / math.sqrt(2.0)))


def _gelu_new(x):
    return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x ** 3)))


def _cheb_trim(c, eps=GELU_EPS):
    c = np.where(np.abs(c) <= eps * np.abs(c).max(), 0.0, c)
    n = len(c) - 1
    while n > 0 and c[n] == 0.0:
        n -= 1
    return c[: n + 1]


def _eval_gelu_cfg(x, sec):
    """Mirror of examples/gpt2/ref.gelu_ref for one site config (chebyshev or thor_composite)."""
    from numpy.polynomial import chebyshev as C
    x = np.asarray(x, dtype=np.float64)
    t = x / float(sec["xmax"])
    if sec["method"] == "chebyshev":
        coeffs = np.asarray(sec["cheb_coeffs"], dtype=np.float64)
        eps = sec.get("cheb_eps")
        if eps is None:
            eps = 1e-6
        coeffs = np.where(np.abs(coeffs) <= float(eps) * np.abs(coeffs).max(), 0.0, coeffs)
        a, b = float(sec["cheb_a"]), float(sec["cheb_b"])
        y = (2.0 * t - (a + b)) / (b - a)
        return float(sec["xmax"]) * C.chebval(y, coeffs)
    p1 = np.asarray(sec.get("thor_p1_cheb") or sec["thor_p1"], dtype=np.float64)
    p2 = np.asarray(sec.get("thor_p2_cheb") or sec["thor_p2"], dtype=np.float64)
    a1, b1 = float(sec.get("thor_p1_a", -1.0)), float(sec.get("thor_p1_b", 1.0))
    a2, b2 = float(sec.get("thor_p2_a", -1.0)), float(sec.get("thor_p2_b", 1.0))
    u = (2.0 * t - (a1 + b1)) / (b1 - a1)
    v = (2.0 * C.chebval(u, p1) - (a2 + b2)) / (b2 - a2)
    return x * (C.chebval(v, p2) + 0.5)


def _fit_cheb_series(target_fn, X, floor=GELU_FLOOR, degs=GELU_DEGS, eps=GELU_EPS):
    """Smallest degree in ``degs`` whose max |series - target| on [-X, X] is <= floor.

    GELU(x) - x/2 is even, so odd Chebyshev coefficients past T_1 vanish (c[3::2] = 0), for the erf and the
    tanh (gelu_new) GELU alike.  Returns ``(deg, coeffs, err, meets)``; when no degree meets the floor the top
    of the ladder is returned as a best effort with ``meets=False``.
    """
    from numpy.polynomial import chebyshev as C
    t = np.linspace(-1.0, 1.0, 400001)
    y = target_fn(X * t)
    last = None
    for deg in degs:
        c = C.chebinterpolate(lambda u: target_fn(X * u) / X, deg)
        c[3::2] = 0.0
        c = _cheb_trim(c, eps)
        e = float(np.abs(C.chebval(t, c) * X - y).max())
        last = (deg, c, e, e <= floor)
        if e <= floor:
            return last
    return last


def _gelu_entry(X, coeffs, note):
    return {"method": "chebyshev", "xmax": float(X), "cheb_coeffs": [float(v) for v in coeffs],
            "cheb_a": -1.0, "cheb_b": 1.0, "cheb_eps": GELU_EPS, "note": note}


def _gelu_note(target_name, deg, X, S, m, err, floor, meets):
    return (f"degree-{deg} Chebyshev of {target_name}(X t)/X on [-1,1], X = {GELU_XS:g} x max|u| {m:.4g} "
            f"(S = max|u|, raw_max_safety 1.0, range_margin 0.0); max abs err {err:.1e} on [-X, X] after the "
            f"runtime trim; target {floor:g}" + ("" if meets else " -- BEST EFFORT at the 191-degree cap: target NOT met"))


def fit_encoder_gelu(gelu_stats, *, degs=GELU_DEGS, floor=GELU_FLOOR, nch=1024):
    """Encoder GELU sites: exact erf GELU on [-X, X], X = 1.25 x observed max |input|, degree <= 191.

    Single Chebyshev series per site (the 191-degree cap is the lead's GELU budget decision).  A site whose
    capped best effort is still worse than GELU_SPLIT_ERR (5e-3) is range-split with Perseus' ``fit_split_gelu``
    over the per-unit maxima (PCMM output blocks of ``nch`` units; the blocked prefill applies perm/blocks via
    ``gpt2.weights.mlp_order``); in practice no site needs it.
    """
    cfg = SimpleNamespace(**GELU_KNOBS)
    out, stats = {}, {}
    for site in sorted(gelu_stats):
        g = gelu_stats[site]
        m = float(g["max_abs"])
        S = max((1.0 + cfg.range_margin) * m, m * cfg.raw_max_safety)      # S = max|u|
        X = GELU_XS * S
        deg, coeffs, err, meets = _fit_cheb_series(_gelu_erf, X, floor, degs)
        unit_max = np.asarray(g["unit_max"], dtype=np.float64)
        ratio = float(unit_max.max() / max(np.median(unit_max), 1e-12))
        if err > GELU_SPLIT_ERR:
            split = fit_split_gelu(unit_max, nch, safety=1.5, target=5e-4, rel_err=1e-5)
            from perseus.calibrate.thor_to_cheb import convert_site
            for k, blk in enumerate(split.get("blocks", [])):
                if blk.get("method") == "thor_composite":
                    convert_site(blk, f"{site}.blocks.{k}")
            out[site] = split
            block_x = [float(b["xmax"]) for b in split["blocks"]]
            stats[site] = {"method": "range_split", "xmax": float(split["xmax"]), "calibrated_xmax": S,
                           "max_abs_u": m, "single_series_err": err, "target": floor, "meets_target": False,
                           "blocks": len(split["blocks"]), "block_xmax": block_x,
                           "block_methods": [b["method"] for b in split["blocks"]],
                           "nch": int(nch), "unit_max_ratio": ratio,
                           "unit_max_over_32": int((unit_max > 32.0).sum()),
                           "unit_max_over_64": int((unit_max > 64.0).sum()),
                           "range_split": True}
            print(f"[gelu] {site:26s} max|u| {m:8.3f} X {X:8.3f} capped err {err:.2e} > {GELU_SPLIT_ERR:g} "
                  f"-> range split {len(block_x)} blocks xmax {[round(v, 1) for v in block_x]}", flush=True)
            continue
        note = _gelu_note("erf-GELU", deg, X, S, m, err, floor, meets)
        out[site] = _gelu_entry(X, coeffs, note)
        stats[site] = {"method": "chebyshev", "xmax": X, "calibrated_xmax": S, "max_abs_u": m,
                       "degree": int(deg), "fit_err": err, "target": floor, "meets_target": bool(meets),
                       "unit_max_ratio": ratio,
                       "unit_max_over_32": int((unit_max > 32.0).sum()),
                       "unit_max_over_64": int((unit_max > 64.0).sum()),
                       "range_split": False}
        print(f"[gelu] {site:26s} max|u| {m:8.3f} X {X:8.3f} deg {deg:3d} err {err:.2e} "
              f"unit-max ratio {ratio:6.1f}{'' if meets else '  (best effort at cap)'}", flush=True)
    return out, stats


def fit_decoder_gelu(gelu_stats, *, degs=GELU_DEGS, floor=GELU_FLOOR):
    """Decoder GELU sites: the official ``gelu_new`` (tanh) on [-X, X], X = 1.25 x observed max |input|, deg <= 191."""
    cfg = SimpleNamespace(**GELU_KNOBS)
    out, stats = {}, {}
    for site in sorted(gelu_stats):
        g = gelu_stats[site]
        m = float(g["max_abs"])
        S = max((1.0 + cfg.range_margin) * m, m * cfg.raw_max_safety)
        X = GELU_XS * S
        deg, coeffs, err, meets = _fit_cheb_series(_gelu_new, X, floor, degs)
        unit_max = np.asarray(g["unit_max"], dtype=np.float64)
        ratio = float(unit_max.max() / max(np.median(unit_max), 1e-12))
        note = _gelu_note("gelu_new", deg, X, S, m, err, floor, meets)
        out[site] = _gelu_entry(X, coeffs, note)
        stats[site] = {"method": "chebyshev", "xmax": X, "calibrated_xmax": S, "max_abs_u": m,
                       "degree": int(deg), "fit_err": err, "target": floor, "meets_target": bool(meets),
                       "unit_max_ratio": ratio,
                       "unit_max_over_32": int((unit_max > 32.0).sum()),
                       "unit_max_over_64": int((unit_max > 64.0).sum()),
                       "range_split": False}
        print(f"[gelu] {site:26s} max|u| {m:8.3f} X {X:8.3f} deg {deg:3d} err {err:.2e} "
              f"unit-max ratio {ratio:6.1f}{'' if meets else '  (best effort at cap)'}", flush=True)
    return out, stats


def validate_gelu(cfgs, gelu_stats, target="erf"):
    """Held-out: out-of-band count (exact, when the pass was given the fitted xmax) and series errors."""
    fn = _gelu_erf if target == "erf" else _gelu_new
    out = {}
    for site in sorted(cfgs):
        sec = cfgs[site]
        g = gelu_stats[site]
        if sec.get("method") == "chebyshev":
            X = float(sec["xmax"])
            sample = np.asarray(g["sample"], dtype=np.float64)
            err = np.abs(_eval_gelu_cfg(sample, sec) - fn(sample))
            t = np.linspace(-1.0, 1.0, 400001)
            e_dom = float(np.abs(_eval_gelu_cfg(X * t, sec) - fn(X * t)).max())
            vmax = float(g["max_abs"])
            dom = min(vmax, X)
            tt = np.linspace(-dom, dom, 200001)
            e_val_dom = float(np.abs(_eval_gelu_cfg(tt, sec) - fn(tt)).max())
            row = {"xmax": X, "val_max_abs_u": vmax, "val_band_ratio": vmax / X,
                   "val_oob": int(g["oob"]), "val_total": int(g["total"]),
                   "val_oob_ratio": float(g["oob"] / max(g["total"], 1)),
                   "err_on_val_sample_max": float(err.max()),
                   "err_on_val_sample_mean": float(err.mean()),
                   "err_domain_max": e_dom,
                   "err_up_to_val_max": e_val_dom}
            if target == "gelu_new":
                row["err_on_val_sample_vs_erf"] = float(np.abs(_eval_gelu_cfg(sample, sec) - _gelu_erf(sample)).max())
            out[site] = row
        else:
            # range split: validate block by block
            blocks = sec["blocks"]
            perm = np.asarray(sec["perm"], dtype=np.int64)
            unit_max = np.asarray(g["unit_max"], dtype=np.float64)
            X = float(sec["xmax"])
            sample = np.asarray(g["sample"], dtype=np.float64)
            row = {"range_split": True, "blocks": len(blocks), "val_max_abs_u": float(g["max_abs"]),
                   "val_oob": int(g["oob"]), "val_total": int(g["total"]),
                   "val_oob_ratio": float(g["oob"] / max(g["total"], 1)),
                   "block_xmax": [float(b["xmax"]) for b in blocks],
                   "block_unit_max": [float(unit_max[perm[i * (len(perm) // len(blocks)):(i + 1) * (len(perm) // len(blocks))]].max())
                                      for i in range(len(blocks))]}
            out[site] = row
    return out


# ── CutMax ────────────────────────────────────────────────────────────────────────────────────────────────────────────
def _cutmax_base_section():
    from perseus._paths import resolve
    with open(resolve(CUTMAX_BASE)) as f:
        return json.load(f)["cutmax"]


def cutmax_rows(logits, used_only=True):
    """Logit rows the decode's argmax reads: positions 0..15 of each 17-position teacher-forced sequence."""
    rows = []
    for lg in logits:
        rows.append(np.asarray(lg[:16 if used_only else lg.shape[0]], dtype=np.float64))
    return np.concatenate(rows, axis=0)


def cutmax_band_oob(rows, sec):
    """Per-iteration / final-sum band check of the scaled CutMax on logit rows.

    ``fit_scaled`` sets x_scale = 1 / (top of the widened band) and sum_scale = 1 / (top of the widened sum
    band); a row whose un-widened sum exceeds the band top is out of band.  Returns max ratio and fraction over.
    """
    n = rows.shape[1]
    ops = NumpyOps()
    x = np.asarray(rows, dtype=np.float64) * float(sec["entry_scale"])
    per = []
    for i in range(len(sec["p"])):
        d = x - x.mean(axis=1, keepdims=True)
        S2 = (d * d).sum(axis=1)
        hi = 1.0 / float(sec["x_scale"][i])
        per.append({"iter": i, "max": float(S2.max()), "band_top": float(hi),
                    "max_ratio": float(S2.max() / hi), "frac_over": float((S2 > hi).mean())})
        f = inv_sqrt_newton_scaled(ops, S2 * float(sec["x_scale"][i]), sec["newton"][i],
                                   0.5 * math.sqrt(n * float(sec["x_scale"][i])) / (float(sec["c"][i]) * float(sec["m"][i])))
        x = pow_odd(ops, 2.0 * (d * f[:, None] + 0.5 / float(sec["m"][i])), int(sec["p"][i]))
    S = x.sum(axis=1)
    hi = 1.0 / float(sec["sum_scale"])
    return {"iters": per,
            "sum": {"max": float(S.max()), "min": float(S.min()), "band_top": float(hi),
                    "max_ratio": float(S.max() / hi), "frac_over": float((S > hi).mean())}}


def evaluate_cutmax(rows, sec, label=""):
    """Plaintext CutMax (examples.gpt2.ref.cutmax_ref) over rows: argmax hit rate, top mass, off-mass."""
    from perseus.examples.gpt2.ref import cutmax_ref
    cfg = parse_cutmax(sec)
    rows = np.asarray(rows, dtype=np.float64)
    n = rows.shape[0]
    hit, mass, off, argmaxes = 0, [], [], []
    for i in range(n):
        r = rows[i]
        z = cutmax_ref(r, cfg)
        cm = int(np.argmax(z))
        true = int(np.argmax(r))
        hit += int(cm == true)
        mass.append(float(z[cm]))
        off.append(float(np.abs(np.delete(z, cm)).sum()))
        argmaxes.append(cm)
    return {"label": label, "rows": int(n), "argmax_hits": int(hit), "argmax_misses": int(n - hit),
            "hit_rate": float(hit / max(n, 1)), "least_top_mass": float(min(mass)),
            "median_top_mass": float(np.median(mass)), "most_off_mass": float(max(off)),
            "median_off_mass": float(np.median(off)), "argmax": argmaxes}


def fit_cutmax_rows(rows, base=None):
    """fit_scaled on the calibration rows with the frozen GPT-2 schedule (entry_scale / p / c / m kept)."""
    base = base or _cutmax_base_section()
    sched = {k: base[k] for k in ("entry_scale", "p", "c", "m")}
    return fit_scaled([np.asarray(rows, dtype=np.float64)], sched)


# ── xkv: decoder cross-attention K/V magnitudes ──────────────────────────────────────────────────────────────────────
def xkv_report(store_dec, enc_refs):
    """Per-layer K/V magnitudes of the 197-key cross caches (weights.cross_kv) over the encoder outputs."""
    per_layer = {b: {"K": [], "V": []} for b in range(store_dec.n_layers)}
    for enc_out in enc_refs:
        for b, (K, V) in enumerate(W.cross_kv(store_dec, enc_out)):
            per_layer[b]["K"].append(K)
            per_layer[b]["V"].append(V)
    out = {}
    for b in range(store_dec.n_layers):
        row = {}
        for name in ("K", "V"):
            a = np.concatenate(per_layer[b][name], axis=0)            # (n_img * 197, 768)
            a3 = np.stack(per_layer[b][name], axis=0)                 # (n_img, 197, 768)
            absa = np.abs(a)
            per_head = absa.reshape(a.shape[0], W.HEADS, W.HEAD_DIM).max(axis=(0, 2))
            per_token = absa.max(axis=-1).reshape(a3.shape[0], W.T_VISUAL)
            top_tok = np.unravel_index(np.argmax(per_token), per_token.shape)
            row[name] = {
                "min": float(a.min()), "max": float(a.max()), "abs_max": float(absa.max()),
                "abs_quantiles": _q(absa),
                "per_head_abs_max": [float(v) for v in per_head],
                "per_key_abs_max_quantiles": _q(per_token.reshape(-1)),
                "max_key": {"img": int(top_tok[0]), "pos": int(top_tok[1]),
                            "abs": float(per_token[top_tok])},
            }
        out[str(b)] = row
    return out


# ── config assembly ────────────────────────────────────────────────────────────────────────────────────────────────────
def _encoder_model_block():
    return {"n_layers": N_LAYERS, "n_embd": W.DIM, "n_head": W.HEADS, "n_inner": 3072}


def _decoder_model_block():
    return {"n_layers": N_LAYERS, "n_embd": W.DIM, "n_head": W.HEADS, "n_inner": 3072}


def _ordered(d):
    """Sites in layer order (h.0 .. h.11, ln_f last) for readable configs."""
    def key(s):
        p = s.split(".")
        if s == "transformer.ln_f":
            return (2, 0, 0)
        b = int(p[2]) if len(p) > 2 and p[2].isdigit() else -1
        tail = p[3] if len(p) > 3 else ""
        return (1, b, {"ln_1": 0, "ln_2": 1, "ln_x": 2, "attn": 0, "xattn": 1, "mlp": 0}.get(tail, 0))
    return {k: d[k] for k in sorted(d, key=key)}


def _config_meta(part, split, n_calib, n_val, holdout, extra=None):
    meta = {
        "format": 1,
        "perseus_version": "0.1.0",
        "model": PACKAGE,
        "revision": MODEL_REVISION,
        "weights_sha256": WEIGHTS_SHA256,
        "perseus_commit": PERSEUS_COMMIT,
        "part": part,
        "dataset": "medveil-vitgpt2 frozen natural-image split",
        "calibration": {"split": "calibration", "n_images": int(n_calib), "counterpart_split": "validation",
                        "n_holdout_images": int(n_val),
                        "manifest_sha256": split.get("manifest_sha256"),
                        "ids_sha256": split.get("calibration", {}).get("ids_sha256"),
                        "holdout_ids_sha256": split.get("validation", {}).get("ids_sha256")},
        "tool": CALIBRATION_TOOL,
        "tool_version": TOOL_VERSION,
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "sections_fit": ["norm", "softmax", "softgelu"] + (["cutmax"] if part == "decoder" else []),
        "sections_inherited": (["cutmax outer schedule (entry_scale, p, c, m) from gpt2_base_n32_cm"]
                               if part == "decoder" else []),
        "holdout": holdout,
    }
    if extra:
        meta.update(extra)
    return meta


def _compact_residual(r):
    return {k: v for k, v in r.items() if k != "full"}


def fit_encoder(calib, store_dec, *, nch=1024):
    """Fit the encoder config on the calibration collection (HF taps); returns cfgs, config sections and stats."""
    T = T_ENC
    # 1. LayerNorm: Perseus norm fit on the residual stream, flat centring (vit_base_224's convention)
    norm_cfgs, norm_info = fit_norm_configs(calib["norms"], VIT_NORM, flat=True)
    z_cal = norm_z(calib["norms"], norm_cfgs, T)
    over = {}
    for site in calib["norms"]:
        cj = norm_cfgs[site]
        if z_cal[site].min() < cj["fit_lo"] or z_cal[site].max() > cj["fit_hi"]:
            over[site] = (float("inf"), 0.0)
    if over:
        refit, info2 = fit_norm_configs(calib["norms"], VIT_NORM, flat=True, bounds_override=over, only=set(over))
        norm_cfgs.update(refit)
        norm_info.update(info2)
        z_cal = norm_z(calib["norms"], norm_cfgs, T)
        print(f"[norm] flat z outside the fixed ln_1/ln_2 band -> data-driven refit: {sorted(over)}", flush=True)
    for site in norm_cfgs:
        cj = norm_cfgs[site]
        cj["zladder"] = 1                                   # encoder: both LN statistics on one complex ladder
        cfg = parse_norm(cj)
        d = calib["norms"][site]
        var = d.var.numpy().astype(np.float64)
        pos = np.arange(var.size) % T
        c2 = np.array([cfg.c_eff_sq(int(p)) for p in range(T)])
        z = c2[pos] * var
        norm_info[site].update({
            "data_var": [float(var.min()), float(var.max())], "z_data": [float(z.min()), float(z.max())],
            "fit_band": [float(cj["fit_lo"]), float(cj["fit_hi"])],
            "center_scale": float(cj["center_scale"]), "inv_out_scale": float(cj["inv_out_scale"]),
            "cx": float(d.cx), "center_target": float(cj["center_scale"] * d.cx),
            "centering": "flat (no center_scale_sq)", "n_positions": 1,
            "z0": float(cj["z0"]), "gs_iters": int(cj["gs_iters"]), "nr_iters": int(cj["nr_iters"]),
        })
    cheb_stats = fit_norm_cheb_seeds(norm_cfgs, z_cal, z_cal)  # fit check on the calibration z; true held-out = validate_norms
    for site, st in cheb_stats.items():
        norm_info[site].update(st)
        fb = norm_info[site]["fit_band"]
        print(f"[norm] {site:24s} z [{st['z_calib'][0]:.3g}, {st['z_calib'][1]:.3g}] fit [{fb[0]:.3g}, "
              f"{fb[1]:.3g}] deg {st['deg']:3d} + NR{st['nr']} | check err {st['check_max_rel_err']:.1e} "
              f"oob {st['check_oob']}/{st['check_n']}", flush=True)

    # 2. softmax: pre-softmax scores, bidirectional 197 keys, SM_CHEB_GS design up to 197 keys, exp mask folded
    kcs = tuple(sorted({k for k in smcheb.KC_DESIGN if k <= T} | {T}))
    sm_cfgs, sm_stats = fit_softmax_section(calib["scores"], VIT_SOFTMAX, ENC_SM_TGT_LAST, kcs,
                                            exp_mask_fold=2, seed=0)

    # 3. GELU: exact erf GELU on the observed max |input|; range split when a single series cannot meet the floor
    gel_cfgs, gel_stats = fit_encoder_gelu(calib["gelu"], nch=nch)

    # 4. xkv: final LN is fitted above (transformer.ln_f); report the K/V ranges the xkv stage produces
    xkv = xkv_report(store_dec, calib["enc_refs"])

    config = {"model": _encoder_model_block(), "norm": _ordered(norm_cfgs),
              "softmax": _ordered(sm_cfgs), "softgelu": _ordered(gel_cfgs)}
    return {"config": config, "norm_cfgs": norm_cfgs, "softmax_cfgs": sm_cfgs, "gelu_cfgs": gel_cfgs,
            "xmax": {s: float(g["xmax"]) for s, g in gel_cfgs.items()},
            "fit_stats": {"norm": norm_info, "softmax": sm_stats, "gelu": gel_stats, "xkv": xkv,
                          "residual": {s: _compact_residual(v) for s, v in calib["residual"].items()}}}


def fit_decoder(calib, *, max_new=W.MAX_NEW, base_norm=None):
    """Fit the decoder config on the calibration collection; returns cfgs, config sections and stats.

    ``base_norm``: adopt a supplied 37-site per-position norm section (decoder-dev's 32-image activation fit) and
    refit the softmax (robust self-attention + 197-key cross-attention), gelu_new and CutMax sections on our data.
    """
    T = T_DEC
    # 1. LayerNorm: per-position centring (the decode's positions are fixed; position 0 is the BOS sink),
    #    gpt2_base_n32_cm's convention.  ln_x joins the same treatment (whisper_base_en_dec_500).
    if base_norm is not None:
        norm_cfgs = {k: dict(v) for k, v in base_norm.items()}
        norm_info = {"adopted_from_decoder_base": True, "n_sites": len(norm_cfgs),
                     "centering": "per-position (center_scale_sq)", "n_positions": T,
                     "note": "37 per-position norm sites adopted from the decoder activation fit; validated on "
                             "the holdout split (validate_norms)"}
    else:
        norm_cfgs, norm_info = fit_norm_configs(calib["norms"], GPT2_NORM, flat=False)
        z_cal = norm_z(calib["norms"], norm_cfgs, T)
        for site in norm_cfgs:
            cj = norm_cfgs[site]
            cfg = parse_norm(cj)
            d = calib["norms"][site]
            var = d.var.numpy().astype(np.float64)
            pos = np.arange(var.size) % T
            c2 = np.array([cfg.c_eff_sq(int(p)) for p in range(T)])
            z = c2[pos] * var
            css = [float(v) for v in cj.get("center_scale_sq", [])]
            norm_info[site].update({
                "data_var": [float(var.min()), float(var.max())], "z_data": [float(z.min()), float(z.max())],
                "fit_band": [float(cj["fit_lo"]), float(cj["fit_hi"])],
                "center_scale": float(cj["center_scale"]), "inv_out_scale": float(cj["inv_out_scale"]),
                "cx": float(d.cx),
                "centering": "per-position (center_scale_sq)" if css else "flat",
                "n_positions": len(css) if css else 1, "center_scale_sq": css,
                "z0": float(cj["z0"]), "gs_iters": int(cj["gs_iters"]), "nr_iters": int(cj["nr_iters"]),
            })
        cheb_stats = fit_norm_cheb_seeds(norm_cfgs, z_cal, z_cal)
        for site, st in cheb_stats.items():
            norm_info[site].update(st)
            fb = norm_info[site]["fit_band"]
            print(f"[norm] {site:24s} z [{st['z_calib'][0]:.3g}, {st['z_calib'][1]:.3g}] fit [{fb[0]:.3g}, "
                  f"{fb[1]:.3g}] deg {st['deg']:3d} + NR{st['nr']} | check err {st['check_max_rel_err']:.1e} "
                  f"oob {st['check_oob']}/{st['check_n']}", flush=True)

    # 2. softmax: self-attention robust causal (kc 1..17; round-0 seed covers the whole theoretical in-clip
    #    denominator range) and cross-attention over the 197 visual keys (data-calibrated band, 32 images)
    self_kcs = tuple(sorted({k for k in smcheb.KC_DESIGN if k <= T} | {T}))
    xattn_kcs = (W.T_VISUAL,)
    self_sites = {s: calib["scores"][s] for s in DEC_ATTN_SITES}
    xattn_sites = {s: calib["scores"][s] for s in DEC_XATTN_SITES}
    self_cfgs, self_stats = fit_softmax_section(self_sites, GPT2_SOFTMAX, DEC_SM_TGT_LAST, self_kcs, seed=1,
                                                robust=True)
    xattn_cfgs, xattn_stats = fit_softmax_section(xattn_sites, GPT2_SOFTMAX, DEC_SM_TGT_LAST, xattn_kcs, seed=2)
    sm_cfgs, sm_stats = {}, {}
    for b in range(N_LAYERS):
        a, x = f"transformer.h.{b}.attn", f"transformer.h.{b}.xattn"
        sm_cfgs[a] = self_cfgs[a]
        sm_cfgs[x] = xattn_cfgs[x]
        sm_stats[a] = self_stats[a]
        sm_stats[x] = xattn_stats[x]

    # 3. GELU: gelu_new on the observed max |input| (cap 191)
    gel_cfgs, gel_stats = fit_decoder_gelu(calib["gelu"])

    # 4. CutMax: scaled normalisers refitted on the decoder's full-50257 argmax rows; schedule from gpt2_base_n32_cm
    base = _cutmax_base_section()
    rows_cal = cutmax_rows(calib["logits"], used_only=True)       # 16 used rows per image
    cut = fit_cutmax_rows(rows_cal, base)
    cut_stats = {"base_schedule": {k: base[k] for k in ("entry_scale", "p", "c", "m")},
                 "fit": {k: cut[k] for k in ("x_scale", "newton", "sum_scale", "sum_newton")},
                 "rows_fitted": int(rows_cal.shape[0]), "vocab": int(VOCAB),
                 "used_positions": "0..15", "row16": "collected as an extra held-out check (not fitted)"}
    print(f"[cutmax] fitted {rows_cal.shape[0]} rows x {VOCAB} vocab; newton steps "
          f"{[len(s) for s in cut['newton']]}, sum {len(cut['sum_newton'])}", flush=True)

    config = {"model": _decoder_model_block(), "norm": _ordered(norm_cfgs),
              "softmax": _ordered(sm_cfgs), "softgelu": _ordered(gel_cfgs),
              "cutmax": cut}
    return {"config": config, "norm_cfgs": norm_cfgs, "softmax_cfgs": sm_cfgs, "gelu_cfgs": gel_cfgs,
            "cutmax": cut, "cutmax_base": base,
            "xmax": {s: float(g["xmax"]) for s, g in gel_cfgs.items()},
            "fit_stats": {"norm": norm_info, "softmax": sm_stats, "gelu": gel_stats, "cutmax": cut_stats,
                          "residual": {s: _compact_residual(v) for s, v in calib["residual"].items()}}}


# ── held-out validation ────────────────────────────────────────────────────────────────────────────────────────────────
def _summary_norm(norm_val):
    oob = sum(v["oob"] for v in norm_val.values())
    n = sum(v["n"] for v in norm_val.values())
    return {"sites": len(norm_val), "max_rel_err": float(max(v["max_rel_err"] for v in norm_val.values())),
            "p99_rel_err": float(max(v["p99_rel_err"] for v in norm_val.values())),
            "oob_total": int(oob), "n_total": int(n), "oob_ratio": float(oob / max(n, 1))}


def _summary_softmax(sm_val):
    errs = [v["max_abs_prob_err_inband"] if v["max_abs_prob_err_inband"] is not None else v["max_abs_prob_err"]
            for v in sm_val.values()]
    oob = sum(v["oob"] for v in sm_val.values())
    return {"sites": len(sm_val), "max_abs_prob_err_inband": float(max(errs)),
            "max_abs_prob_err": float(max(v["max_abs_prob_err"] for v in sm_val.values())),
            "max_kl": float(max(v["max_kl"] for v in sm_val.values())),
            "oob_scores": int(oob),
            "oob_ratio": float(oob / max(sum(v["n_rows"] for v in sm_val.values()) * 197, 1))}


def _summary_gelu(gel_val):
    single = [v for v in gel_val.values() if not v.get("range_split")]
    split = [v for v in gel_val.values() if v.get("range_split")]
    oob = sum(v["val_oob"] for v in gel_val.values())
    tot = sum(v["val_total"] for v in gel_val.values())
    out = {"sites": len(gel_val), "range_split_sites": len(split),
           "max_domain_err": float(max((v.get("err_domain_max", 0.0) for v in single), default=0.0)),
           "max_err_up_to_val_max": float(max((v.get("err_up_to_val_max", 0.0) for v in single), default=0.0)),
           "max_err_on_val_sample": float(max((v.get("err_on_val_sample_max", 0.0) for v in single), default=0.0)),
           "oob_total": int(oob), "n_total": int(tot), "oob_ratio": float(oob / max(tot, 1))}
    if split:
        out["range_split"] = [{"site": s, "blocks": v["blocks"]} for s, v in gel_val.items() if v.get("range_split")]
    return out


def validate_encoder(fit, val_enc, hf_diffs_calib, hf_diffs_val):
    """All encoder held-out checks: norms, softmax (softmax_ref vs exact), GELU, and the HF-vs-FP64 agreement."""
    T = T_ENC
    norm_val = validate_norms(fit["norm_cfgs"], val_enc["norms"], T)
    sm_val = validate_softmax(fit["softmax_cfgs"], val_enc["scores"], seed=7)
    gel_val = validate_gelu(fit["gelu_cfgs"], val_enc["gelu"], target="erf")
    summary = {"norm": _summary_norm(norm_val), "softmax": _summary_softmax(sm_val),
               "gelu": _summary_gelu(gel_val)}
    stats = {"norm": norm_val, "softmax": sm_val, "gelu": gel_val,
             "hf_vs_fp64": {"calib_max_abs": float(max(d["max_abs"] for d in hf_diffs_calib)),
                            "calib_rel_l2": float(max(d["rel_l2"] for d in hf_diffs_calib)),
                            "val_max_abs": float(max(d["max_abs"] for d in hf_diffs_val)),
                            "val_rel_l2": float(max(d["rel_l2"] for d in hf_diffs_val))},
             "summary": summary}
    return stats, summary


def _strip_argmax(d):
    return {k: v for k, v in d.items() if k != "argmax"}


def validate_decoder(fit, calib, val_dec, greedy_evidence):
    """All decoder held-out checks: norms, softmax, gelu_new, CutMax (argmax/mass/bands) and greedy evidence."""
    T = T_DEC
    norm_val = validate_norms(fit["norm_cfgs"], val_dec["norms"], T)
    sm_val = validate_softmax(fit["softmax_cfgs"], val_dec["scores"], seed=8)
    gel_val = validate_gelu(fit["gelu_cfgs"], val_dec["gelu"], target="gelu_new")
    rows_val = cutmax_rows(val_dec["logits"], used_only=True)
    rows_val16 = np.concatenate([np.asarray(lg[16:17], dtype=np.float64) for lg in val_dec["logits"]], axis=0)
    rows_cal = cutmax_rows(calib["logits"], used_only=True)
    cut_val = evaluate_cutmax(rows_val, fit["cutmax"], label="validation used rows 0..15")
    cut_val16 = evaluate_cutmax(rows_val16, fit["cutmax"], label="validation unused row 16")
    cut_cal = evaluate_cutmax(rows_cal[:: max(1, rows_cal.shape[0] // 64)], fit["cutmax"],
                              label="calibration sample (64 rows)")
    cut_base_val = evaluate_cutmax(rows_val, fit["cutmax_base"],
                                   label="validation, base gpt2_base_n32_cm normalisers (no refit)")
    band_val = cutmax_band_oob(rows_val, fit["cutmax"])
    band_cal = cutmax_band_oob(rows_cal[:: max(1, rows_cal.shape[0] // 128)], fit["cutmax"])
    cut_stats = {"holdout": _strip_argmax(cut_val), "holdout_row16": _strip_argmax(cut_val16),
                 "calib_sample": _strip_argmax(cut_cal),
                 "baseline_unrefit_holdout": _strip_argmax(cut_base_val),
                 "band_oob_holdout": band_val, "band_oob_calib": band_cal}
    max_band = max([x["max_ratio"] for x in band_val["iters"]] + [band_val["sum"]["max_ratio"]])
    summary = {"norm": _summary_norm(norm_val), "softmax": _summary_softmax(sm_val),
               "gelu": _summary_gelu(gel_val),
               "cutmax": {"holdout_rows": cut_val["rows"], "argmax_misses": cut_val["argmax_misses"],
                          "hit_rate": cut_val["hit_rate"], "least_top_mass": cut_val["least_top_mass"],
                          "most_off_mass": cut_val["most_off_mass"],
                          "row16_argmax_misses": cut_val16["argmax_misses"],
                          "baseline_argmax_misses": cut_base_val["argmax_misses"],
                          "max_band_ratio": float(max_band)},
               "greedy": greedy_evidence}
    stats = {"norm": norm_val, "softmax": sm_val, "gelu": gel_val, "cutmax": cut_stats,
             "summary": summary}
    return stats, summary


# ── structural / numerical checks on the fitted configs (used by the CLI and the tests) ───────────────────────────────
def _check_gelu_entry(site, cfg, target_fn, tol, nch=None):
    """Max series error on the fitted domain (single series, or each block of a range split)."""
    from numpy.polynomial import chebyshev as C
    t = np.linspace(-1.0, 1.0, 80001)
    if "blocks" in cfg:
        perm = np.asarray(cfg["perm"], dtype=np.int64)
        e = 0.0
        for blk in cfg["blocks"]:
            X = float(blk["xmax"])
            if blk["method"] == "chebyshev":
                e = max(e, float(np.abs(_eval_gelu_cfg(X * t, blk) - target_fn(X * t)).max()))
            elif blk["method"] == "thor_composite":
                p1 = np.asarray(blk.get("thor_p1_cheb") or blk["thor_p1"], dtype=np.float64)
                p2 = np.asarray(blk.get("thor_p2_cheb") or blk["thor_p2"], dtype=np.float64)
                a1, b1 = float(blk.get("thor_p1_a", -1.0)), float(blk.get("thor_p1_b", 1.0))
                a2, b2 = float(blk.get("thor_p2_a", -1.0)), float(blk.get("thor_p2_b", 1.0))
                y = (2.0 * t - (a1 + b1)) / (b1 - a1)
                z = C.chebval(y, p1)
                v = (2.0 * z - (a2 + b2)) / (b2 - a2)
                comp = C.chebval(v, p2)
                e = max(e, float(np.abs(X * t * (comp + 0.5) - target_fn(X * t)).max()))
            else:
                raise ValueError(f"{site}: unknown block method {blk['method']!r}")
            if nch is not None and len(perm) % nch:
                raise ValueError(f"{site}: {len(perm)} units not whole blocks of {nch}")
        return e
    if cfg["method"] != "chebyshev":
        raise ValueError(f"{site}: expected chebyshev, got {cfg['method']!r}")
    X = float(cfg["xmax"])
    e = float(np.abs(_eval_gelu_cfg(X * t, cfg) - target_fn(X * t)).max())
    return e


def check_configs(enc_cfg, dec_cfg, nch=None):
    """Structural + numerical sanity checks on the two configs (Perseus parsers, 197-key designs, sites)."""
    from perseus.impl.config import parse_gelu, parse_norm, parse_softmax
    issues = []
    counts = {}
    # ── encoder ────────────────────────────────────────────────────────────────────────────────────────────────────
    en = enc_cfg["norm"]
    if sorted(en) != sorted(ENC_NORM_SITES):
        issues.append(f"encoder norm sites: {len(en)} != {len(ENC_NORM_SITES)}")
    for s, j in en.items():
        cfg = parse_norm(j)
        if not cfg.cheb_coeffs or not (j["cheb_lo"] < j["cheb_hi"]):
            issues.append(f"encoder norm {s}: missing cheb seed")
        if cfg.zladder != 1:
            issues.append(f"encoder norm {s}: zladder != 1")
        if cfg.center_scale_sq:
            issues.append(f"encoder norm {s}: encoder must be flat-centred (center_scale_sq present)")
    es = enc_cfg["softmax"]
    if sorted(es) != sorted(ENC_ATTN_SITES):
        issues.append(f"encoder softmax sites: {len(es)} != {len(ENC_ATTN_SITES)}")
    for s, j in es.items():
        cfg = parse_softmax(j)
        if cfg.exp_mask_fold != 2:
            issues.append(f"encoder softmax {s}: exp_mask_fold != 2")
        if int(j.get("decode_window", 0)) != 0 or cfg.clip_lo >= cfg.clip_hi:
            issues.append(f"encoder softmax {s}: bad decode_window / clip")
        if len(cfg.recip_iters_cheb) != 1 + cfg.log2delta2:
            issues.append(f"encoder softmax {s}: recip_iters_cheb length")
        try:
            smcheb.rounds(cfg, 197)
        except Exception as e:  # noqa: BLE001
            issues.append(f"encoder softmax {s}: smcheb.rounds(197) failed: {e}")
        if cfg.recip_iters_cheb and sum(cfg.recip_iters_cheb) <= 0:
            issues.append(f"encoder softmax {s}: empty recip counts")
    eg = enc_cfg["softgelu"]
    if sorted(eg) != sorted(ENC_GELU_SITES):
        issues.append(f"encoder softgelu sites: {len(eg)} != {len(ENC_GELU_SITES)}")
    for s, j in eg.items():
        cfg = parse_gelu(j)
        try:
            e = _check_gelu_entry(s, j, _gelu_erf, 5e-3, nch=nch)
        except Exception as ex:  # noqa: BLE001
            issues.append(f"encoder softgelu {s}: {ex}")
            continue
        if e > 5e-3:
            issues.append(f"encoder softgelu {s}: max series error {e:.2e} > 5e-3")
    counts["encoder"] = {"norm": len(en), "softmax": len(es), "softgelu": len(eg)}

    # ── decoder ────────────────────────────────────────────────────────────────────────────────────────────────────
    dn = dec_cfg["norm"]
    if sorted(dn) != sorted(DEC_NORM_SITES):
        issues.append(f"decoder norm sites: {len(dn)} != {len(DEC_NORM_SITES)}")
    for s, j in dn.items():
        cfg = parse_norm(j)
        if not cfg.cheb_coeffs or not (j["cheb_lo"] < j["cheb_hi"]):
            issues.append(f"decoder norm {s}: missing cheb seed")
        if not cfg.center_scale_sq:
            issues.append(f"decoder norm {s}: missing per-position center_scale_sq")
        elif len(cfg.center_scale_sq) != T_DEC:
            issues.append(f"decoder norm {s}: center_scale_sq length {len(cfg.center_scale_sq)} != {T_DEC}")
    ds = dec_cfg["softmax"]
    want = sorted(DEC_ATTN_SITES + DEC_XATTN_SITES)
    if sorted(ds) != want:
        issues.append(f"decoder softmax sites: {len(ds)} != {len(want)}")
    for s, j in ds.items():
        cfg = parse_softmax(j)
        if cfg.ref_keys:
            issues.append(f"decoder softmax {s}: ref_keys must be empty (cross cache is uncentred; self uses mid-centring)")
        if len(cfg.recip_iters_cheb) != 1 + cfg.log2delta2:
            issues.append(f"decoder softmax {s}: recip_iters_cheb length")
        is_x = s.endswith(".xattn")
        kc_expected = W.T_VISUAL if is_x else T_DEC
        try:
            smcheb.rounds(cfg, kc_expected)
        except Exception as e:  # noqa: BLE001
            issues.append(f"decoder softmax {s}: smcheb.rounds({kc_expected}) failed: {e}")
        if is_x:
            if int(j.get("decode_window", 0)) != 0 or int(j.get("calib_T", 0)) != W.T_VISUAL:
                issues.append(f"decoder xattn {s}: decode_window/calib_T {j.get('decode_window')}/{j.get('calib_T')}")
            C_ = W.T_VISUAL
        else:
            C_ = 160
            for kc in range(1, T_DEC + 1):
                try:
                    smcheb.rounds(cfg, kc)
                except Exception as e:  # noqa: BLE001
                    issues.append(f"decoder self {s}: smcheb.rounds({kc}) failed: {e}")
                    break
        if cfg.sm_kc_r and len(cfg.sm_kc_r) != cfg.log2delta2 * C_:
            issues.append(f"decoder softmax {s}: sm_kc_r length {len(cfg.sm_kc_r)} != {cfg.log2delta2 * C_}")
    dg = dec_cfg["softgelu"]
    if sorted(dg) != sorted(DEC_GELU_SITES):
        issues.append(f"decoder softgelu sites: {len(dg)} != {len(DEC_GELU_SITES)}")
    for s, j in dg.items():
        cfg = parse_gelu(j)
        try:
            e = _check_gelu_entry(s, j, _gelu_new, 5e-3, nch=nch)
        except Exception as ex:  # noqa: BLE001
            issues.append(f"decoder softgelu {s}: {ex}")
            continue
        if e > 5e-3:
            issues.append(f"decoder softgelu {s}: max series error {e:.2e} > 5e-3")
    if "cutmax" not in dec_cfg:
        issues.append("decoder cutmax missing")
    else:
        cm = parse_cutmax(dec_cfg["cutmax"])
        Tn = len(cm.iters)
        if not (Tn and cm.entry_scale > 0 and all(it.m > 0 and it.c > 0 and it.p > 0 for it in cm.iters)):
            issues.append("decoder cutmax: bad schedule")
        if any(not it.newton for it in cm.iters) or not cm.sum_newton:
            issues.append("decoder cutmax: expected the scaled normalisers (newton / sum_newton)")
        if int(dec_cfg.get("lnf_fold", 0)) != 0:
            issues.append(f"decoder lnf_fold: expected 0, got {dec_cfg.get('lnf_fold')}")
    counts["decoder"] = {"norm": len(dn), "softmax": len(ds), "softgelu": len(dg),
                         "cutmax": 1 if "cutmax" in dec_cfg else 0}
    if issues:
        raise ValueError("config checks failed:\n  - " + "\n  - ".join(issues))
    return {"ok": True, "counts": counts,
            "keys": {"encoder": sorted(enc_cfg), "decoder": sorted(dec_cfg)},
            "cutmax_vocab": int(VOCAB), "encoder_keys": int(T_ENC), "decoder_positions": int(T_DEC)}
