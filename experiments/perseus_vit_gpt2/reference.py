"""Reference implementations for MedVeil-I2T (nlpconnect/vit-gpt2-image-captioning).

Three references share one set of official intermediate tensors and one metric vocabulary:

1. ``capture_hf``   -- native HuggingFace ``VisionEncoderDecoderModel`` in float32 on CPU:
   preprocessing through ``AutoImageProcessor`` (ViTImageProcessorPil, bilinear 224, mean=std=0.5),
   the 12 ViT blocks + final encoder LayerNorm, every decoder layer's cross-attention K/V, a
   deterministic 16-step greedy decode that never stops at EOS ("fixed-16"), and the native
   ``model.generate`` run (which does stop at EOS).  Every decoder step records the module
   outputs of self-attention, cross-attention and MLP, the post-residual block output, the final
   LayerNorm and all 50257 logits.
2. ``run_fp64``     -- the float64 reference in ``weights.py``: ``encoder_ref``, ``cross_kv``,
   ``decoder_ref``/``greedy``; same 16 fixed steps (ignoring EOS) and logits on the HF prefixes,
   so FP64-vs-HF per-stage metrics are apples-to-apples.
3. ``approx_reference`` -- the polynomial / fake-approximation reference.  It consumes
   Perseus-format approximation configs (``norm``/``softmax``/``softgelu``/``cutmax``, as parsed
   by ``perseus.impl.config.load_configs``) and runs the same float64 graph with Perseus'
   plaintext polynomial mirror (``perseus.examples.gpt2.ref``) at the configured sites.

Tensor conventions (also in each run's meta.json):
  * encoder "patch_embed" is the conv output before CLS/position (196,768); "embeddings" is the
    pre-block input (197,768); block_XX are post-residual block outputs; "ln" is the final
    encoder LayerNorm output (197,768).
  * decoder per-step: self_attn, cross_attn, mlp are the module outputs (pre-residual deltas);
    block_out is the post-residual block output.  With block_in = input_embeds (layer 0) or
    block_out[l-1] (deeper), after_self = block_in + self_attn_out,
    after_cross = after_self + cross_attn_out, block_out = after_cross + mlp_out.
  * cross K/V are the GPT-2 cross-attention keys/values in the official head order (197,768);
    no head split, no hidden padding (the encrypted layout is the cache stage's business).
  * all tensors are saved for both references; the HF tensors are float32 (native) and the FP64
    tensors float64.  Token ids are generated ids without the leading BOS unless stated.

No secret material is read or written here; raw activations live only under the private work
root (``$WORK/runs/ref``), never in the repository.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

_REPO_DIR = Path(__file__).resolve().parent
if str(_REPO_DIR) not in sys.path:
    sys.path.insert(0, str(_REPO_DIR))

import weights as W  # noqa: E402
import metrics as M  # noqa: E402

WORK_DEFAULT = W.WORK_DEFAULT
REF_ROOT_DEFAULT = os.path.join(WORK_DEFAULT, "runs", "ref")
RESULTS_DIR = _REPO_DIR / "results"

BIN_SHA256 = W.WEIGHTS_SHA256
BIN_BYTES = 982141993
ST_BYTES_LEAD = 1136397016


# ── checkpoint: verify official bin, verify/convert safetensors, check tied LM head ─────────────────────────────────

def sha256_file(path: str | os.PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_checkpoint(model_dir: str | os.PathLike | None = None, *,
                      convert_if_missing: bool = True,
                      full_compare: bool = True) -> dict:
    """Verify the official checkpoint and the safetensors mirror; record sha256 and the tied LM head.

    * pytorch_model.bin must match the published sha256 (``weights.WEIGHTS_SHA256``).
    * model.safetensors is verified against ``WEIGHTS_META.json`` when present (written by the
      conversion), otherwise converted here from the verified bin (aliased tensors cloned, which
      is what safetensors requires).
    * ``decoder.lm_head.weight`` must equal ``decoder.transformer.wte.weight`` (tied LM head);
      both the bin and the safetensors copy are checked when available.
    """
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    md = Path(model_dir) if model_dir is not None else Path(W.snapshot())
    bin_path = md / "pytorch_model.bin"
    st_path = md / "model.safetensors"
    meta_path = md / "WEIGHTS_META.json"

    report: dict = {
        "schema": "medveil-vitgpt2-checkpoint/v1",
        "repo": W.MODEL_ID,
        "revision": W.MODEL_REV,
        "model_dir": str(md),
        "torch": torch.__version__,
    }

    # 1. official bin
    if not bin_path.exists():
        raise FileNotFoundError(f"official checkpoint missing: {bin_path}")
    bin_sha = sha256_file(bin_path)
    bin_bytes = bin_path.stat().st_size
    report["pytorch_model_bin"] = {
        "file": "pytorch_model.bin",
        "bytes": bin_bytes,
        "sha256": bin_sha,
        "expected_sha256": BIN_SHA256,
        "sha256_verified": bool(bin_sha == BIN_SHA256),
        "bytes_verified": bool(bin_bytes == BIN_BYTES),
    }
    if bin_sha != BIN_SHA256:
        raise RuntimeError(f"pytorch_model.bin sha256 mismatch: {bin_sha} != {BIN_SHA256}")

    # 2. safetensors: verify existing or convert from the verified bin
    meta_file = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    converted_here = False
    if not st_path.exists():
        if not convert_if_missing:
            raise FileNotFoundError(f"safetensors missing: {st_path}")
        t0 = time.perf_counter()
        sd = torch.load(bin_path, map_location="cpu", weights_only=True, mmap=True)
        # safetensors refuses tensors that share storage (lm_head is tied to wte); clone aliases
        seen: dict[int, str] = {}
        out = {}
        for k, v in sd.items():
            ptr = v.untyped_storage().data_ptr()
            if ptr in seen:
                v = v.clone()
            else:
                seen[ptr] = k
            out[k] = v.contiguous()
        tmp = st_path.with_suffix(".safetensors.tmp")
        save_file(out, str(tmp), metadata={
            "format": "pt", "model": W.MODEL_ID, "revision": W.MODEL_REV,
            "source_file": "pytorch_model.bin", "source_sha256": bin_sha,
        })
        tmp.replace(st_path)
        meta_file = {
            "repo": W.MODEL_ID, "revision": W.MODEL_REV, "source": "pytorch_model.bin",
            "bin_sha256": bin_sha, "bin_bytes": bin_bytes, "n_tensors": len(out),
            "tied_lm_head": True, "safetensors_bytes": st_path.stat().st_size,
            "safetensors_sha256": sha256_file(st_path), "converted_by": "reference.verify_checkpoint",
            "convert_seconds": round(time.perf_counter() - t0, 2),
        }
        meta_path.write_text(json.dumps(meta_file, indent=1) + "\n", encoding="utf-8")
        converted_here = True
        del sd, out

    st_sha = sha256_file(st_path)
    st_bytes = st_path.stat().st_size
    expected_st = meta_file.get("safetensors_sha256") if meta_file else None
    report["model_safetensors"] = {
        "file": "model.safetensors",
        "bytes": st_bytes,
        "sha256": st_sha,
        "expected_sha256_from_weights_meta": expected_st,
        "sha256_verified": bool(expected_st is None or st_sha == expected_st),
        "converted_here": converted_here,
        "weights_meta": meta_file,
    }
    if expected_st is not None and st_sha != expected_st:
        raise RuntimeError(f"model.safetensors sha256 mismatch: {st_sha} != {expected_st}")

    # 3. tied LM head + tensor count, read from safetensors without materialising everything twice
    with safe_open(str(st_path), framework="pt", device="cpu") as f:
        keys = list(f.keys())
        lm = f.get_tensor("decoder.lm_head.weight").numpy()
        wte = f.get_tensor("decoder.transformer.wte.weight").numpy()
        total_params = 0
        shapes = {}
        for k in keys:
            sl = f.get_slice(k)
            shape = list(sl.get_shape())
            total_params += int(np.prod(shape)) if shape else 1
            if k in ("encoder.embeddings.patch_embeddings.projection.weight",
                     "encoder.embeddings.position_embeddings",
                     "decoder.lm_head.weight", "decoder.transformer.wte.weight",
                     "decoder.transformer.wpe.weight"):
                shapes[k] = shape
        report["lm_head_tie"] = {
            "lm_head_key": "decoder.lm_head.weight",
            "wte_key": "decoder.transformer.wte.weight",
            "lm_head_shape": list(lm.shape),
            "wte_shape": list(wte.shape),
            "bitwise_equal": bool(np.array_equal(lm, wte)),
            "max_abs": float(np.max(np.abs(lm.astype(np.float64) - wte.astype(np.float64)))),
            "note": "GPT-2 ties lm_head.weight to wte.weight; the safetensors copy stores lm_head as a "
                    "clone because safetensors refuses shared-storage aliases",
        }
        report["n_tensors"] = len(keys)
        report["total_params"] = total_params
        report["selected_shapes"] = shapes
        report["top_level_prefixes"] = sorted({k.split(".")[0] for k in keys})
        report["dtypes"] = sorted({str(f.get_slice(k).get_dtype()) for k in keys})
    del lm, wte

    # 4. optional: bitwise bin == safetensors on every tensor
    if full_compare:
        t0 = time.perf_counter()
        sd_bin = torch.load(bin_path, map_location="cpu", weights_only=True, mmap=True)
        sd_st = load_file(str(st_path))
        missing = sorted(set(sd_bin) ^ set(sd_st))
        bad = []
        for k in sd_bin:
            if k in sd_st and not torch.equal(sd_bin[k], sd_st[k]):
                bad.append(k)
        report["bin_vs_safetensors"] = {
            "keys_missing_either_side": missing,
            "tensors_not_bitwise_equal": bad,
            "bitwise_equal": bool(not missing and not bad),
            "seconds": round(time.perf_counter() - t0, 2),
        }
        del sd_bin, sd_st

    # 5. tied check directly on the bin, too (works even without safetensors)
    sd_bin = torch.load(bin_path, map_location="cpu", weights_only=True, mmap=True)
    lm_b = sd_bin.get("decoder.lm_head.weight")
    wte_b = sd_bin.get("decoder.transformer.wte.weight")
    report["lm_head_tie"]["bin_bitwise_equal"] = bool(
        lm_b is not None and wte_b is not None and torch.equal(lm_b, wte_b))
    report["lm_head_tie"]["bin_shared_storage"] = bool(
        lm_b is not None and wte_b is not None
        and lm_b.untyped_storage().data_ptr() == wte_b.untyped_storage().data_ptr())
    del sd_bin, lm_b, wte_b

    report["verified"] = bool(
        report["pytorch_model_bin"]["sha256_verified"]
        and report["model_safetensors"]["sha256_verified"]
        and report["lm_head_tie"]["bitwise_equal"]
        and report["bin_vs_safetensors"]["bitwise_equal"]
    )
    return report


# ── HF model bundle ──────────────────────────────────────────────────────────────────────────────────────────────────

class HFBundle:
    """Loaded native HF model + processor + tokenizer (CPU, float32, eval, no grad)."""

    def __init__(self, model_dir: str | os.PathLike | None = None, device: str = "cpu"):
        import torch
        from transformers import AutoImageProcessor, AutoTokenizer, VisionEncoderDecoderModel

        self.torch = torch
        self.model_dir = str(model_dir) if model_dir is not None else W.snapshot()
        self.device = device
        self.torch.set_grad_enabled(False)
        t0 = time.perf_counter()
        self.model = VisionEncoderDecoderModel.from_pretrained(
            self.model_dir, local_files_only=True, dtype=torch.float32)
        self.model.eval()
        self.model.to(device)
        self.load_model_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        self.processor = AutoImageProcessor.from_pretrained(self.model_dir, local_files_only=True)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir, local_files_only=True)
        self.load_processor_tokenizer_s = time.perf_counter() - t0
        import transformers
        self.versions = {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "model_class": type(self.model).__name__,
            "encoder_class": type(self.model.encoder).__name__,
            "decoder_class": type(self.model.decoder).__name__,
            "processor_class": type(self.processor).__name__,
            "tokenizer_class": type(self.tokenizer).__name__,
            "bos_token_id": int(self.tokenizer.bos_token_id),
            "eos_token_id": int(self.tokenizer.eos_token_id),
            "pad_token_id": int(self.tokenizer.pad_token_id),
            "decoder_start_token_id": int(getattr(self.model.config, "decoder_start_token_id", W.BOS)),
            "lm_head_tied": bool(
                self.model.decoder.lm_head.weight.data_ptr()
                == self.model.decoder.transformer.wte.weight.data_ptr()),
        }

    # -- preprocessing --
    def preprocess(self, image_path: str | os.PathLike) -> dict:
        from PIL import Image
        t0 = time.perf_counter()
        image = Image.open(image_path).convert("RGB")
        out = self.processor(images=image, return_tensors="pt")
        pv = out["pixel_values"][0].detach().cpu().numpy().astype(np.float32)
        t_hf = time.perf_counter() - t0
        t0 = time.perf_counter()
        pixels_w = W.preprocess_image(image)
        rows = W.patch_rows(pixels_w)
        t_w = time.perf_counter() - t0
        return {
            "pixel_values_hf": pv,              # (3,224,224) float32
            "pixels_weights": pixels_w,         # (3,224,224) float64
            "patch_rows": rows,                 # (197,768) float64
            "image_size_original": list(image.size),
            "image_mode_original": image.mode,
            "timings": {"preprocess_hf_s": t_hf, "preprocess_weights_s": t_w},
            "processor_class": type(self.processor).__name__,
            "processor_config": {
                "size": str(getattr(self.processor, "size", None)),
                "resample": int(getattr(self.processor, "resample", -1)),
                "image_mean": list(getattr(self.processor, "image_mean", [])),
                "image_std": list(getattr(self.processor, "image_std", [])),
                "do_resize": bool(getattr(self.processor, "do_resize", True)),
                "do_normalize": bool(getattr(self.processor, "do_normalize", True)),
            },
        }


def _to_f32(t) -> np.ndarray:
    return t.detach().cpu().numpy().astype(np.float32)


def _to_f64(t) -> np.ndarray:
    return t.detach().cpu().numpy().astype(np.float64)


# ── native HF capture ───────────────────────────────────────────────────────────────────────────────────────────────

def capture_hf(bundle: HFBundle, image_path: str | os.PathLike, *,
               max_new: int = W.MAX_NEW) -> dict:
    """Run the native HF pipeline and capture all intermediate tensors.

    Returns a dict with:
      pixels (from bundle.preprocess), encoder {patch_embed, embeddings, block_00..11, ln},
      cross_kv {k_00.., v_00..}, generate {ids, scores, text, ...},
      fixed {ids, logits (16,V) f32, input_embeds, self_attn (16,12,768), cross_attn, mlp,
             block_out, ln_f, step_input_ids, ...}, timings.
    """
    torch = bundle.torch
    model = bundle.model
    enc = model.encoder
    dec = model.decoder
    timings: dict[str, float] = {}

    px = bundle.preprocess(image_path)
    timings.update(px["timings"])
    pv = torch.from_numpy(px["pixel_values_hf"]).unsqueeze(0).to(bundle.device)  # (1,3,224,224)

    # ---- encoder hooks ----
    enc_layers = getattr(enc, "layers", None)
    if enc_layers is None:  # transformers 4.x
        enc_layers = enc.encoder.layer
    enc_ln = getattr(enc, "layernorm", None)
    if enc_ln is None:
        enc_ln = enc.layernorm
    n_layers = len(enc_layers)
    enc_cap: dict = {}
    enc_module_names = {
        "embeddings": type(enc.embeddings).__name__,
        "patch_embeddings": type(enc.embeddings.patch_embeddings).__name__,
        "layer": type(enc_layers[0]).__name__,
        "layernorm": type(enc_ln).__name__,
    }

    def _enc_hook(name: str):
        def fn(_m, _i, o):
            t = o[0] if isinstance(o, tuple) else o
            enc_cap[name] = _to_f32(t)
        return fn

    handles = [
        enc.embeddings.register_forward_hook(_enc_hook("embeddings")),
        enc.embeddings.patch_embeddings.register_forward_hook(_enc_hook("patch_embed")),
        enc_ln.register_forward_hook(_enc_hook("ln")),
    ]
    for li in range(n_layers):
        handles.append(enc_layers[li].register_forward_hook(_enc_hook(f"block_{li:02d}")))
    try:
        t0 = time.perf_counter()
        with torch.no_grad():
            enc_out = enc(pixel_values=pv, return_dict=True)
        timings["encoder_hf_s"] = time.perf_counter() - t0
    finally:
        for h in handles:
            h.remove()
    enc_last = enc_out.last_hidden_state.detach()  # (1,197,768)
    enc_capture = {
        "patch_embed": enc_cap["patch_embed"][0].astype(np.float32),      # (196,768)
        "embeddings": enc_cap["embeddings"][0].astype(np.float32),        # (197,768)
        "ln": enc_cap["ln"][0].astype(np.float32),                        # (197,768)
        "block_00": enc_cap["block_00"][0].astype(np.float32),
    }
    for li in range(1, n_layers):
        enc_capture[f"block_{li:02d}"] = enc_cap[f"block_{li:02d}"][0].astype(np.float32)
    enc_capture["last_hidden_equals_ln"] = bool(
        np.array_equal(enc_capture["ln"], _to_f32(enc_out.last_hidden_state[0])))
    enc_capture["shapes"] = {k: list(v.shape) for k, v in enc_capture.items() if isinstance(v, np.ndarray)}

    # ---- native generate (stops at EOS) ----
    t0 = time.perf_counter()
    with torch.no_grad():
        gen = model.generate(
            pixel_values=pv, max_new_tokens=max_new, do_sample=False, num_beams=1,
            return_dict_in_generate=True, output_scores=True)
    timings["generate_hf_s"] = time.perf_counter() - t0
    raw_seq = [int(v) for v in gen.sequences[0].tolist()]
    gen_ids = raw_seq[1:] if raw_seq and raw_seq[0] == W.BOS else raw_seq
    gen_scores = np.stack([_to_f32(s[0]) for s in gen.scores], axis=0) if gen.scores else np.zeros((0, W.VOCAB), np.float32)

    # ---- fixed-16 greedy decode (teacher-forced / incremental, ignoring EOS) with decoder hooks ----
    blocks = dec.transformer.h
    d_layers = len(blocks)
    step_buf: dict = {}
    cross_cap: dict[int, np.ndarray] = {}

    def _mk_self(li):
        def fn(_m, _i, o):
            t = o[0] if isinstance(o, tuple) else o
            step_buf.setdefault("self", {})[li] = _to_f32(t.reshape(-1, t.shape[-1])[-1])
        return fn

    def _mk_cross(li):
        def fn(_m, _i, o):
            t = o[0] if isinstance(o, tuple) else o
            step_buf.setdefault("cross", {})[li] = _to_f32(t.reshape(-1, t.shape[-1])[-1])
        return fn

    def _mk_mlp(li):
        def fn(_m, _i, o):
            t = o[0] if isinstance(o, tuple) else o
            step_buf.setdefault("mlp", {})[li] = _to_f32(t.reshape(-1, t.shape[-1])[-1])
        return fn

    def _mk_block(li):
        def fn(_m, _i, o):
            t = o[0] if isinstance(o, tuple) else o
            step_buf.setdefault("block", {})[li] = _to_f32(t.reshape(-1, t.shape[-1])[-1])
        return fn

    def _mk_cross_c_attn(li):
        def fn(_m, _i, o):
            t = o[0] if isinstance(o, tuple) else o
            if li not in cross_cap:
                cross_cap[li] = _to_f32(t[0])
        return fn

    handles = []
    handles.append(dec.transformer.drop.register_forward_hook(
        lambda _m, _i, o: step_buf.__setitem__("embed", _to_f32(o.reshape(-1, o.shape[-1])[-1]))))
    handles.append(dec.transformer.ln_f.register_forward_hook(
        lambda _m, _i, o: step_buf.__setitem__("ln_f", _to_f32(o.reshape(-1, o.shape[-1])[-1]))))
    for li, blk in enumerate(blocks):
        handles.append(blk.attn.register_forward_hook(_mk_self(li)))
        handles.append(blk.crossattention.register_forward_hook(_mk_cross(li)))
        handles.append(blk.mlp.register_forward_hook(_mk_mlp(li)))
        handles.append(blk.register_forward_hook(_mk_block(li)))
        c_attn = getattr(blk.crossattention, "c_attn", None)
        if c_attn is not None:
            handles.append(c_attn.register_forward_hook(_mk_cross_c_attn(li)))

    fixed_ids: list[int] = []
    step_input_ids: list[int] = []
    logits_steps: list[np.ndarray] = []
    input_embeds: list[np.ndarray] = []
    self_attn: list[np.ndarray] = []
    cross_attn: list[np.ndarray] = []
    mlp_out: list[np.ndarray] = []
    block_out: list[np.ndarray] = []
    ln_f_steps: list[np.ndarray] = []
    past = None
    cur = torch.tensor([[W.BOS]], dtype=torch.long, device=bundle.device)
    t0 = time.perf_counter()
    try:
        with torch.no_grad():
            for s in range(max_new):
                step_buf.clear()
                tok_in = int(cur[0, 0].item())
                out = dec(input_ids=cur, encoder_hidden_states=enc_last, past_key_values=past,
                          use_cache=True, return_dict=True)
                lg = out.logits[0, -1]                      # (V,) f32
                tok = int(torch.argmax(lg).item())
                past = out.past_key_values
                step_input_ids.append(tok_in)
                logits_steps.append(_to_f32(lg))
                fixed_ids.append(tok)
                input_embeds.append(step_buf["embed"])
                self_attn.append(np.stack([step_buf["self"][li] for li in range(d_layers)], axis=0))
                cross_attn.append(np.stack([step_buf["cross"][li] for li in range(d_layers)], axis=0))
                mlp_out.append(np.stack([step_buf["mlp"][li] for li in range(d_layers)], axis=0))
                block_out.append(np.stack([step_buf["block"][li] for li in range(d_layers)], axis=0))
                ln_f_steps.append(step_buf["ln_f"])
                cur = torch.tensor([[tok]], dtype=torch.long, device=bundle.device)
    finally:
        for h in handles:
            h.remove()
    timings["decoder_fixed_hf_s"] = time.perf_counter() - t0

    fixed = {
        "ids": np.asarray(fixed_ids, dtype=np.int64),
        "step_input_ids": np.asarray(step_input_ids, dtype=np.int64),
        "logits": np.stack(logits_steps, axis=0).astype(np.float32),             # (16,50257)
        "input_embeds": np.stack(input_embeds, axis=0).astype(np.float32),       # (16,768)
        "self_attn": np.stack(self_attn, axis=0).astype(np.float32),             # (16,12,768)
        "cross_attn": np.stack(cross_attn, axis=0).astype(np.float32),           # (16,12,768)
        "mlp": np.stack(mlp_out, axis=0).astype(np.float32),                     # (16,12,768)
        "block_out": np.stack(block_out, axis=0).astype(np.float32),             # (16,12,768)
        "ln_f": np.stack(ln_f_steps, axis=0).astype(np.float32),                 # (16,768)
        "cross_kv_hook_available": bool(len(cross_cap) == d_layers),
    }
    if len(cross_cap) == d_layers:
        kv = {}
        for li in range(d_layers):
            out_li = cross_cap[li]                    # (197,1536) f32
            kv[f"k_{li:02d}"] = np.ascontiguousarray(out_li[:, :W.DIM])
            kv[f"v_{li:02d}"] = np.ascontiguousarray(out_li[:, W.DIM:])
        fixed["cross_kv"] = kv
        fixed["cross_kv_source"] = "hook on decoder.transformer.h.<l>.crossattention.c_attn at step 0 (pre head-split, = weights.cross_kv layout)"
    else:
        fixed["cross_kv"] = None

    # ---- texts / sequences ----
    tok = bundle.tokenizer

    def _decode(ids, skip=True):
        return tok.decode([int(v) for v in ids], skip_special_tokens=skip)

    eos_step = next((i for i, t in enumerate(fixed_ids) if t == W.EOS), None)
    gen_eos_step = next((i for i, t in enumerate(gen_ids) if t == W.EOS), None)
    client_len = (eos_step + 1) if eos_step is not None else len(fixed_ids)
    client_ids = fixed_ids[:client_len]
    client_caption_ids = fixed_ids[:eos_step] if eos_step is not None else fixed_ids
    sequences = {
        "hf_generate": {
            "ids": gen_ids,
            "raw_ids_with_bos": raw_seq,
            "n_tokens": len(gen_ids),
            "eos_step": gen_eos_step,
            "ended_with_eos": bool(gen_ids and gen_ids[-1] == W.EOS),
            "text": _decode(gen_ids, skip=True),
            "text_raw": _decode(gen_ids, skip=False),
            "scores_shape": list(gen_scores.shape),
        },
        "fixed16": {
            "ids": fixed_ids,
            "step_input_ids": step_input_ids,
            "eos_step": eos_step,
            "client_ids_truncated_at_first_eos": client_ids,
            "client_caption_ids_before_eos": client_caption_ids,
            "text_raw_all_16": _decode(fixed_ids, skip=False),
            "client_caption": _decode(client_caption_ids, skip=True),
            "client_text_raw": _decode(client_ids, skip=False),
        },
        "consistency": {
            "generate_ids_match_fixed_prefix": bool(gen_ids == fixed_ids[:len(gen_ids)]),
            "generate_stopped_at_first_eos": bool(
                (eos_step is None and len(gen_ids) == max_new)
                or (eos_step is not None and len(gen_ids) == eos_step + 1)),
            "generate_scores_match_fixed_steps": bool(gen_scores.shape[0] == len(gen_ids)),
        },
    }

    return {
        "pixels": px,
        "encoder": enc_capture,
        "encoder_module_names": enc_module_names,
        "encoder_layers": n_layers,
        "decoder_layers": d_layers,
        "generate": {"ids": np.asarray(gen_ids, dtype=np.int64), "scores": gen_scores},
        "fixed": fixed,
        "sequences": sequences,
        "timings": timings,
        "hooks": {
            "encoder": "forward hooks on embeddings, embeddings.patch_embeddings, layers[i], layernorm",
            "decoder": "forward hooks on transformer.drop, h[i].attn, h[i].crossattention, h[i].crossattention.c_attn, "
                       "h[i].mlp, h[i], transformer.ln_f; incremental use_cache=True decode, one token per step",
        },
    }


# ── FP64 reference (weights.py) ─────────────────────────────────────────────────────────────────────────────────────

_STORE_CACHE: dict = {}


def weight_stores():
    """Cached VitGpt2Store pair (loading model.safetensors is ~1.1 GB; reuse across images)."""
    if "encoder" not in _STORE_CACHE:
        _STORE_CACHE["encoder"] = W.VitGpt2Store("encoder")
        _STORE_CACHE["decoder"] = W.VitGpt2Store("decoder")
    return _STORE_CACHE["encoder"], _STORE_CACHE["decoder"]


def clear_weight_stores() -> None:
    _STORE_CACHE.clear()


def run_fp64(rows: np.ndarray, hf_fixed_ids, *, max_new: int = W.MAX_NEW,
             verify_greedy: bool = False) -> dict:
    """Float64 reference from weights.py on the same input rows and the same 16 steps.

    The causal GPT-2 decoder makes the logits at step s depend only on the prefix
    ``[BOS] + tokens[:s]``.  One **teacher-forced** ``weights.decoder_ref`` call on the HF
    fixed-16 sequence therefore yields the FP64 logits on every HF prefix at once (rows 0..15;
    row s is the next-token logits for step s).  Its per-row argmax is the FP64 greedy path:

    * if all 16 argmaxes equal the HF tokens, the FP64 greedy sequence is the HF sequence and
      the same rows are the FP64 own-prefix logits (nothing to recompute);
    * otherwise the first divergent step is located and the FP64 greedy path continues
      step-by-step with ``weights.decoder_ref`` on its own prefixes (slow path, rare);
      ``own_logits`` then differ from ``logits_on_hf_prefix``.

    ``verify_greedy=True`` additionally runs the full step-by-step ``weights.greedy`` rule on
    this image (16 decoder_ref calls, ~10 s on CPU) and asserts it equals the fast path.  The
    reference run enables this on its first image and the test pins it for the airplane image;
    the equivalence is exact up to float64 matmul rounding (~1e-14).
    """
    enc_store, dec_store = weight_stores()
    timings: dict[str, float] = {}

    t0 = time.perf_counter()
    blocks, enc_ln = W.encoder_ref(enc_store, rows)
    patch_embed = rows[1:] @ W.patch_matrix(enc_store) + enc_store.r(
        "encoder.embeddings.patch_embeddings.projection.bias")
    embed = W.embed(enc_store, rows)
    timings["fp64_encoder_s"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    kv = W.cross_kv(dec_store, enc_ln)
    timings["fp64_cross_kv_s"] = time.perf_counter() - t0

    hf_prefix = [int(v) for v in np.asarray(hf_fixed_ids).reshape(-1)][:max_new]
    if len(hf_prefix) != max_new:
        raise ValueError(f"hf_fixed_ids has {len(hf_prefix)} tokens, expected {max_new}")

    # one teacher-forced pass over the HF fixed-16 sequence: row s is step s's next-token logits
    t0 = time.perf_counter()
    full_tokens = [W.BOS] + hf_prefix[: max_new - 1]
    logits_hf = W.decoder_ref(dec_store, enc_ln, full_tokens).astype(np.float64)   # (16, 50257)
    one_pass_ids = [int(np.argmax(logits_hf[s])) for s in range(max_new)]
    stepwise_used = False
    if one_pass_ids == hf_prefix:
        own_ids = list(hf_prefix)
        own_logits = logits_hf
    else:
        stepwise_used = True
        d = next(i for i, (a, b) in enumerate(zip(one_pass_ids, hf_prefix)) if a != b)
        own_ids = list(hf_prefix[:d])
        own_logits_list = [logits_hf[s] for s in range(d)]
        prefix = [W.BOS] + hf_prefix[:d]
        for _ in range(d, max_new):
            lg = W.decoder_ref(dec_store, enc_ln, prefix)[-1].astype(np.float64)
            tok = int(np.argmax(lg))
            own_ids.append(tok)
            own_logits_list.append(lg)
            prefix.append(tok)
        own_logits = np.stack(own_logits_list, axis=0)
    timings["fp64_greedy_decoder_s"] = time.perf_counter() - t0

    greedy_match = None
    if verify_greedy:
        t0 = time.perf_counter()
        greedy_ids = W.greedy(dec_store, enc_ln, max_new=max_new, stop_at_eos=False)
        greedy_match = bool(list(greedy_ids) == own_ids)
        timings["fp64_greedy_fn_verify_s"] = time.perf_counter() - t0
        if not greedy_match:
            raise AssertionError(f"fast FP64 greedy {own_ids} != weights.greedy {list(greedy_ids)}")

    return {
        "patch_embed": patch_embed,
        "embed": embed,
        "blocks": blocks,
        "ln": enc_ln,
        "cross_kv": kv,
        "greedy_ids": own_ids,
        "greedy_ids_match_greedy_fn": greedy_match,
        "greedy_stepwise_used": stepwise_used,
        "one_pass_argmax_ids": one_pass_ids,
        "own_logits": own_logits,
        "logits_on_hf_prefix": logits_hf,
        "logits_on_hf_recomputed": stepwise_used,
        "timings": timings,
    }


# ── comparisons ─────────────────────────────────────────────────────────────────────────────────────────────────────

def compare_references(hf: dict, fp64: dict, *, max_new: int = W.MAX_NEW) -> dict:
    """Per-stage FP64-vs-HF metrics and sequence agreement (reference = HF native)."""
    px = hf["pixels"]
    enc_hf = hf["encoder"]
    fixed = hf["fixed"]
    gen = hf["generate"]
    seqs = hf["sequences"]
    out: dict = {}

    out["pixels_hf_vs_weights"] = M.compare(px["pixel_values_hf"], px["pixels_weights"])
    out["patch_rows_weights_vs_patch_rows"] = {
        "shape": list(px["patch_rows"].shape),
        "note": "weights.patch_rows(weights.preprocess_image(image)); input rows for both references",
    }

    # encoder
    enc_m = {
        "patch_embed": M.compare(enc_hf["patch_embed"], fp64["patch_embed"]),
        "embeddings": M.compare(enc_hf["embeddings"], fp64["embed"]),
        "ln": M.compare(enc_hf["ln"], fp64["ln"]),
        "blocks": {},
    }
    for li in range(len(fp64["blocks"])):
        enc_m["blocks"][f"block_{li:02d}"] = M.compare(enc_hf[f"block_{li:02d}"], fp64["blocks"][li])
    enc_m["worst_block_rel_l2"] = max(v["rel_l2"] for v in enc_m["blocks"].values())
    enc_m["mean_block_rel_l2"] = float(np.mean([v["rel_l2"] for v in enc_m["blocks"].values()]))
    out["encoder_fp64_vs_hf"] = enc_m

    # cross K/V
    kv_m = {"per_layer": {}, "hook_available": bool(fixed.get("cross_kv"))}
    worst = 0.0
    if fixed.get("cross_kv"):
        for li in range(len(fp64["cross_kv"])):
            kh = fixed["cross_kv"][f"k_{li:02d}"]
            vh = fixed["cross_kv"][f"v_{li:02d}"]
            kf, vf = fp64["cross_kv"][li]
            ck, cv = M.compare(kh, kf), M.compare(vh, vf)
            kv_m["per_layer"][f"layer_{li:02d}"] = {"k": ck, "v": cv}
            worst = max(worst, ck["rel_l2"], cv["rel_l2"])
        kv_m["worst_rel_l2"] = worst
        kv_m["mean_rel_l2"] = float(np.mean(
            [m["k"]["rel_l2"] for m in kv_m["per_layer"].values()]
            + [m["v"]["rel_l2"] for m in kv_m["per_layer"].values()]))
        # sanity: HF hook K/V vs enc_ln_hf projected with the weights mapping
        _, dec_store = weight_stores()
        enc_ln_hf = enc_hf["ln"].astype(np.float64)
        formula = {}
        for li in range(len(fp64["cross_kv"])):
            wkv = dec_store.tensor(f"transformer.h.{li}.xattn.kv.weight")
            bkv = dec_store.tensor(f"transformer.h.{li}.xattn.kv.bias")
            kf = enc_ln_hf @ wkv[:W.DIM].T + bkv[:W.DIM]
            vf = enc_ln_hf @ wkv[W.DIM:].T + bkv[W.DIM:]
            formula[f"layer_{li:02d}"] = {
                "k": M.compare(fixed["cross_kv"][f"k_{li:02d}"], kf),
                "v": M.compare(fixed["cross_kv"][f"v_{li:02d}"], vf),
            }
        kv_m["hf_hook_vs_weights_formula_on_hf_ln"] = formula
    out["cross_kv_fp64_vs_hf"] = kv_m

    # logits and tokens: FP64 greedy vs HF fixed-16
    hf_ids = [int(v) for v in fixed["ids"]]
    fp64_ids = list(int(v) for v in fp64["greedy_ids"])
    lr = M.logits_report(fixed["logits"], fp64["logits_on_hf_prefix"],
                         reference_ids=hf_ids, candidate_ids=fp64_ids)
    out["decoder_logits_fp64_vs_hf"] = {
        "reference": "HF native fixed-16 greedy logits (float32)",
        "candidate": "FP64 weights.decoder_ref logits on the HF fixed prefixes (float64)",
        "fp64_prefix_recomputed": bool(fp64["logits_on_hf_recomputed"]),
        **lr,
    }
    out["tokens_fp64_vs_hf"] = M.token_report(hf_ids, fp64_ids)

    # HF native generate vs fixed-16 sanity (same HF model; generate stops at EOS)
    gen_ids = [int(v) for v in gen["ids"]]
    gen_scores = gen["scores"]
    if gen_scores.shape[0] > 0:
        n = min(gen_scores.shape[0], fixed["logits"].shape[0])
        gr = M.logits_report(fixed["logits"][:n], gen_scores[:n], reference_ids=hf_ids[:n], candidate_ids=gen_ids[:n])
        out["hf_generate_scores_vs_fixed_logits"] = {
            "reference": "HF fixed-16 step logits",
            "candidate": "HF model.generate step scores",
            "steps": n,
            "aggregate": gr["aggregate"],
        }
    seqs.setdefault("consistency", {})
    out["tokens_hf_generate_vs_fixed"] = {
        "generate_ids": gen_ids,
        "generate_matches_fixed_prefix": bool(gen_ids == hf_ids[:len(gen_ids)]),
        "generate_stopped_at_first_eos": seqs["consistency"].get("generate_stopped_at_first_eos"),
    }
    return out


# ── saving ──────────────────────────────────────────────────────────────────────────────────────────────────────────

def save_reference(out_dir: str | os.PathLike, record: dict, hf: dict, fp64: dict,
                   metrics: dict, *, run_info: dict | None = None,
                   tokenizer=None, write_meta: bool = True) -> dict:
    """Write one image's activation bundle (npz) and meta.json to ``out_dir``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    px = hf["pixels"]
    np.savez(out / "pixels.npz",
             pixel_values_hf=px["pixel_values_hf"], pixels_weights=px["pixels_weights"],
             patch_rows=px["patch_rows"])

    enc = hf["encoder"]
    enc_arrays = {k: v for k, v in enc.items() if isinstance(v, np.ndarray)}
    np.savez(out / "encoder_hf.npz", **enc_arrays)

    fenc = {"patch_embed": fp64["patch_embed"], "embed": fp64["embed"], "ln": fp64["ln"]}
    for li, b in enumerate(fp64["blocks"]):
        fenc[f"block_{li:02d}"] = np.asarray(b, dtype=np.float64)
    np.savez(out / "encoder_fp64.npz", **fenc)

    if hf["fixed"].get("cross_kv"):
        np.savez(out / "cross_kv_hf.npz", **hf["fixed"]["cross_kv"])
    kvf = {}
    for li, (k, v) in enumerate(fp64["cross_kv"]):
        kvf[f"k_{li:02d}"] = np.asarray(k, dtype=np.float64)
        kvf[f"v_{li:02d}"] = np.asarray(v, dtype=np.float64)
    np.savez(out / "cross_kv_fp64.npz", **kvf)

    fixed = hf["fixed"]
    np.savez(out / "decoder_hf.npz",
             generated_ids=fixed["ids"], step_input_ids=fixed["step_input_ids"],
             logits=fixed["logits"], input_embeds=fixed["input_embeds"],
             self_attn=fixed["self_attn"], cross_attn=fixed["cross_attn"],
             mlp=fixed["mlp"], block_out=fixed["block_out"], ln_f=fixed["ln_f"])

    np.savez(out / "decoder_fp64.npz",
             greedy_ids=np.asarray(fp64["greedy_ids"], dtype=np.int64),
             logits_on_hf_prefix=fp64["logits_on_hf_prefix"].astype(np.float64),
             logits_own_prefix=fp64["own_logits"].astype(np.float64))

    save_s = time.perf_counter() - t0

    hf_ids = [int(v) for v in fixed["ids"]]
    fp64_ids = [int(v) for v in fp64["greedy_ids"]]
    eos_step = next((i for i, t in enumerate(hf_ids) if t == W.EOS), None)
    fp64_eos_step = next((i for i, t in enumerate(fp64_ids) if t == W.EOS), None)
    timings = {**hf["timings"], **fp64["timings"], "save_s": save_s}
    timings["total_s"] = float(sum(timings.values()))

    meta = {
        "schema": "medveil-vitgpt2-reference-image/v1",
        "image": {k: record.get(k) for k in (
            "id", "split", "content_tag", "content_subtag", "source", "path", "sha256", "bytes",
            "width", "height", "license")},
        "run_info": run_info or {},
        "arrays": {
            "pixels.npz": ["pixel_values_hf (3,224,224) f32", "pixels_weights (3,224,224) f64",
                           "patch_rows (197,768) f64"],
            "encoder_hf.npz": ["patch_embed (196,768) f32", "embeddings (197,768) f32",
                               "block_00..block_11 (197,768) f32", "ln (197,768) f32"],
            "encoder_fp64.npz": ["patch_embed (196,768) f64", "embed (197,768) f64",
                                 "block_00..block_11 (197,768) f64", "ln (197,768) f64"],
            "cross_kv_hf.npz": ["k_00..k_11 (197,768) f32", "v_00..v_11 (197,768) f32"],
            "cross_kv_fp64.npz": ["k_00..k_11 (197,768) f64", "v_00..v_11 (197,768) f64"],
            "decoder_hf.npz": ["generated_ids (16,) i64", "step_input_ids (16,) i64",
                               "logits (16,50257) f32", "input_embeds (16,768) f32",
                               "self_attn (16,12,768) f32", "cross_attn (16,12,768) f32",
                               "mlp (16,12,768) f32", "block_out (16,12,768) f32", "ln_f (16,768) f32"],
            "decoder_fp64.npz": ["greedy_ids (16,) i64", "logits_on_hf_prefix (16,50257) f64",
                                 "logits_own_prefix (16,50257) f64"],
        },
        "tensor_conventions": {
            "patch_embed": "ViT conv output before CLS/position; HF shape (1,196,768) squeezed",
            "embeddings": "pre-block input, CLS + patches + position (197,768)",
            "block_XX": "post-residual block output (197,768)",
            "ln": "final encoder LayerNorm output (197,768)",
            "cross_kv": "GPT-2 cross attention K/V before head split, official head order (197,768); "
                        "HF from crossattention.c_attn split [:, :768] / [:, 768:]",
            "decoder_step": "incremental greedy step s: step_input_ids[s] is fed (BOS at s=0, then "
                            "generated_ids[s-1]); self_attn/cross_attn/mlp are the module outputs "
                            "(pre-residual deltas) for the new token; block_out is post-residual; "
                            "after_self = block_in + self_attn, after_cross = after_self + cross_attn, "
                            "block_out = after_cross + mlp, block_in = input_embeds for layer 0 else "
                            "previous layer's block_out; ln_f is the final decoder LayerNorm output "
                            "before the tied LM head.",
            "logits": "all 50257 vocabulary logits for the next token at each step",
        },
        "sequences": hf["sequences"],
        "sequences_fp64": {
            "greedy_ids": fp64_ids,
            "eos_step": fp64_eos_step,
            "client_ids_truncated_at_first_eos": fp64_ids[:(fp64_eos_step + 1) if fp64_eos_step is not None else len(fp64_ids)],
            "caption": tokenizer.decode(
                [int(v) for v in (fp64_ids[:fp64_eos_step] if fp64_eos_step is not None else fp64_ids)],
                skip_special_tokens=True) if tokenizer is not None else "",
            "text_raw_all_16": tokenizer.decode([int(v) for v in fp64_ids], skip_special_tokens=False)
            if tokenizer is not None else "",
            "greedy_stepwise_used": fp64["greedy_stepwise_used"],
            "one_pass_argmax_ids": fp64["one_pass_argmax_ids"],
            "greedy_verified_against_weights_greedy": fp64["greedy_ids_match_greedy_fn"],
            "logits_on_hf_prefix_recomputed": fp64["logits_on_hf_recomputed"],
        },
        "metrics": metrics,
        "timings_s": timings,
        "encoder_hf_blocks": hf.get("encoder_layers"),
        "decoder_hf_layers": hf.get("decoder_layers"),
        "hooks": hf.get("hooks"),
        "processor": {"class": px["processor_class"], "config": px["processor_config"]},
    }

    if write_meta:
        (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    return meta


def sanitized_entry(record: dict, meta: dict) -> dict:
    """Sanitized summary entry for results/ (no raw tensors, no absolute private paths)."""
    m = meta["metrics"]
    seq = meta["sequences"]
    seq64 = meta["sequences_fp64"]
    enc = m["encoder_fp64_vs_hf"]
    kv = m["cross_kv_fp64_vs_hf"]
    lr = m["decoder_logits_fp64_vs_hf"]
    return {
        "id": record["id"],
        "split": record["split"],
        "content_tag": record["content_tag"],
        "content_subtag": record["content_subtag"],
        "source": record["source"],
        "sha256": record["sha256"],
        "width": record.get("width"),
        "height": record.get("height"),
        "caption_hf_generate": seq["hf_generate"]["text"],
        "hf_generate_ids": seq["hf_generate"]["ids"],
        "hf_generate_eos_step": seq["hf_generate"]["eos_step"],
        "fixed16_ids": seq["fixed16"]["ids"],
        "fixed16_eos_step": seq["fixed16"]["eos_step"],
        "fixed16_client_caption": seq["fixed16"]["client_caption"],
        "fp64_greedy_ids": seq64["greedy_ids"],
        "fp64_eos_step": seq64["eos_step"],
        "fp64_caption": seq64["caption"],
        "fp64_greedy_stepwise_used": seq64["greedy_stepwise_used"],
        "fp64_greedy_verified_against_weights_greedy": seq64["greedy_verified_against_weights_greedy"],
        "tokens_fp64_vs_hf": {
            "first_divergence": m["tokens_fp64_vs_hf"]["first_divergence"],
            "equal": m["tokens_fp64_vs_hf"]["equal"],
            "common_prefix_len": m["tokens_fp64_vs_hf"]["common_prefix_len"],
        },
        "fp64_vs_hf": {
            "pixels": _brief(m["pixels_hf_vs_weights"]),
            "encoder_patch_embed": _brief(enc["patch_embed"]),
            "encoder_embeddings": _brief(enc["embeddings"]),
            "encoder_block_rel_l2": [enc["blocks"][f"block_{li:02d}"]["rel_l2"] for li in range(12)],
            "encoder_block_max_abs": [enc["blocks"][f"block_{li:02d}"]["max_abs"] for li in range(12)],
            "encoder_ln": _brief(enc["ln"]),
            "encoder_worst_block_rel_l2": enc["worst_block_rel_l2"],
            "cross_kv_worst_rel_l2": kv.get("worst_rel_l2"),
            "cross_kv_mean_rel_l2": kv.get("mean_rel_l2"),
            "cross_kv_hook_available": kv.get("hook_available", False),
            "logits": {
                "mean_rel_l2": lr["aggregate"]["mean_rel_l2"],
                "max_rel_l2": lr["aggregate"]["max_rel_l2"],
                "mean_max_abs": lr["aggregate"]["mean_max_abs"],
                "max_max_abs": lr["aggregate"]["max_max_abs"],
                "top1_agreement": lr["aggregate"]["top1_agreement"],
                "mean_top5_overlap": lr["aggregate"]["mean_top5_overlap"],
                "mean_margin_reference": lr["aggregate"]["mean_margin_reference"],
                "mean_margin_candidate": lr["aggregate"]["mean_margin_candidate"],
                "first_divergence": lr["aggregate"].get("first_divergence"),
                "per_step_rel_l2": [s["rel_l2"] for s in lr["per_step"]],
                "per_step_max_abs": [s["max_abs"] for s in lr["per_step"]],
                "per_step_top1_agree": [s["top1_agree"] for s in lr["per_step"]],
                "per_step_top5_overlap": [s["top5_overlap"] for s in lr["per_step"]],
            },
        },
        "hf_generate_vs_fixed": {
            "generate_ids_match_fixed_prefix": seq["consistency"]["generate_ids_match_fixed_prefix"],
            "generate_stopped_at_first_eos": seq["consistency"]["generate_stopped_at_first_eos"],
            "scores_vs_fixed_mean_rel_l2": m.get("hf_generate_scores_vs_fixed_logits", {}).get(
                "aggregate", {}).get("mean_rel_l2"),
            "scores_vs_fixed_max_rel_l2": m.get("hf_generate_scores_vs_fixed_logits", {}).get(
                "aggregate", {}).get("max_rel_l2"),
        },
        "timings_s": {k: round(float(v), 4) for k, v in meta["timings_s"].items()},
    }


def _brief(c: dict) -> dict:
    return {"max_abs": c["max_abs"], "rmse": c["rmse"], "rel_l2": c["rel_l2"],
            "rel_linf": c["rel_linf"], "cosine": c["cosine"]}


# ── one-image pipeline ───────────────────────────────────────────────────────────────────────────────────────────────

def run_image(record: dict, image_path: str | os.PathLike, bundle: HFBundle, *,
              max_new: int = W.MAX_NEW, out_dir: str | os.PathLike | None = None,
              run_info: dict | None = None, verify_greedy: bool = False) -> dict:
    """Full HF + FP64 reference for one frozen image; optionally saves the bundle."""
    hf = capture_hf(bundle, image_path, max_new=max_new)
    fp64 = run_fp64(hf["pixels"]["patch_rows"], hf["fixed"]["ids"], max_new=max_new,
                    verify_greedy=verify_greedy)
    metrics = compare_references(hf, fp64, max_new=max_new)
    meta = None
    if out_dir is not None:
        meta = save_reference(out_dir, record, hf, fp64, metrics, run_info=run_info,
                              tokenizer=bundle.tokenizer)
        meta["_entry"] = sanitized_entry(record, meta)
    return {"hf": hf, "fp64": fp64, "metrics": metrics, "meta": meta}


# ── polynomial / fake-approximation reference (Perseus plaintext mirror) ────────────────────────────────────────────
#
# Perseus runs every nonlinearity as a calibrated polynomial/iterative approximation; its
# ``examples/gpt2/ref.py`` mirrors those approximations in float64 so that FHE noise and
# approximation error stay separable.  The functions below apply that same mirror to the
# ViT-GPT2 graph at the sites named by Perseus-format configs: the encoder config from
# ``configs/encoder_configs.json`` (norm/softmax/softgelu keys ``transformer.h.{b}.ln_1``,
# ``.ln_2``, ``.attn``, ``.mlp.act``, ``transformer.ln_f``) and the decoder config from
# ``configs/decoder_configs.json`` (same plus ``.ln_x`` and ``.xattn`` for the cross-attention
# block).  A site without a config entry (or outside ``sites``) runs the exact float64
# function, so partial configs and ablations work.
#
# What is modelled: the numerical approximation each site applies (norm: Remez/Chebyshev +
# Newton inverse-sqrt with calibrated centering; softmax: THOR exp + Goldschmidt; GELU: THOR
# composite / Chebyshev; argmax: CutMax).  What is not modelled: CKKS noise, levels,
# bootstraps, packing/padding (the ciphertext layout is the encoder/decoder ports' business).
# The plaintext mirror is algebraically equivalent to the folded weight conventions
# (``lnf_fold``, folded ``ln_1``/``ln_2`` shifts): folding only saves ciphertext products.
#
# ``approx_reference`` runs the graph; ``approx_report`` compares it against the exact FP64
# reference (weights.py) at the same prefixes.  See ``results/approx_reference.md`` once
# calib-dev's configs are fitted on the frozen calibration split.

def _perseus_mirror():
    """Lazily import Perseus' plaintext polynomial mirror (pure numpy; no _pc session)."""
    try:
        from perseus.impl import poly as P
        from perseus.impl.poly import NumpyOps
        from perseus.examples.gpt2 import ref as REF
    except Exception as e:  # pragma: no cover - environment dependent
        raise ImportError(f"Perseus plaintext mirror unavailable: {type(e).__name__}: {e}") from e
    return NumpyOps(), P, REF


def _approx_load_configs(cfg):
    """Load Perseus-format configs (path/str) or pass an already parsed Configs through."""
    if cfg is None or isinstance(cfg, (str, os.PathLike)):
        from perseus.impl.config import load_configs
        return load_configs(str(cfg)) if cfg is not None else None
    return cfg


def _configure_mirror_env(enc_cfg, dec_cfg) -> dict:
    """Set the Perseus mirror switches implied by the configs (same switches the runtime reads).

    * ``SM_CHEB_GS=1`` when the configs carry ``recip_iters_cheb`` / ``recip_targets`` (the
      Chebyshev-scaled Goldschmidt rounds; `perseus.impl.config.SoftmaxCfg`).
    * ``LN_CHEB=1`` so norm sites with ``cheb_coeffs`` use the Chebyshev seed + Newton path.
    * ``SM_GS_FIRST=1`` (the configs' ``gs_iters_first`` is 0, so this is a no-op for them).
    Values already set by the caller are respected and returned.
    """
    softmax_cfgs = []
    for c in (enc_cfg, dec_cfg):
        if c is not None:
            softmax_cfgs.extend(c.softmax.values())
    os.environ.setdefault("LN_CHEB", "1")
    os.environ.setdefault("SM_GS_FIRST", "1")
    if any(getattr(s, "recip_iters_cheb", ()) for s in softmax_cfgs):
        os.environ["SM_CHEB_GS"] = "1"
    return {k: os.environ.get(k) for k in ("SM_CHEB_GS", "LN_CHEB", "SM_GS_FIRST")}


def _as_rows(source) -> np.ndarray:
    """Accept frozen image rows (197,768), pixels (3,224,224), or an image path."""
    if isinstance(source, np.ndarray):
        if source.shape == (W.T_VISUAL, W.DIM):
            return source.astype(np.float64)
        if source.shape == (3, W.IMG, W.IMG):
            return W.patch_rows(source)
        raise ValueError(f"unsupported array shape {source.shape}")
    s = os.fspath(source)
    if s.lower().endswith((".npy",)):
        a = np.load(s)
        return _as_rows(a)
    return W.image_rows(s)


def _ln_exact(x, gamma, beta, eps):
    mu = x.mean(axis=-1, keepdims=True)
    c = x - mu
    return c / np.sqrt((c * c).mean(axis=-1, keepdims=True) + eps) * gamma + beta


def _gelu_erf(x):
    """ViT's ``hidden_act: gelu`` = exact erf GELU (weights.exact_blocks uses scipy erf)."""
    from scipy.special import erf
    x = np.asarray(x, dtype=np.float64)
    return 0.5 * x * (1.0 + erf(x / np.sqrt(2.0)))


class _ApproxState:
    def __init__(self, enc_cfg, dec_cfg, sites, use_cutmax, kc1_exact=False):
        self.enc_cfg = enc_cfg
        self.dec_cfg = dec_cfg
        self.sites = set(sites)
        self.use_cutmax = bool(use_cutmax)
        # diagnostic only: the BOS step (kc=1) has a trivially exact softmax of 1.0; the faithful
        # mirror runs the configured THOR/reciprocal there too.  kc1_exact=True replaces just
        # that row with the exact value so the remaining approximation error can be separated.
        self.kc1_exact = bool(kc1_exact)
        self.ops, self.P, self.REF = _perseus_mirror()
        self.counts = {"enc": {"norm": 0, "softmax": 0, "gelu": 0},
                       "dec": {"norm": 0, "softmax": 0, "gelu": 0},
                       "cutmax": 0}
        self.oob: dict = {"enc": {}, "dec": {}}
        self.mirror_env = _configure_mirror_env(enc_cfg, dec_cfg)

    # -- out-of-band bookkeeping (same criteria as calibration.validate_*) --
    def _slot(self, where: str, kind: str, site: str) -> dict:
        d = self.oob[where].get(site)
        if d is None:
            d = {"kind": kind, "n": 0, "oob": 0}
            self.oob[where][site] = d
        return d

    def record_norm(self, where: str, site: str, z: np.ndarray, lo: float, hi: float) -> None:
        d = self._slot(where, "norm", site)
        z = np.asarray(z, dtype=np.float64).reshape(-1)
        d["n"] += int(z.size)
        d["oob"] += int(((z < lo) | (z > hi)).sum())
        d["min"] = min(d.get("min", float("inf")), float(z.min()))
        d["max"] = max(d.get("max", float("-inf")), float(z.max()))
        d["band"] = [float(lo), float(hi)]

    def record_gelu(self, where: str, site: str, u: np.ndarray, xmax: float) -> None:
        d = self._slot(where, "gelu", site)
        a = np.abs(np.asarray(u, dtype=np.float64)).reshape(-1)
        d["n"] += int(a.size)
        d["oob"] += int((a > xmax).sum())
        d["max_abs"] = max(d.get("max_abs", 0.0), float(a.max()))
        d["xmax"] = float(xmax)

    def record_softmax(self, where: str, site: str, scores: np.ndarray, lo: float, hi: float) -> None:
        d = self._slot(where, "softmax", site)
        s = np.asarray(scores, dtype=np.float64).reshape(-1)
        d["n"] += int(s.size)
        d["oob"] += int(((s < lo) | (s > hi)).sum())
        d["min"] = min(d.get("min", float("inf")), float(s.min()))
        d["max"] = max(d.get("max", float("-inf")), float(s.max()))
        d["clip"] = [float(lo), float(hi)]

    def take_oob(self, where: str) -> dict:
        """Summarize and clear one half's out-of-band stats."""
        raw = self.oob.get(where, {})
        self.oob[where] = {}
        per = {}
        agg = {"n": 0, "oob": 0}
        by_kind: dict = {}
        for site, d in sorted(raw.items()):
            n, k = int(d["n"]), int(d["oob"])
            e = {"kind": d["kind"], "n": n, "oob": k, "oob_ratio": float(k / max(n, 1))}
            if d["kind"] == "norm":
                e.update({"z_min": d.get("min"), "z_max": d.get("max"), "band": d.get("band")})
            elif d["kind"] == "gelu":
                e.update({"max_abs": d.get("max_abs"), "xmax": d.get("xmax"),
                          "max_ratio": float(d["max_abs"] / d["xmax"]) if d.get("xmax") else None})
            else:
                e.update({"score_min": d.get("min"), "score_max": d.get("max"), "clip": d.get("clip")})
            per[site] = e
            agg["n"] += n
            agg["oob"] += k
            b = by_kind.setdefault(d["kind"], {"n": 0, "oob": 0, "sites": 0})
            b["n"] += n
            b["oob"] += k
            b["sites"] += 1
        for b in by_kind.values():
            b["oob_ratio"] = float(b["oob"] / max(b["n"], 1))
        agg["oob_ratio"] = float(agg["oob"] / max(agg["n"], 1))
        agg["by_kind"] = by_kind
        return {"aggregate": agg, "per_site": per}

    def site_counts(self) -> dict:
        ec, dc = self.enc_cfg, self.dec_cfg
        return {
            "enabled": sorted(self.sites),
            "mirror_env": dict(self.mirror_env),
            "enc": dict(self.counts["enc"]),
            "dec": dict(self.counts["dec"]),
            "cutmax": self.counts["cutmax"],
            "config_keys": {
                "enc": None if ec is None else {"norm": len(ec.norm), "softmax": len(ec.softmax),
                                                "gelu": len(ec.gelu), "cutmax": ec.cutmax is not None},
                "dec": None if dc is None else {"norm": len(dc.norm), "softmax": len(dc.softmax),
                                                "gelu": len(dc.gelu), "cutmax": dc.cutmax is not None},
            },
        }


def _approx_ln(st: _ApproxState, x, cfg, gamma, beta, positions, eps, where: str,
               site: str | None = None):
    """LayerNorm with the Remez/Chebyshev+Newton inverse-sqrt (mirrors gpt2/ref.layer_norm_ref).

    Out-of-band bookkeeping uses the calibration criterion: z = c_eff_sq(pos) * var(x) is out
    of band outside [cheb_lo, cheb_hi] (``calibration.validate_norms``).
    """
    x = np.asarray(x, dtype=np.float64)
    if cfg is None or "norm" not in st.sites:
        return _ln_exact(x, gamma, beta, eps)
    st.counts[where]["norm"] += 1
    T = x.shape[0]
    c2 = np.asarray([cfg.c_eff_sq(int(p)) for p in positions], dtype=np.float64).reshape(T, 1)
    xs = np.sqrt(c2) * x
    centered = xs - xs.mean(axis=-1, keepdims=True)
    z = (centered * centered).mean(axis=-1)                 # c2 * var(x); the calibration z
    if site is not None:
        st.record_norm(where, site, z, cfg.cheb_lo, cfg.cheb_hi)
    var = z.reshape(T, 1) + cfg.epsilon * c2
    ln_cheb = os.environ.get("LN_CHEB", "1") not in ("", "0")
    if cfg.cheb_coeffs and ln_cheb:
        init = st.P.eval_chebyshev(st.ops, var, cfg.cheb_coeffs, cfg.cheb_lo, cfg.cheb_hi)
        inv = st.P.inv_sqrt_newton_d2(st.ops, var, init, cfg.cheb_nr_iters,
                                      1.0 / (cfg.inv_out_scale ** 2))
    elif cfg.method == "remez":
        init = st.P.eval_remez_31(st.ops, var, cfg.Ncoeffs, cfg.Dcoeffs, cfg.lin_alpha,
                                  cfg.lin_beta, cfg.gs_iters)
        inv = st.P.inv_sqrt_newton(st.ops, var, init, cfg.nr_iters, 1.0 / (cfg.inv_out_scale ** 2))
    else:
        init = st.P.eval_taylor_inv_sqrt(st.ops, var, st.P.taylor_inv_sqrt_coeffs(cfg.taylor_z0),
                                         cfg.taylor_z0)
        inv = st.P.inv_sqrt_newton(st.ops, var, init, cfg.nr_iters, 1.0)
    return centered * inv * (gamma * cfg.descale) + beta


def _approx_gelu(st: _ApproxState, u, cfg, exact_fn, where: str, site: str | None = None):
    """GELU with the fitted THOR composite / Chebyshev series (mirrors gpt2/ref.gelu_ref).

    Out-of-band: |u| > xmax (the fitted series domain).
    """
    u = np.asarray(u, dtype=np.float64)
    if cfg is None or "gelu" not in st.sites:
        return exact_fn(u)
    st.counts[where]["gelu"] += 1
    if getattr(cfg, "blocks", ()):
        perm = np.asarray(cfg.perm, dtype=np.int64)
        nch = len(perm) // len(cfg.blocks)
        out = np.empty_like(u)
        for m, blk in enumerate(cfg.blocks):
            idx = perm[m * nch:(m + 1) * nch]
            out[:, idx] = st.REF.gelu_ref(u[:, idx], blk)
        return out
    xmax = float(getattr(cfg, "xmax", 0.0) or 0.0)
    if site is not None and xmax > 0.0:
        st.record_gelu(where, site, u, xmax)
    return st.REF.gelu_ref(u, cfg)


def _softmax_head(st: _ApproxState, scores, scfg, where: str, head: int | None,
                  site: str | None = None):
    """Per-head softmax of ``scores`` (Tq, Tk); exact or Perseus THOR approximation.

    Out-of-band: raw scores outside [clip_lo, clip_hi] (``calibration.validate_softmax``).
    """
    if scfg is None or "softmax" not in st.sites:
        e = np.exp(scores - scores.max(axis=-1, keepdims=True))
        return e / e.sum(axis=-1, keepdims=True)
    if site is not None:
        st.record_softmax(where, site, scores, float(scfg.clip_lo), float(scfg.clip_hi))
    ref_keys = getattr(scfg, "ref_keys", ())
    if ref_keys:
        if head is None or head >= len(ref_keys):
            raise ValueError(f"softmax config has {len(ref_keys)} ref_keys but head {head} was requested")
        return st.REF.softmax_ref(scores, scfg, scores.shape[-1], head=head)
    return st.REF.softmax_ref(scores, scfg, scores.shape[-1], head=None)


def _attn_block(st: _ApproxState, q, k, v, scfg, where: str, site: str | None = None):
    """Bidirectional attention over (Tq,768)/(Tk,768)/(Tk,768): heads contiguous (HF order)."""
    H, dh = W.HEADS, W.HEAD_DIM
    Tk = k.shape[0]
    out = np.zeros_like(q)
    approx = scfg is not None and "softmax" in st.sites
    if approx:
        st.counts[where]["softmax"] += 1
    for h in range(H):
        sl = slice(h * dh, (h + 1) * dh)
        sc = (q[:, sl] @ k[:, sl].T) / math.sqrt(dh)
        p = (_softmax_head(st, sc, scfg, where, h, site) if approx
             else _softmax_head(st, sc, None, where, None))
        out[:, sl] = p @ v[:, sl]
    return out


def _self_attn_causal(st: _ApproxState, q, k, v, scfg, where: str, site: str | None = None):
    """Causal self-attention for a teacher-forced prefix; approximation uses the decode rule:
    query position t sees kc = t + 1 keys (Perseus decode)."""
    H, dh = W.HEADS, W.HEAD_DIM
    T = q.shape[0]
    out = np.zeros_like(q)
    approx = (scfg is not None and "softmax" in st.sites
              and not (st.kc1_exact and T == 1))
    if approx:
        st.counts[where]["softmax"] += 1
    for h in range(H):
        sl = slice(h * dh, (h + 1) * dh)
        sc = (q[:, sl] @ k[:, sl].T) / math.sqrt(dh)
        if approx:
            p = np.zeros((T, T))
            for t in range(T):
                p[t, :t + 1] = _softmax_head(st, sc[t, :t + 1], scfg, where, h, site)
            out[:, sl] = p @ v[:, sl]
        else:
            mask = np.triu(np.full((T, T), -np.inf), 1)
            e = np.exp(sc + mask - (sc + mask).max(axis=-1, keepdims=True))
            p = e / e.sum(axis=-1, keepdims=True)
            out[:, sl] = p @ v[:, sl]
    return out


def _approx_cross_kv(dec_store, enc_out):
    """Cross-attention K/V for every decoder layer from an encoder output (exact linear)."""
    t = dec_store.tensor
    out = []
    for b in range(dec_store.n_layers):
        w = t(f"transformer.h.{b}.xattn.kv.weight")
        bi = t(f"transformer.h.{b}.xattn.kv.bias")
        out.append((enc_out @ w[:W.DIM].T + bi[:W.DIM], enc_out @ w[W.DIM:].T + bi[W.DIM:]))
    return out


def _approx_encoder(st: _ApproxState, enc_store, rows):
    """ViT encoder with the configured approximations; returns (final LN (197,768), block outputs)."""
    t = enc_store.tensor
    cfg = st.enc_cfg
    x = W.embed(enc_store, rows)
    positions = np.arange(W.T_VISUAL)
    blocks = []
    for b in range(enc_store.n_layers):
        nm = W._block_names(b)
        base = f"transformer.h.{b}"
        h = _approx_ln(st, x, cfg.norm.get(base + ".ln_1") if cfg else None,
                       t(nm["ln1_w"]), t(nm["ln1_b"]), positions, W.ENC_LN_EPS, "enc",
                       site=base + ".ln_1")
        q, k, v = np.split(h @ t(nm["qkv_w"]).T + t(nm["qkv_b"]), 3, axis=1)
        o = _attn_block(st, q, k, v, cfg.softmax.get(base + ".attn") if cfg else None, "enc",
                        site=base + ".attn")
        x = x + o @ t(nm["out_w"]).T + t(nm["out_b"])
        h = _approx_ln(st, x, cfg.norm.get(base + ".ln_2") if cfg else None,
                       t(nm["ln2_w"]), t(nm["ln2_b"]), positions, W.ENC_LN_EPS, "enc",
                       site=base + ".ln_2")
        u = h @ t(nm["up_w"]).T + t(nm["up_b"])
        u = _approx_gelu(st, u, cfg.gelu.get(base + ".mlp.act") if cfg else None, _gelu_erf, "enc",
                         site=base + ".mlp.act")
        x = x + u @ t(nm["down_w"]).T + t(nm["down_b"])
        blocks.append(x.copy())
    ln = _approx_ln(st, x, cfg.norm.get("transformer.ln_f") if cfg else None,
                    t("transformer.ln_f.weight"), t("transformer.ln_f.bias"),
                    positions, W.ENC_LN_EPS, "enc", site="transformer.ln_f")
    return ln, blocks


def _approx_decoder_logits(st: _ApproxState, dec_store, enc_out, tokens, kv=None):
    """Teacher-forced GPT-2 decoder with cross attention; returns (T, 50257) logits."""
    t = dec_store.tensor
    cfg = st.dec_cfg
    tokens = [int(v) for v in tokens]
    T = len(tokens)
    x = t("transformer.wte.weight")[tokens] + t("transformer.wpe.weight")[:T]
    positions = np.arange(T)
    if kv is None:
        kv = _approx_cross_kv(dec_store, enc_out)
    for b in range(dec_store.n_layers):
        nm = W._block_names(b)
        base = f"transformer.h.{b}"
        h = _approx_ln(st, x, cfg.norm.get(base + ".ln_1") if cfg else None,
                       t(nm["ln1_w"]), t(nm["ln1_b"]), positions, W.DEC_LN_EPS, "dec",
                       site=base + ".ln_1")
        q, k, v = np.split(h @ t(nm["qkv_w"]).T + t(nm["qkv_b"]), 3, axis=1)
        o = _self_attn_causal(st, q, k, v, cfg.softmax.get(base + ".attn") if cfg else None, "dec",
                              site=base + ".attn")
        x = x + o @ t(nm["out_w"]).T + t(nm["out_b"])
        h = _approx_ln(st, x, cfg.norm.get(base + ".ln_x") if cfg else None,
                       t(base + ".ln_x.weight"), t(base + ".ln_x.bias"),
                       positions, W.DEC_LN_EPS, "dec", site=base + ".ln_x")
        q = h @ t(base + ".xattn.q.weight").T + t(base + ".xattn.q.bias")
        K, V = kv[b]
        o = _attn_block(st, q, K, V, cfg.softmax.get(base + ".xattn") if cfg else None, "dec",
                        site=base + ".xattn")
        x = x + o @ t(base + ".xattn.c_proj.weight").T + t(base + ".xattn.c_proj.bias")
        h = _approx_ln(st, x, cfg.norm.get(base + ".ln_2") if cfg else None,
                       t(nm["ln2_w"]), t(nm["ln2_b"]), positions, W.DEC_LN_EPS, "dec",
                       site=base + ".ln_2")
        u = h @ t(nm["up_w"]).T + t(nm["up_b"])
        u = _approx_gelu(st, u, cfg.gelu.get(base + ".mlp.act") if cfg else None, W.gelu_new, "dec",
                         site=base + ".mlp.act")
        x = x + u @ t(nm["down_w"]).T + t(nm["down_b"])
    h = _approx_ln(st, x, cfg.norm.get("transformer.ln_f") if cfg else None,
                   t("transformer.ln_f.weight"), t("transformer.ln_f.bias"),
                   positions, W.DEC_LN_EPS, "dec", site="transformer.ln_f")
    return h @ t("transformer.wte.weight").T


def _approx_argmax(st: _ApproxState, logits) -> int:
    """Argmax with Perseus CutMax when the decoder config carries a cutmax section."""
    cfg = st.dec_cfg
    if st.use_cutmax and cfg is not None and cfg.cutmax is not None:
        st.counts["cutmax"] += 1
        return int(np.argmax(st.REF.cutmax_ref(np.asarray(logits, dtype=np.float64), cfg.cutmax)))
    return int(np.argmax(logits))


def _text_of(tokenizer, ids) -> str:
    if tokenizer is None:
        return ""
    return tokenizer.decode([int(v) for v in ids], skip_special_tokens=True)


def _approx_decode_greedy(st: _ApproxState, dec_store, enc_ln, kv, max_new: int,
                          stop_at_eos: bool = False):
    """Greedy decode on the approximate graph; returns (tokens, logits rows, cutmax rows)."""
    tokens: list[int] = []
    logits_rows: list[np.ndarray] = []
    prefix = [W.BOS]
    for _ in range(max_new):
        lg = _approx_decoder_logits(st, dec_store, enc_ln, prefix, kv=kv)[-1]
        tok = _approx_argmax(st, lg)
        tokens.append(tok)
        logits_rows.append(lg)
        prefix.append(tok)
        if stop_at_eos and tok == W.EOS:
            break
    return tokens, np.stack(logits_rows, axis=0)


def _approx_decode_prefix(st: _ApproxState, dec_store, enc_ln, kv, hf_tokens, max_new: int):
    """Teacher-force the given fixed tokens (one decoder pass); returns (argmax tokens, logits)."""
    pre = [int(v) for v in hf_tokens][:max_new]
    if len(pre) != max_new:
        raise ValueError(f"prefix_tokens needs {max_new} tokens, got {len(pre)}")
    logits = _approx_decoder_logits(st, dec_store, enc_ln, [W.BOS] + pre[: max_new - 1], kv=kv)
    tokens = [int(np.argmax(logits[s])) for s in range(max_new)]
    return tokens, logits


def _cutmax_stats(rows, cutmax_cfg, st: _ApproxState) -> dict:
    """CutMax behaviour on the approx-greedy logit rows: argmax fidelity and band check.

    The band check mirrors ``calibration.cutmax_band_oob`` (scaled normalisers): per iteration the
    un-widened sum of squared centred scaled logits against the fitted band top 1/x_scale, and the
    final sum against 1/sum_scale.
    """
    rows = np.asarray(rows, dtype=np.float64)
    n = rows.shape[1]
    hits = 0
    for r in rows:
        z = st.REF.cutmax_ref(r, cutmax_cfg)
        hits += int(int(np.argmax(z)) == int(np.argmax(r)))
    x = rows * float(cutmax_cfg.entry_scale)
    per = []
    for i, it in enumerate(cutmax_cfg.iters):
        d = x - x.mean(axis=1, keepdims=True)
        S2 = (d * d).sum(axis=1)
        hi = 1.0 / float(it.x_scale)
        per.append({"iter": i, "max": float(S2.max()), "band_top": float(hi),
                    "max_ratio": float(S2.max() / hi), "frac_over": float((S2 > hi).mean())})
        f = st.P.inv_sqrt_newton_scaled(
            st.ops, S2 * float(it.x_scale), it.newton,
            0.5 * math.sqrt(n * float(it.x_scale)) / (float(it.c) * float(it.m)))
        x = st.P.pow_odd(st.ops, 2.0 * (d * f[:, None] + 0.5 / float(it.m)), int(it.p))
    S = x.sum(axis=1)
    hi = 1.0 / float(cutmax_cfg.sum_scale)
    return {
        "rows": int(rows.shape[0]),
        "argmax_hits": int(hits),
        "argmax_hit_rate": float(hits / max(len(rows), 1)),
        "iters": per,
        "sum": {"max": float(S.max()), "min": float(S.min()), "band_top": float(hi),
                "max_ratio": float(S.max() / hi), "frac_over": float((S > hi).mean())},
    }


def approx_reference(source, *, enc_configs=None, dec_configs=None, max_new: int = W.MAX_NEW,
                     stop_at_eos: bool = False, use_cutmax: bool = True,
                     sites=("norm", "softmax", "gelu"), prefix_tokens=None,
                     tokenizer=None, kc1_exact: bool = False) -> dict:
    """Polynomial / fake-approximation reference on the float64 graph.

    ``source``: image path, (197,768) rows or (3,224,224) pixels.  ``enc_configs`` /
    ``dec_configs``: paths to Perseus-format configs (or parsed ``Configs``; None = exact).
    ``prefix_tokens``: if given, teacher-force those 16 prefixes (one ``_approx_decoder_logits``
    pass) and return the logits per step; otherwise run greedy decoding (argmax via CutMax when
    available and ``use_cutmax``), stopping at EOS only when ``stop_at_eos`` is True.

    Returns tokens, logits (steps, 50257), encoder final LN, encoder block outputs, cross K/V,
    site counts and timings.  No HF model is needed: this is the float64 mirror.
    """
    t0 = time.perf_counter()
    rows = _as_rows(source)
    enc_store, dec_store = weight_stores()
    st = _ApproxState(_approx_load_configs(enc_configs), _approx_load_configs(dec_configs),
                      sites, use_cutmax, kc1_exact=kc1_exact)
    t1 = time.perf_counter()
    enc_ln, enc_blocks = _approx_encoder(st, enc_store, rows)
    t_enc = time.perf_counter() - t1
    t1 = time.perf_counter()
    kv = _approx_cross_kv(dec_store, enc_ln)
    t_kv = time.perf_counter() - t1

    enc_oob = st.take_oob("enc")

    t1 = time.perf_counter()
    if prefix_tokens is not None:
        tokens, logits = _approx_decode_prefix(st, dec_store, enc_ln, kv, prefix_tokens, max_new)
        eos_step = next((i for i, t in enumerate(tokens) if t == W.EOS), None)
        dec_oob = st.take_oob("dec")
        t_dec = time.perf_counter() - t1
        return {
            "mode": "teacher_forced_prefix",
            "tokens": tokens,
            "logits": logits,
            "eos_step": eos_step,
            "caption": _text_of(tokenizer, tokens[:eos_step] if eos_step is not None else tokens),
            "encoder_ln": enc_ln,
            "encoder_blocks": enc_blocks,
            "cross_kv": kv,
            "sites": st.site_counts(),
            "oob": {"encoder": enc_oob, "decoder": dec_oob},
            "timings": {"encoder_s": t_enc, "cross_kv_s": t_kv, "decoder_s": t_dec,
                        "total_s": time.perf_counter() - t0},
        }

    tokens, logits = _approx_decode_greedy(st, dec_store, enc_ln, kv, max_new, stop_at_eos)
    eos_step = next((i for i, t in enumerate(tokens) if t == W.EOS), None)
    dec_oob = st.take_oob("dec")
    t_dec = time.perf_counter() - t1
    return {
        "mode": "greedy",
        "tokens": tokens,
        "logits": logits,
        "eos_step": eos_step,
        "stop_at_eos": stop_at_eos,
        "caption": _text_of(tokenizer, tokens[:eos_step] if eos_step is not None else tokens),
        "text_raw": tokenizer.decode([int(v) for v in tokens], skip_special_tokens=False)
        if tokenizer is not None else "",
        "encoder_ln": enc_ln,
        "encoder_blocks": enc_blocks,
        "cross_kv": kv,
        "sites": st.site_counts(),
        "oob": {"encoder": enc_oob, "decoder": dec_oob},
        "timings": {"encoder_s": t_enc, "cross_kv_s": t_kv, "decoder_s": t_dec,
                    "total_s": time.perf_counter() - t0},
    }


def approx_report(source, *, enc_configs=None, dec_configs=None, max_new: int = W.MAX_NEW,
                  use_cutmax: bool = True, exact_tokens=None, tokenizer=None,
                  sites=("norm", "softmax", "gelu"), kc1_exact: bool = False) -> dict:
    """Approximation error of the approximate graph against the exact FP64 reference.

    One approximate encoder pass feeds both the greedy decode (CutMax argmax when available and
    ``use_cutmax``) and the teacher-forced decode on the exact FP64 greedy prefixes, so the
    per-step logit error is measured on identical inputs.  Returns per-stage metrics, token
    agreement / first divergence, CutMax argmax + band stats, and per-site out-of-band counts
    from the approximate forward pass.  ``exact_tokens`` may be supplied to skip the slow exact
    greedy loop (~10 s on CPU; see reference.run_fp64); it must have ``max_new`` tokens.
    """
    rows = _as_rows(source)
    enc_store, dec_store = weight_stores()
    t0 = time.perf_counter()
    ex_blocks, ex_ln = W.encoder_ref(enc_store, rows)
    ex_kv = W.cross_kv(dec_store, ex_ln)
    if exact_tokens is None:
        ex_tokens = [int(v) for v in W.greedy(dec_store, ex_ln, max_new=max_new, stop_at_eos=False)]
    else:
        ex_tokens = [int(v) for v in exact_tokens][:max_new]
    if len(ex_tokens) != max_new:
        raise ValueError(f"exact_tokens needs {max_new} tokens, got {len(ex_tokens)}")
    ex_logits = W.decoder_ref(dec_store, ex_ln, [W.BOS] + ex_tokens[: max_new - 1]).astype(np.float64)
    exact_s = time.perf_counter() - t0

    # one approximate encoder pass; env switches implied by the configs are set in _ApproxState
    st = _ApproxState(_approx_load_configs(enc_configs), _approx_load_configs(dec_configs),
                      sites, use_cutmax, kc1_exact=kc1_exact)
    t1 = time.perf_counter()
    ap_ln, ap_blocks = _approx_encoder(st, enc_store, rows)
    enc_oob = st.take_oob("enc")
    enc_s = time.perf_counter() - t1
    t1 = time.perf_counter()
    ap_kv = _approx_cross_kv(dec_store, ap_ln)
    kv_s = time.perf_counter() - t1

    t1 = time.perf_counter()
    ap_tokens, ap_greedy_logits = _approx_decode_greedy(st, dec_store, ap_ln, ap_kv, max_new,
                                                        stop_at_eos=False)
    dec_greedy_oob = st.take_oob("dec")
    greedy_s = time.perf_counter() - t1

    t1 = time.perf_counter()
    _, ap_tf_logits = _approx_decode_prefix(st, dec_store, ap_ln, ap_kv, ex_tokens, max_new)
    dec_tf_oob = st.take_oob("dec")
    tf_s = time.perf_counter() - t1

    enc_m = {
        "blocks": {f"block_{li:02d}": M.compare(ap_blocks[li], ex_blocks[li])
                   for li in range(len(ex_blocks))},
        "ln": M.compare(ap_ln, ex_ln),
    }
    enc_m["worst_block_rel_l2"] = max(v["rel_l2"] for v in enc_m["blocks"].values())
    enc_m["mean_block_rel_l2"] = float(np.mean([v["rel_l2"] for v in enc_m["blocks"].values()]))
    kv_m = {"per_layer": {}, "hook_available": True}
    worst = 0.0
    for li in range(len(ex_kv)):
        kex, vex = ex_kv[li]
        kap, vap = ap_kv[li]
        ck, cv = M.compare(kap, kex), M.compare(vap, vex)
        kv_m["per_layer"][f"layer_{li:02d}"] = {"k": ck, "v": cv}
        worst = max(worst, ck["rel_l2"], cv["rel_l2"])
    kv_m["worst_rel_l2"] = worst
    kv_m["mean_rel_l2"] = float(np.mean(
        [v["k"]["rel_l2"] for v in kv_m["per_layer"].values()]
        + [v["v"]["rel_l2"] for v in kv_m["per_layer"].values()]))

    lr = M.logits_report(ex_logits, ap_tf_logits, reference_ids=ex_tokens, candidate_ids=ap_tokens)
    toks = M.token_report(ex_tokens, ap_tokens)
    ap_argmax_tokens = [int(np.argmax(r)) for r in ap_greedy_logits]
    toks_argmax = M.token_report(ex_tokens, ap_argmax_tokens)

    cutmax: dict = {"ran": False, "reason": "no cutmax section in the decoder config"}
    if st.dec_cfg is not None and st.dec_cfg.cutmax is not None:
        try:
            cs = _cutmax_stats(ap_greedy_logits, st.dec_cfg.cutmax, st)
            cutmax = {"ran": True, "used_for_argmax": bool(use_cutmax), **cs,
                      "argmax_tokens": [int(np.argmax(st.REF.cutmax_ref(r, st.dec_cfg.cutmax)))
                                        for r in ap_greedy_logits]}
        except Exception as e:  # report, do not hide a config mismatch
            cutmax = {"ran": False, "error": f"{type(e).__name__}: {e}"}
    elif use_cutmax:
        cutmax["reason"] = "no cutmax section; exact argmax used"

    ex_eos = next((i for i, t in enumerate(ex_tokens) if t == W.EOS), None)
    ap_eos = next((i for i, t in enumerate(ap_tokens) if t == W.EOS), None)
    return {
        "schema": "medveil-vitgpt2-approx-report/v1",
        "source": {"rows_shape": list(rows.shape)},
        "configs": {"enc": str(enc_configs), "dec": str(dec_configs)},
        "settings": {"max_new": max_new, "use_cutmax": bool(use_cutmax), "sites": list(sites),
                     "mirror_env": st.mirror_env, "kc1_exact": bool(kc1_exact)},
        "sites": st.site_counts(),
        "exact": {"tokens": ex_tokens, "eos_step": ex_eos,
                  "caption": _text_of(tokenizer, ex_tokens[:ex_eos] if ex_eos is not None else ex_tokens),
                  "seconds": exact_s},
        "approx": {"tokens": ap_tokens, "eos_step": ap_eos,
                   "argmax_tokens": ap_argmax_tokens,
                   "caption": _text_of(tokenizer, ap_tokens[:ap_eos] if ap_eos is not None else ap_tokens),
                   "argmax_caption": _text_of(tokenizer, ap_argmax_tokens),
                   "seconds": greedy_s},
        "tokens_approx_vs_exact": toks,
        "tokens_argmax_only_vs_exact": toks_argmax,
        "encoder_approx_vs_exact": enc_m,
        "cross_kv_approx_vs_exact": kv_m,
        "logits_approx_vs_exact_on_exact_prefix": lr,
        "oob": {"encoder": enc_oob, "decoder_greedy": dec_greedy_oob,
                "decoder_teacher_forced": dec_tf_oob},
        "cutmax": cutmax,
        "timings": {"exact_s": exact_s, "approx_encoder_s": enc_s, "approx_cross_kv_s": kv_s,
                    "approx_greedy_s": greedy_s, "approx_tf_s": tf_s,
                    "total_s": time.perf_counter() - t0},
    }
