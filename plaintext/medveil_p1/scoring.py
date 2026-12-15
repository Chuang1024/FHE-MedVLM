"""Model loading, prompt processing, answer-boundary verification and scoring.

Both Lingshu-7B (Qwen2.5-VL architecture, BF16) and Qwen2.5-7B-Instruct
(text-only) are frozen and evaluated in eval mode.  No generation/sampling is
used: we read the next-token logits at the A/B answer boundary.  Text-only
conditions are built from plain text and must never contain image tokens, image
placeholders, pixel values or image-derived state; the vision-tower call count
is measured with a forward-pre-hook.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

from .config import (
    CONDITION_LABELS,
    MODEL_SPECS,
    PERMUTATIONS,
    SYSTEM_MESSAGE,
)
from .protocol import sha256_bytes, sha256_text
from .prompts import build_messages, build_user_text

LINGSHU_VISION_TOKEN_IDS = (151652, 151653, 151654, 151655, 151656)
LINGSHU_IMAGE_PAD_ID = 151655
CANDIDATES = ("A", "B")


class VisionCounter:
    """Counts calls to the vision tower; attaches to the actual visual module."""

    def __init__(self, module):
        self.module = module
        self.count = 0
        self.handle = None
        if module is not None:
            self.handle = module.register_forward_pre_hook(self._hook)

    def _hook(self, module, args):  # pragma: no cover - exercised on GPU
        self.count += 1

    def reset(self) -> None:
        self.count = 0

    def close(self) -> None:
        if self.handle is not None:
            self.handle.remove()
            self.handle = None


@dataclass
class ModelBundle:
    kind: str
    path: str
    model: object
    processor: object | None
    tokenizer: object
    chat_template: str
    chat_template_sha256: str
    image_token_id: int | None
    vision: VisionCounter | None
    candidate_mode: str | None = None
    candidate_ids: dict[str, list[int]] = field(default_factory=dict)
    boundary: dict | None = None
    revision: dict | None = None

    @property
    def is_multimodal(self) -> bool:
        return self.kind == "lingshu"


def _set_seed(seed: int) -> None:
    import torch

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_model(kind: str, model_path: str | Path, device: str = "cuda", seed: int = 20261215) -> ModelBundle:
    """Load the frozen checkpoint in BF16, eval mode, with official processor."""
    import torch
    from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer

    if kind not in ("lingshu", "qwen"):
        raise ValueError(f"unknown model kind: {kind}")
    _set_seed(seed)
    path = str(model_path)
    if kind == "lingshu":
        from transformers import Qwen2_5_VLForConditionalGeneration

        processor = AutoProcessor.from_pretrained(path, local_files_only=True)
        tokenizer = processor.tokenizer
        tokenizer.padding_side = "right"
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            path,
            local_files_only=True,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        model.config.use_cache = False
        model.generation_config.do_sample = False
        model.to(device).eval()
        model.requires_grad_(False)
        chat_template = tokenizer.chat_template or ""
        if not chat_template:
            raise ValueError("Lingshu tokenizer has no chat template")
        image_token_id = LINGSHU_IMAGE_PAD_ID
        vision_module = getattr(model, "visual", None)
        vision = VisionCounter(vision_module)
        bundle = ModelBundle(
            kind=kind,
            path=path,
            model=model,
            processor=processor,
            tokenizer=tokenizer,
            chat_template=chat_template,
            chat_template_sha256=sha256_text(chat_template),
            image_token_id=image_token_id,
            vision=vision,
            revision=MODEL_SPECS[kind],
        )
    else:
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        tokenizer.padding_side = "right"
        model = AutoModelForCausalLM.from_pretrained(
            path,
            local_files_only=True,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        model.config.use_cache = False
        model.generation_config.do_sample = False
        model.to(device).eval()
        model.requires_grad_(False)
        chat_template = tokenizer.chat_template or ""
        if not chat_template:
            raise ValueError("Qwen tokenizer has no chat template")
        bundle = ModelBundle(
            kind=kind,
            path=path,
            model=model,
            processor=None,
            tokenizer=tokenizer,
            chat_template=chat_template,
            chat_template_sha256=sha256_text(chat_template),
            image_token_id=None,
            vision=None,
            revision=MODEL_SPECS[kind],
        )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return bundle


def unload_model(bundle: ModelBundle) -> None:
    import gc

    import torch

    if bundle.vision is not None:
        bundle.vision.close()
    del bundle.model
    bundle.model = None  # type: ignore[assignment]
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def render_chat(bundle: ModelBundle, messages: list[dict]) -> str:
    if bundle.kind == "lingshu":
        return bundle.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return bundle.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def _process_texts(bundle: ModelBundle, texts: Sequence[str], images: Sequence | None = None):
    if bundle.kind == "lingshu":
        if images is None:
            return bundle.processor(text=list(texts), return_tensors="pt", padding=True)
        return bundle.processor(text=list(texts), images=list(images), return_tensors="pt", padding=True)
    return bundle.tokenizer(list(texts), return_tensors="pt", padding=True, add_special_tokens=False)


def _move_inputs(inputs, device: str):
    import torch

    out = {}
    for k, v in inputs.items():
        out[k] = v.to(device) if torch.is_tensor(v) else v
    return out


def build_batch_inputs(
    bundle: ModelBundle,
    messages_list: Sequence[list[dict]],
    images: Sequence | None = None,
    *,
    device: str = "cuda",
):
    """Render and process a batch.  Returns model inputs on device + prep metadata."""
    texts = [render_chat(bundle, m) for m in messages_list]
    raw = _process_texts(bundle, texts, images)
    inputs = _move_inputs(raw, device)
    return inputs, texts


def _image_token_count(bundle: ModelBundle, inputs) -> int:
    if bundle.image_token_id is None or "input_ids" not in inputs:
        return 0
    import torch

    return int((inputs["input_ids"] == bundle.image_token_id).sum().item())


def validate_input_isolation(bundle: ModelBundle, inputs, texts: Sequence[str], *, expect_image: bool) -> dict:
    """Assert the condition contains only the intended evidence modality."""
    import torch

    keys = set(inputs)
    image_keys = {"pixel_values", "image_grid_thw", "mm_token_type_ids"}
    problems: list[str] = []
    if expect_image:
        if "pixel_values" not in keys or "image_grid_thw" not in keys:
            problems.append("I input lacks pixel_values/image_grid_thw")
        if bundle.image_token_id is not None and _image_token_count(bundle, inputs) <= 0:
            problems.append("I input has no image tokens")
    else:
        for key in ("pixel_values", "image_grid_thw"):
            if key in keys:
                problems.append(f"text-only input contains {key}")
        if "mm_token_type_ids" in keys:
            problems.append("text-only input contains mm_token_type_ids")
        if bundle.image_token_id is not None:
            n_img = _image_token_count(bundle, inputs)
            if n_img != 0:
                problems.append(f"text-only input has {n_img} image tokens")
            ids = inputs["input_ids"]
            for tok in LINGSHU_VISION_TOKEN_IDS:
                if bool((ids == tok).any()):
                    problems.append(f"text-only input contains vision token id {tok}")
        if any("<|image_pad|>" in t or "<|vision_start|>" in t or "<|vision_end|>" in t for t in texts):
            problems.append("text-only rendered prompt contains an image placeholder")
    return {
        "expect_image": expect_image,
        "keys": sorted(keys),
        "image_tokens": _image_token_count(bundle, inputs),
        "prompt_hashes": [sha256_text(t) for t in texts],
        "input_hash": input_hash(inputs),
        "problems": problems,
        "passed": not problems,
    }


def input_hash(inputs) -> str:
    """Stable hash of all model input tensors (including image tensors)."""
    import torch

    h = hashlib.sha256()
    for key in sorted(inputs):
        val = inputs[key]
        if not torch.is_tensor(val):
            continue
        arr = val.detach().cpu().contiguous()
        h.update(key.encode())
        h.update(str(tuple(arr.shape)).encode())
        h.update(str(arr.dtype).encode())
        h.update(arr.numpy().tobytes())
    return h.hexdigest()


def prompt_and_image_hashes(bundle: ModelBundle, messages: list[dict], image=None) -> dict:
    text = render_chat(bundle, messages)
    out = {"prompt_text": text, "prompt_sha256": sha256_text(text)}
    if image is not None:
        # Raw RGB bytes of the exact PIL image passed to the processor.
        import numpy as np

        arr = np.asarray(image.convert("RGB"))
        out["image_rgb_sha256"] = sha256_bytes(arr.tobytes())
    return out


def _get_candidate_token_ids(bundle: ModelBundle) -> dict[str, list[int]]:
    ids = {}
    for cand in CANDIDATES:
        toks = bundle.tokenizer.encode(cand, add_special_tokens=False)
        ids[cand] = [int(t) for t in toks]
    return ids


def _boundary_check(bundle: ModelBundle, messages: list[dict], image=None, device: str = "cuda") -> dict:
    """Implementation of the A/B boundary check using the rendered chat text."""
    base_text = render_chat(bundle, messages)
    images = [image] if image is not None else None
    base_inputs, _ = _process_and_move(bundle, [base_text], images, device)
    base_ids = base_inputs["input_ids"][0].tolist()
    cand_ids = _get_candidate_token_ids(bundle)
    details = {}
    all_single = True
    for cand in CANDIDATES:
        full_inputs, _ = _process_and_move(bundle, [base_text + cand], images, device)
        full_ids = full_inputs["input_ids"][0].tolist()
        prefix = full_ids[: len(base_ids)] == base_ids
        suffix = full_ids[len(base_ids) :]
        single = len(cand_ids[cand]) == 1 and len(full_ids) == len(base_ids) + 1 and suffix == cand_ids[cand]
        if not prefix:
            raise ValueError(f"candidate {cand!r} does not preserve prompt token prefix")
        if not single:
            all_single = False
        details[cand] = {
            "tokenizer_ids": cand_ids[cand],
            "suffix_ids": suffix,
            "full_len": len(full_ids),
            "base_len": len(base_ids),
            "prefix_match": prefix,
            "single_token": single,
        }
    # If not all single-token, verify both can at least be appended and scored
    # as full strings (prefix requirement already checked above).
    mode = "single_token" if all_single else "full_string"
    out = {
        "mode": mode,
        "label": "image" if image is not None else "text",
        "base_len": len(base_ids),
        "candidates": details,
        "tokenizer_class": type(bundle.tokenizer).__name__,
        "chat_template_sha256": bundle.chat_template_sha256,
    }
    if image is not None:
        out["image_tokens"] = _image_token_count(bundle, base_inputs)
    return out


def _process_and_move(bundle: ModelBundle, texts: Sequence[str], images: Sequence | None, device: str):
    raw = _process_texts(bundle, texts, images)
    return _move_inputs(raw, device), list(texts)


def score_candidate_boundary(
    bundle: ModelBundle,
    text_messages: list[dict],
    image_messages: list[dict] | None = None,
    image=None,
    *,
    device: str = "cuda",
) -> dict:
    """Run text and (for Lingshu) image-context boundary verification.

    Both literal candidates ``A`` and ``B`` must append as one token after the
    official chat template and preserve the prompt token prefix.  If either
    fails in either context, the frozen mode is ``full_string`` for both
    candidates.  No leading-space variant is selected, and no label is used.
    """
    text_result = _boundary_check(bundle, text_messages, image=None, device=device)
    modes = [text_result["mode"]]
    image_result = None
    if image is not None and bundle.is_multimodal:
        if image_messages is None:
            raise ValueError("image_messages required for image boundary check")
        image_result = _boundary_check(bundle, image_messages, image=image, device=device)
        modes.append(image_result["mode"])
    mode = "single_token" if all(m == "single_token" for m in modes) else "full_string"
    bundle.candidate_mode = mode
    bundle.candidate_ids = _get_candidate_token_ids(bundle)
    bundle.boundary = {
        "mode": mode,
        "text": text_result,
        "image": image_result,
        "candidate_strings": list(CANDIDATES),
        "candidate_ids": bundle.candidate_ids,
        "both_candidates_checked": True,
        "label_independent": True,
        "note": "literal 'A'/'B' appended after assistant generation prompt; no leading-space variant chosen",
    }
    return bundle.boundary


def _lingshu_selected_logits(bundle: ModelBundle, inputs, logits_to_keep: int):
    """Compute only the last-k next-token logits for Qwen2.5-VL (Lingshu).

    Transformers 4.51.3's Qwen2_5_VLForConditionalGeneration.forward does not
    accept `logits_to_keep`; calling it on a long image prompt would materialise
    all [tokens, vocab] logits (up to several GB for a 12 MP image).  This
    replicates the multimodal embedding and mRoPE path and applies lm_head only
    to the selected final hidden states.  No generation/cache is used.
    """
    import torch

    model = bundle.model
    input_ids = inputs["input_ids"]
    attention_mask = inputs.get("attention_mask")
    pixel_values = inputs.get("pixel_values")
    image_grid_thw = inputs.get("image_grid_thw")

    inputs_embeds = model.model.embed_tokens(input_ids)
    if pixel_values is not None:
        pixel_values = pixel_values.type(model.visual.dtype)
        image_embeds = model.visual(pixel_values, grid_thw=image_grid_thw)
        n_image_tokens = int((input_ids == model.config.image_token_id).sum().item())
        if n_image_tokens != image_embeds.shape[0]:
            raise ValueError(
                f"image feature/token mismatch: tokens={n_image_tokens}, features={image_embeds.shape[0]}"
            )
        mask = (input_ids == model.config.image_token_id).unsqueeze(-1).expand_as(inputs_embeds)
        inputs_embeds = inputs_embeds.masked_scatter(
            mask, image_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
        )
    if attention_mask is not None:
        attention_mask = attention_mask.to(inputs_embeds.device)
    position_ids, _ = model.get_rope_index(input_ids, image_grid_thw, None, None, attention_mask)
    outputs = model.model(
        input_ids=None,
        position_ids=position_ids,
        attention_mask=attention_mask,
        inputs_embeds=inputs_embeds,
        use_cache=False,
        return_dict=True,
    )
    hidden = outputs.last_hidden_state if hasattr(outputs, "last_hidden_state") else outputs[0]
    selected = hidden[:, -logits_to_keep:, :]
    return model.lm_head(selected)


def _last_logits(bundle: ModelBundle, inputs, *, logits_to_keep: int = 1):
    """Forward and return (logits_at_last_positions, vision_call_count).

    Batches must be unpadded (attention_mask all ones).  For batch=1 image
    inputs and equal-length text prompts this is guaranteed by the caller.
    """
    import torch

    if "attention_mask" in inputs:
        if not bool(inputs["attention_mask"].all()):
            raise ValueError("padded batch not allowed in logit scoring; use equal-length batches or batch=1")
    if bundle.vision is not None:
        bundle.vision.reset()
    with torch.inference_mode():
        if bundle.kind == "lingshu":
            logits = _lingshu_selected_logits(bundle, inputs, logits_to_keep)
        else:
            outputs = bundle.model(**inputs, use_cache=False, logits_to_keep=logits_to_keep)
            logits = outputs.logits
    # Lingshu helper already returns [B, k, V]; Qwen returns [B, k, V].
    if logits.ndim == 3:
        logits = logits[:, -logits_to_keep:, :]
    elif logits.ndim != 2:
        raise ValueError(f"unexpected logits shape {tuple(logits.shape)}")
    vis = None if bundle.vision is None else bundle.vision.count
    return logits.float(), vis


def _single_token_logps(bundle: ModelBundle, inputs) -> tuple[dict[str, object], int]:
    """Return (logp_A, logp_B) plus vision call count."""
    import torch

    logits, vis = _last_logits(bundle, inputs, logits_to_keep=1)
    if logits.shape[1] != 1:
        raise ValueError("expected one next-token logit per sequence")
    next_logits = logits[:, 0, :]
    logp = torch.log_softmax(next_logits, dim=-1)
    cand_ids = bundle.candidate_ids
    if any(len(cand_ids[c]) != 1 for c in CANDIDATES):
        raise ValueError("single-token mode requires one token per candidate")
    vals = {c: logp[:, cand_ids[c][0]].detach().cpu().tolist() for c in CANDIDATES}
    return vals, int(vis or 0)


def _full_string_logps(bundle: ModelBundle, base_texts: Sequence[str], images: Sequence | None, device: str):
    """Fallback: conditional log P(candidate | prompt) for both full strings.

    Batches one candidate at a time; sequences are unpadded.  Candidate tokens
    are the final k positions of each sequence.
    """
    import torch

    out: dict[str, dict[str, list[float]]] = {c: {} for c in CANDIDATES}
    vis_total = 0
    for cand in CANDIDATES:
        texts = [t + cand for t in base_texts]
        raw = _process_texts(bundle, texts, images)
        k = max(len(bundle.candidate_ids[cand]), 1)
        # Tokenize separately to verify candidate suffix length.
        cand_len = len(bundle.tokenizer.encode(cand, add_special_tokens=False))
        inputs = _move_inputs(raw, device)
        logits, vis = _last_logits(bundle, inputs, logits_to_keep=cand_len)
        vis_total += int(vis or 0)
        logp = torch.log_softmax(logits, dim=-1)  # [B, cand_len, V]
        for i in range(len(texts)):
            # The suffix tokens are the final cand_len positions (unpadded).
            ids = inputs["input_ids"][i, -cand_len:]
            total = 0.0
            for j in range(cand_len):
                total += float(logp[i, j, int(ids[j])])
            out[cand][i] = total
    return out, vis_total


def score_prepared_inputs(
    bundle: ModelBundle,
    inputs,
    base_texts: Sequence[str],
    *,
    expect_image: bool = False,
    images: Sequence | None = None,
    device: str = "cuda",
) -> dict:
    """Score A/B candidates from already-prepared model inputs.

    Separating preparation from the forward pass lets the caller measure image
    preprocessing and GPU forward latency independently.  No labels are accepted
    or used.
    """
    if bundle.candidate_mode is None:
        raise RuntimeError("candidate boundary not verified; call score_candidate_boundary first")
    if bundle.candidate_mode == "single_token":
        # For I, batch size must be 1; for text, equal prompt lengths are
        # required by the unpadded logit path.
        if images is None:
            lengths = {len(bundle.tokenizer.encode(t, add_special_tokens=False)) for t in base_texts}
            if len(lengths) > 1:
                raise ValueError("unpadded batch requires equal prompt token lengths")
        else:
            if len(base_texts) != 1:
                raise ValueError("image batches are scored one sample at a time")
        # Verify tokenization boundary at the literal text level.  For image
        # inputs the processor expands the image span; the suffix boundary was
        # verified with the same image in score_candidate_boundary.
        base_token_ids = bundle.tokenizer.encode(base_texts[0], add_special_tokens=False)
        for cand in CANDIDATES:
            full_ids = bundle.tokenizer.encode(base_texts[0] + cand, add_special_tokens=False)
            if (
                len(bundle.candidate_ids[cand]) != 1
                or full_ids[: len(base_token_ids)] != base_token_ids
                or full_ids[len(base_token_ids) :] != bundle.candidate_ids[cand]
            ):
                raise ValueError("single-token boundary assertion failed at scoring time")
        if images is None and "input_ids" in inputs:
            if inputs["input_ids"][0].tolist() != base_token_ids:
                raise ValueError("processor tokenization differs from tokenizer for text-only prompt")
        iso = validate_input_isolation_for_batch(bundle, inputs, base_texts, expect_image=expect_image)
        if not iso["passed"]:
            raise ValueError(f"input isolation failure: {iso['problems']}")
        if bundle.is_multimodal and expect_image and bundle.vision is None:
            raise ValueError("Lingshu vision tower not found")
        vals, vis = _single_token_logps(bundle, inputs)
        ihash = iso["input_hash"]
        img_tokens = [
            int((inputs["input_ids"][i] == bundle.image_token_id).sum().item())
            if bundle.image_token_id is not None
            else 0
            for i in range(len(base_texts))
        ]
        token_counts = [int(x) for x in inputs["attention_mask"].sum(dim=1).cpu().tolist()]
        return {
            "logp_A": vals["A"],
            "logp_B": vals["B"],
            "vision_calls": int(vis),
            "prompt_hashes": [sha256_text(t) for t in base_texts],
            "input_hash": ihash,
            "image_tokens": img_tokens,
            "token_counts": token_counts,
            "isolation": iso,
            "candidate_mode": "single_token",
        }
    # Full-string fallback (not used by the pinned checkpoints; kept for spec).
    if expect_image and len(base_texts) != 1:
        raise ValueError("image fallback batches one sample at a time")
    iso = validate_input_isolation_for_batch(bundle, inputs, base_texts, expect_image=expect_image)
    if not iso["passed"]:
        raise ValueError(f"input isolation failure: {iso['problems']}")
    logs, vis = _full_string_logps(bundle, base_texts, images, device)
    img_tokens = [
        int((inputs["input_ids"][i] == bundle.image_token_id).sum().item())
        if bundle.image_token_id is not None
        else 0
        for i in range(len(base_texts))
    ]
    token_counts = [int(x) for x in inputs["attention_mask"].sum(dim=1).cpu().tolist()]
    return {
        "logp_A": [logs["A"][i] for i in range(len(base_texts))],
        "logp_B": [logs["B"][i] for i in range(len(base_texts))],
        "vision_calls": int(vis),
        "prompt_hashes": [sha256_text(t) for t in base_texts],
        "input_hash": None,
        "image_tokens": img_tokens,
        "token_counts": token_counts,
        "isolation": iso,
        "candidate_mode": "full_string",
    }


def score_messages_batch(
    bundle: ModelBundle,
    messages_list: Sequence[list[dict]],
    images: Sequence | None = None,
    *,
    device: str = "cuda",
    expect_image: bool = False,
) -> dict:
    """Convenience wrapper: prepare then score a batch of independent sequences."""
    if images is not None and len(messages_list) != 1:
        raise ValueError("image batches are scored one sample at a time")
    base_texts = [render_chat(bundle, m) for m in messages_list]
    raw = _process_texts(bundle, base_texts, images)
    inputs = _move_inputs(raw, device)
    return score_prepared_inputs(
        bundle,
        inputs,
        base_texts,
        expect_image=expect_image,
        images=images,
        device=device,
    )


def validate_input_isolation_for_batch(bundle: ModelBundle, inputs, texts: Sequence[str], *, expect_image: bool) -> dict:
    """Batch-level isolation check (hash over the whole batch)."""
    result = validate_input_isolation(bundle, inputs, texts, expect_image=expect_image)
    result["batch_size"] = len(texts)
    return result


def semantic_scores(logp_A: float, logp_B: float, permutation: int) -> dict:
    """Map option log-probabilities to semantic benign/malignant scores.

    Permutation 0: A=benign, B=malignant -> malignant minus benign = logp_B - logp_A.
    Permutation 1: A=malignant, B=benign -> logp_A - logp_B.
    Positive means evidence for malignant; tie is resolved to benign later.
    """
    options = PERMUTATIONS[permutation]
    lp = {"A": float(logp_A), "B": float(logp_B)}
    lp_benign = lp[[k for k, v in options.items() if v == "benign"][0]]
    lp_malignant = lp[[k for k, v in options.items() if v == "malignant"][0]]
    return {
        "logp_benign": float(lp_benign),
        "logp_malignant": float(lp_malignant),
        "score": float(lp_malignant - lp_benign),
        "pred": 1 if (lp_malignant - lp_benign) > 0 else 0,
        "tie": bool((lp_malignant - lp_benign) == 0.0),
    }


def decode_permutation_pairs(perm_records: Sequence[dict]) -> dict:
    """Combine the two option orders into the pre-registered semantic decision.

    Input records have at least: sample_id, permutation, score, pred, tie.
    Returns per-sample average score, prediction (positive -> malignant, exact
    tie -> benign), tie and flip indicators.
    """
    by_id: dict[str, dict[int, dict]] = {}
    for rec in perm_records:
        by_id.setdefault(rec["sample_id"], {})[int(rec["permutation"])] = rec
    out = {}
    for sid, both in by_id.items():
        if 0 not in both or 1 not in both:
            out[sid] = {"status": "missing_permutation", "pred": None, "score": None}
            continue
        s0, s1 = both[0], both[1]
        avg = (float(s0["score"]) + float(s1["score"])) / 2.0
        pred = 1 if avg > 0 else 0
        out[sid] = {
            "status": "ok",
            "score": float(avg),
            "pred": int(pred),
            "tie": bool(avg == 0.0),
            "flip": bool(int(s0["pred"]) != int(s1["pred"])),
            "score_sign_flip": bool((float(s0["score"]) > 0) != (float(s1["score"]) > 0)),
            "score_perm0": float(s0["score"]),
            "score_perm1": float(s1["score"]),
            "pred_perm0": int(s0["pred"]),
            "pred_perm1": int(s1["pred"]),
            "tie_perm0": bool(s0["tie"]),
            "tie_perm1": bool(s1["tie"]),
        }
    return out
