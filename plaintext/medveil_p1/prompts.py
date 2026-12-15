"""Pure prompt rendering for the five+one conditions.

No function accepts a diagnosis label, sample identifier, filename, or group
name.  Renderers are deterministic and are unit-tested for label invariance.
The optional synthetic example is a clearly synthetic rendering fixture and is
never passed to a model.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Sequence

from .config import (
    CODING_EXPLANATION,
    FIELD_NAMES,
    I_EVIDENCE,
    OPTIONS,
    PAIRED_VALUES_PREFIX,
    PERMUTATIONS,
    PERMUTATION_NAMES,
    QUESTION,
    RECORD_ORDER_PREFIX,
    RECORD_VALUES_PREFIX,
    SYNTHETIC_CODES_C,
    SYNTHETIC_CODES_S,
    SYSTEM_MESSAGE,
    UNKNOWN,
)

CONDITIONS = ("Q", "I", "C", "S", "U", "CP")


def _check_codes(codes: Sequence[str]) -> tuple[str, ...]:
    vals = tuple(codes)
    if len(vals) != len(FIELD_NAMES):
        raise ValueError(f"expected {len(FIELD_NAMES)} codes, got {len(vals)}")
    return vals


def render_compact_evidence(codes: Sequence[str]) -> str:
    vals = _check_codes(codes)
    return "\n".join(
        (
            RECORD_ORDER_PREFIX + "、".join(FIELD_NAMES),
            CODING_EXPLANATION,
            RECORD_VALUES_PREFIX + " ".join(vals),
        )
    )


def render_paired_evidence(codes: Sequence[str]) -> str:
    vals = _check_codes(codes)
    return "\n".join(
        (
            RECORD_ORDER_PREFIX + "、".join(FIELD_NAMES),
            CODING_EXPLANATION,
            PAIRED_VALUES_PREFIX + "，".join(f"{name}={val}" for name, val in zip(FIELD_NAMES, vals)),
        )
    )


def evidence_for(condition: str, codes: Sequence[str] | None = None) -> str:
    if condition == "Q":
        return ""
    if condition == "I":
        return I_EVIDENCE
    if condition == "U":
        return render_compact_evidence(tuple(UNKNOWN for _ in FIELD_NAMES))
    if condition == "C" or condition == "S":
        if codes is None:
            raise ValueError(f"condition {condition} needs codes")
        return render_compact_evidence(codes)
    if condition == "CP":
        if codes is None:
            raise ValueError("condition CP needs codes")
        return render_paired_evidence(codes)
    raise ValueError(f"unknown condition: {condition}")


def build_user_text(condition: str, permutation: int, codes: Sequence[str] | None = None) -> str:
    if permutation not in (0, 1):
        raise ValueError("permutation must be 0 or 1")
    options = PERMUTATIONS[permutation]
    lines = [
        QUESTION,
        f"A. {OPTIONS[options['A']]}",
        f"B. {OPTIONS[options['B']]}",
    ]
    evidence = evidence_for(condition, codes)
    if evidence:
        lines.append(evidence)
    return "\n".join(lines)


def build_messages(condition: str, permutation: int, codes: Sequence[str] | None = None) -> list[dict]:
    text = build_user_text(condition, permutation, codes)
    if condition == "I":
        user_content = [{"type": "image"}, {"type": "text", "text": text}]
    else:
        user_content = text
    return [
        {"role": "system", "content": SYSTEM_MESSAGE},
        {"role": "user", "content": user_content},
    ]


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def validate_rendered_user_text(condition: str, text: str, codes: Sequence[str] | None = None) -> list[str]:
    """Static leakage/spec checks on a rendered user message.

    Returns a list of violations (empty means pass).  The option words
    "良性"/"恶性" are required and allowed only in the two option lines.
    """
    problems: list[str] = []
    if not text.startswith(QUESTION + "\nA. "):
        problems.append("question/option header mismatch")
    lines = text.splitlines()
    option_lines = [line for line in lines if line.startswith(("A. ", "B. "))]
    if len(option_lines) != 2:
        problems.append("expected exactly two option lines")
    evidence_lines = [line for line in lines if not line.startswith(("A. ", "B. ")) and line != QUESTION]
    evidence = "\n".join(evidence_lines)
    for word in ("良性", "恶性", "benign", "malignant"):
        if word in evidence:
            problems.append(f"label word {word!r} in evidence")
    for forbidden in ("{", "}", "Q组", "I组", "C组", "S组", "U组", "Cpair", "ISIC_", "ISIC "):
        if forbidden in text:
            problems.append(f"forbidden token {forbidden!r}")
    if "示例" in text or "例如" in text:
        problems.append("few-shot/example wording present")
    for group in ("组别", "条件：", "组："):
        if group in text:
            problems.append(f"group label {group!r} present")
    if condition == "Q" and len(lines) != 3:
        problems.append("Q evidence must be empty")
    if condition == "I" and not text.endswith(I_EVIDENCE):
        problems.append("I evidence missing")
    if condition == "U":
        expected = (UNKNOWN,) * len(FIELD_NAMES)
        if codes is not None and tuple(codes) != expected:
            problems.append("U codes are not all unknown")
        record_lines = [line for line in evidence_lines if line.startswith(RECORD_VALUES_PREFIX)]
        if len(record_lines) != 1 or record_lines[0].split("：", 1)[1].split() != list(expected):
            problems.append("U record values are not all unknown")
    if condition == "CP" and PAIRED_VALUES_PREFIX not in evidence:
        problems.append("paired evidence format missing")
    if condition in ("C", "S") and RECORD_VALUES_PREFIX not in evidence:
        problems.append("compact evidence format missing")
    if condition in ("C", "S", "U") and "1 为观察到" in evidence:
        problems.append("binary coding wording leaked into tertile fallback")
    return problems


def all_permutation_prompts(condition: str, codes: Sequence[str] | None = None) -> dict:
    """Convenience for tests/synthetic rendering: text prompts for both orders."""
    return {
        PERMUTATION_NAMES[p]: build_user_text(condition, p, codes)
        for p in (0, 1)
    }


def _synthetic_image(path: Path) -> None:
    """Draw a clearly synthetic, non-patient abstract image for the example."""
    import numpy as np
    from PIL import Image, ImageDraw

    rng = np.random.default_rng(20261215)
    h = w = 256
    yy, xx = np.mgrid[0:h, 0:w]
    bg = np.stack(
        (
            180 + 40 * (xx / w),
            140 + 30 * (yy / h),
            120 + 25 * ((xx + yy) / (w + h)),
        ),
        axis=-1,
    )
    arr = np.clip(bg + rng.normal(0, 4, size=(h, w, 3)), 0, 255).astype(np.uint8)
    im = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(im)
    draw.ellipse((48, 58, 208, 198), fill=(92, 61, 49), outline=(40, 25, 20), width=3)
    draw.ellipse((110, 100, 142, 132), fill=(196, 154, 104))
    draw.ellipse((158, 146, 172, 160), fill=(52, 31, 28))
    draw.line([(54, 196), (210, 74)], fill=(70, 40, 32), width=2)
    # Small corner marker; no text so no patient-like content is implied.
    draw.rectangle((0, 0, 15, 15), fill=(255, 255, 0))
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path, format="PNG")


def write_synthetic_example(directory: Path) -> dict:
    """Write the publishable synthetic rendering example, marked synthetic.

    Nothing from this directory is fed to a model.  It contains no real case,
    no real image, no raw annotation, and no per-case prediction.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    image_path = directory / "synthetic.png"
    _synthetic_image(image_path)

    cases = {
        "C": SYNTHETIC_CODES_C,
        "S": SYNTHETIC_CODES_S,
        "U": (UNKNOWN,) * len(FIELD_NAMES),
        "CP": SYNTHETIC_CODES_C,
    }
    prompts = {}
    for condition in CONDITIONS:
        if condition in ("I", "Q"):
            prompts[condition] = all_permutation_prompts(condition)
        else:
            prompts[condition] = all_permutation_prompts(condition, cases[condition])

    payload = {
        "warning": "SYNTHETIC RENDERING EXAMPLE ONLY; NOT A REAL CASE; NEVER FED TO A MODEL",
        "synthetic_image": "synthetic.png",
        "image_sha256": hashlib.sha256(image_path.read_bytes()).hexdigest(),
        "system_message": SYSTEM_MESSAGE,
        "field_names": list(FIELD_NAMES),
        "coding_explanation": CODING_EXPLANATION,
        "synthetic_codes": {k: list(v) for k, v in cases.items()},
        "prompts": prompts,
        "prompt_sha256": {
            condition: {name: sha256_text(text) for name, text in by_perm.items()}
            for condition, by_perm in prompts.items()
        },
    }
    (directory / "prompts.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (directory / "README.md").write_text(
        "\n".join(
            (
                "# Synthetic rendering example",
                "",
                "This directory is a **synthetic rendering fixture**, not a real case.",
                "It contains an abstract generated image (`synthetic.png`) and the exact",
                "system/user prompts produced for Q, I, C, S, U and Cpaired in both",
                "option orders.  It is saved to demonstrate the prompt templates and to",
                "support the input-isolation audit.  **It is never sent to a model** and",
                "must not be used as a worked example or answer.",
                "",
                "The synthetic code rows are arbitrary and are not created from any",
                "patient.  See `prompts.json` for prompt hashes and codes.",
                "",
            )
        ),
        encoding="utf-8",
    )
    return payload
