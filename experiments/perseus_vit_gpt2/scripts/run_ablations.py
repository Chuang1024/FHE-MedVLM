#!/usr/bin/env python
"""Plaintext-approximation ablations: zero vision, mismatched cross caches, repeated runs.

These use the fitted polynomial-approximation graph (same configs as the CKKS plans) on
float64, not the encrypted GPU pipeline.  They isolate whether the decoder actually uses the
visual cross caches and how a stale/mixed cache changes the caption.  Real-CKKS evidence for
multi-image and zero-vision is in results/serving_e2e.*; real 1-token repeats are in
results/serving_e2e.json.

    python -m experiments.perseus_vit_gpt2.scripts.run_ablations \
        --image-dog ... --image-cat ... --out results/ablations.json --md results/ablations.md
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--image-dog", required=True)
    ap.add_argument("--image-cat", required=True)
    ap.add_argument("--enc-configs", default=None)
    ap.add_argument("--dec-configs", default=None)
    ap.add_argument("--max-new", type=int, default=16)
    ap.add_argument("--out", default=None)
    ap.add_argument("--md", default=None)
    a = ap.parse_args(argv)

    from transformers import AutoTokenizer
    from .. import weights as W
    from .. import reference as R

    enc_path = a.enc_configs or os.path.join(os.path.dirname(__file__), "..", "configs", "encoder_configs.json")
    dec_path = a.dec_configs or os.path.join(os.path.dirname(__file__), "..", "configs", "decoder_configs.json")
    tok = AutoTokenizer.from_pretrained(W.snapshot(), local_files_only=True)
    dog_rows = W.image_rows(a.image_dog)
    cat_rows = W.image_rows(a.image_cat)
    zero_rows = np.zeros_like(dog_rows)
    enc_store, dec_store = W.VitGpt2Store("encoder"), W.VitGpt2Store("decoder")
    enc_cfg, dec_cfg = R._approx_load_configs(enc_path), R._approx_load_configs(dec_path)

    def encode(rows):
        st = R._ApproxState(enc_cfg, dec_cfg, ("norm", "softmax", "gelu"), True)
        ln, blocks = R._approx_encoder(st, enc_store, rows)
        kv = R._approx_cross_kv(dec_store, ln)
        return ln, kv, st

    def decode(ln, kv, label):
        st = R._ApproxState(enc_cfg, dec_cfg, ("norm", "softmax", "gelu"), True)
        t0 = time.time()
        tokens, logits = R._approx_decode_greedy(st, dec_store, ln, kv, a.max_new, False)
        eos_pos = next((i for i, t in enumerate(tokens) if t == W.EOS), None)
        keep = tokens if eos_pos is None else tokens[:eos_pos]
        return {"label": label, "tokens": [int(t) for t in tokens], "eos_pos": eos_pos,
                "caption": R._text_of(tok, keep), "oob": st.take_oob("dec"),
                "wall_s": time.time() - t0}

    t0 = time.time()
    dog_ln, dog_kv, _ = encode(dog_rows)
    cat_ln, cat_kv, _ = encode(cat_rows)
    zero_ln, zero_kv, _ = encode(zero_rows)
    out = {"image_dog": os.path.basename(a.image_dog), "image_cat": os.path.basename(a.image_cat),
           "max_new": a.max_new, "mode": "fitted polynomial-approximation float64 graph (not CKKS)"}
    cases = []
    cases.append(decode(dog_ln, dog_kv, "baseline_dog"))
    cases.append(decode(cat_ln, cat_kv, "baseline_cat"))
    cases.append(decode(zero_ln, zero_kv, "zero_vision"))
    # stale/mismatched cache: client image is dog; decoder uses cat's cross caches for layers 6..11
    mixed = [dog_kv[b] if b < 6 else cat_kv[b] for b in range(dec_store.n_layers)]
    cases.append(decode(dog_ln, mixed, "mismatch_layers_6_11_cat_caches_on_dog"))
    # full stale cache: client image is dog; decoder uses cat's caches for all layers
    cases.append(decode(dog_ln, cat_kv, "mismatch_all_layers_cat_caches_on_dog"))
    # repeated identical computation (determinism; real encryption repeats are in serving_e2e)
    cases.append(decode(dog_ln, dog_kv, "repeat_dog_2"))
    cases.append(decode(dog_ln, dog_kv, "repeat_dog_3"))
    out["cases"] = cases
    out["wall_s"] = time.time() - t0
    dog_toks = cases[0]["tokens"]
    cat_toks = cases[1]["tokens"]
    out["summary"] = {
        "dog_caption": cases[0]["caption"], "cat_caption": cases[1]["caption"],
        "zero_vision_caption": cases[2]["caption"],
        "zero_vision_same_as_dog": cases[2]["tokens"] == dog_toks,
        "zero_vision_same_as_cat": cases[2]["tokens"] == cat_toks,
        "mismatch_mixed_changed": cases[3]["tokens"] != dog_toks,
        "mismatch_mixed_caption": cases[3]["caption"],
        "mismatch_full_stale_equals_cat": cases[4]["tokens"] == cat_toks,
        "mismatch_full_stale_caption": cases[4]["caption"],
        "repeat_dog_identical": cases[5]["tokens"] == dog_toks and cases[6]["tokens"] == dog_toks,
    }
    print(json.dumps(out["summary"], indent=1))
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w") as f:
            json.dump(out, f, indent=1)
    if a.md:
        lines = [
            "# Plaintext-approximation ablations",
            "",
            "Fitted polynomial-approximation graph on float64 (same configs as the CKKS plans); **not** the",
            "encrypted GPU pipeline. Real-CKKS evidence is in `results/serving_e2e.*` (multi-image, zero-vision,",
            "1-token repeats).",
            "",
            f"Images: `{out['image_dog']}` (dog) and `{out['image_cat']}` (cat); max_new={a.max_new}.",
            "",
            "| case | tokens (first EOS-truncated caption) | eos_pos | caption |",
            "|---|---|---|---|",
        ]
        for c in cases:
            lines.append(f"| {c['label']} | `{c['tokens']}` | {c['eos_pos']} | {c['caption']!r} |")
        lines += ["", "Summary: " + json.dumps(out["summary"], indent=1)]
        with open(a.md, "w") as f:
            f.write("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
