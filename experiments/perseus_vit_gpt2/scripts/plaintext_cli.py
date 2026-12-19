#!/usr/bin/env python
"""Plaintext reference CLI used by run.sh --backend {native,fp64,approx}.

    python -m experiments.perseus_vit_gpt2.scripts.plaintext_cli native --image IMG --max-new 16
    ... fp64 ...
    ... approx --enc-configs ... --dec-configs ...
"""
from __future__ import annotations

import argparse
import json
import time

from .. import weights as W


def _tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(W.snapshot(), local_files_only=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("native", "fp64", "approx"))
    ap.add_argument("--image", required=True)
    ap.add_argument("--max-new", type=int, default=W.MAX_NEW)
    ap.add_argument("--enc-configs", default=None)
    ap.add_argument("--dec-configs", default=None)
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    tok = _tokenizer()
    t0 = time.perf_counter()
    if a.mode == "native":
        from .. import reference as R
        bundle = R.HFBundle()
        b = bundle.model.generate(pixel_values=bundle.processor(images=__import__("PIL.Image").Image.open(a.image).convert("RGB"),
                                                                 return_tensors="pt")["pixel_values"],
                                  max_new_tokens=a.max_new, do_sample=False, num_beams=1)
        ids = [int(v) for v in b[0].tolist()[1:]]
        text = tok.decode(ids, skip_special_tokens=True)
        out = {"mode": "native_hf", "tokens": ids, "text": text}
    elif a.mode == "fp64":
        rows = W.image_rows(a.image)
        enc = W.VitGpt2Store("encoder")
        dec = W.VitGpt2Store("decoder")
        _, enc_ln = W.encoder_ref(enc, rows)
        ids = [int(v) for v in W.greedy(dec, enc_ln, max_new=a.max_new, stop_at_eos=False)]
        text = tok.decode([t for t in ids[:next((i for i, x in enumerate(ids) if x == W.EOS), len(ids))]],
                          skip_special_tokens=True)
        out = {"mode": "fp64", "tokens": ids, "text": text}
    else:
        from .. import reference as R
        res = R.approx_reference(a.image, enc_configs=a.enc_configs, dec_configs=a.dec_configs,
                                 max_new=a.max_new, stop_at_eos=False, use_cutmax=True, tokenizer=tok)
        out = {"mode": "approx", "tokens": [int(v) for v in res["tokens"]],
               "text": res["caption"], "eos_step": res["eos_step"], "oob": res["oob"],
               "timings": res["timings"]}
    out["wall_s"] = time.perf_counter() - t0
    print(json.dumps(out, indent=1))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
