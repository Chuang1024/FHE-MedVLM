"""Expected Lingshu-32B tensor manifest and checkpoint verification.

The list is generated from config.json shapes.  Validated against the cached
official ``model.safetensors.index.json``:

  * 1161 tensors (390 vision + 771 decoder), exactly the index's weight_map;
  * 33,452,718,336 parameters and 66,905,436,672 BF16 bytes = index metadata
    ``total_size`` = HF API ``safetensors.total`` (the "66.91 GB" of DSH.md).

The manifest is also the source for the weight->Perseus role map in the design
doc: which tensors are folded into which encoded linear (see ``ROLES``).
"""
from __future__ import annotations

import json
from pathlib import Path

from .spec import ModelSpec, load_spec

PARAM_COUNT = 33_452_718_336
BF16_BYTES = 66_905_436_672
N_TENSORS = 1161


def expected_tensors(spec: ModelSpec | None = None) -> dict[str, tuple[int, ...]]:
    spec = spec or load_spec()
    v, d = spec.vision, spec.decoder
    out: dict[str, tuple[int, ...]] = {}
    # vision
    out["visual.patch_embed.proj.weight"] = (v.hidden, v.in_ch, v.temporal_patch, v.patch, v.patch)
    for b in range(v.depth):
        p = f"visual.blocks.{b}."
        out[p + "norm1.weight"] = (v.hidden,)
        out[p + "norm2.weight"] = (v.hidden,)
        out[p + "attn.qkv.weight"] = (3 * v.hidden, v.hidden)
        out[p + "attn.qkv.bias"] = (3 * v.hidden,)
        out[p + "attn.proj.weight"] = (v.hidden, v.hidden)
        out[p + "attn.proj.bias"] = (v.hidden,)
        out[p + "mlp.gate_proj.weight"] = (v.intermediate, v.hidden)
        out[p + "mlp.gate_proj.bias"] = (v.intermediate,)
        out[p + "mlp.up_proj.weight"] = (v.intermediate, v.hidden)
        out[p + "mlp.up_proj.bias"] = (v.intermediate,)
        out[p + "mlp.down_proj.weight"] = (v.hidden, v.intermediate)
        out[p + "mlp.down_proj.bias"] = (v.hidden,)
    m = v.out_hidden
    out["visual.merger.ln_q.weight"] = (v.hidden,)
    out["visual.merger.mlp.0.weight"] = (m, m)
    out["visual.merger.mlp.0.bias"] = (m,)
    out["visual.merger.mlp.2.weight"] = (m, m)
    out["visual.merger.mlp.2.bias"] = (m,)
    # decoder
    out["model.embed_tokens.weight"] = (d.vocab, d.hidden)
    for b in range(d.layers):
        p = f"model.layers.{b}."
        out[p + "input_layernorm.weight"] = (d.hidden,)
        out[p + "post_attention_layernorm.weight"] = (d.hidden,)
        out[p + "self_attn.q_proj.weight"] = (d.q_heads * d.head_dim, d.hidden)
        out[p + "self_attn.q_proj.bias"] = (d.q_heads * d.head_dim,)
        out[p + "self_attn.k_proj.weight"] = (d.kv_heads * d.head_dim, d.hidden)
        out[p + "self_attn.k_proj.bias"] = (d.kv_heads * d.head_dim,)
        out[p + "self_attn.v_proj.weight"] = (d.kv_heads * d.head_dim, d.hidden)
        out[p + "self_attn.v_proj.bias"] = (d.kv_heads * d.head_dim,)
        out[p + "self_attn.o_proj.weight"] = (d.hidden, d.q_heads * d.head_dim)
        out[p + "mlp.gate_proj.weight"] = (d.intermediate, d.hidden)
        out[p + "mlp.up_proj.weight"] = (d.intermediate, d.hidden)
        out[p + "mlp.down_proj.weight"] = (d.hidden, d.intermediate)
    out["model.norm.weight"] = (d.hidden,)
    out["lm_head.weight"] = (d.vocab, d.hidden)
    return out


# What each tensor becomes in the Perseus port (design doc sections 1-2).
ROLES = {
    "visual.patch_embed.proj.weight": "fold temporal axis -> (1280,588) PCMM/EncodedLinear (stage 0 stem); input = encrypted patch pixels",
    "visual.blocks.*.norm1.weight": "folded into attn.qkv rows; Chebyshev RMSNorm cfg fit at site",
    "visual.blocks.*.norm2.weight": "folded into mlp.gate/up rows",
    "visual.blocks.*.attn.qkv.weight": "split Q/K/V -> split-half 80->128 head padding -> rearrange -> block group (K|V|Q, 1536x6144)",
    "visual.blocks.*.attn.qkv.bias": "same head padding/rearrange/group -> 6144, factor 2.0 (ViT convention)",
    "visual.blocks.*.attn.proj.weight": "split-half rows -> rearrange_wo -> block group rows -> (2048x1536)",
    "visual.blocks.*.attn.proj.bias": "residual order -> 1536, factor 1.0",
    "visual.blocks.*.mlp.gate_proj.weight": "fold norm2 gamma -> (1536,3584) gate block (with up: 1536x7168)",
    "visual.blocks.*.mlp.gate_proj.bias": "3584 pad, factor 2.0",
    "visual.blocks.*.mlp.up_proj.weight": "fold norm2 gamma -> (1536,3584) up block",
    "visual.blocks.*.mlp.up_proj.bias": "3584 pad, factor 2.0",
    "visual.blocks.*.mlp.down_proj.weight": "(3584,1536), residual order",
    "visual.blocks.*.mlp.down_proj.bias": "1536, factor 2.0",
    "visual.merger.ln_q.weight": "folded into 4 slices W0_j rows",
    "visual.merger.mlp.0.weight": "split columns into 4 x (1280,5120); rows padded to 1536; see mapping.vision_merger_matrices",
    "visual.merger.mlp.0.bias": "added once after the 4-slice sum; 5120",
    "visual.merger.mlp.2.weight": "(5120,5120) in the decoder blocked layout (10 blocks)",
    "visual.merger.mlp.2.bias": "5120, decoder residual order",
    "model.embed_tokens.weight": "public text embeddings for prefill rows; also the untied generation feedback codebook",
    "model.layers.*.input_layernorm.weight": "folded into q_proj/k_proj/v_proj rows; QKV bias factor 2.0",
    "model.layers.*.post_attention_layernorm.weight": "folded into gate/up rows",
    "model.layers.*.self_attn.q_proj.weight": "(5120,5120) -> pad 8192 -> rearrange -> group (GQA G=5 prefill or expanded decode)",
    "model.layers.*.self_attn.k_proj.weight": "expand 8 KV heads to 40 (x5) -> pad -> rearrange -> kv_cols / decode head-interleaved",
    "model.layers.*.self_attn.v_proj.weight": "same as k_proj",
    "model.layers.*.self_attn.o_proj.weight": "rearrange_wo -> block rows [:5120,:5120] / decode head-interleaved",
    "model.layers.*.self_attn.q_proj.bias": "head-interleaved (decode) and head-grouped (prefill) bias, factor 2.0",
    "model.layers.*.self_attn.k_proj.bias": "repeat x5, interleaved/grouped, factor 2.0",
    "model.layers.*.self_attn.v_proj.bias": "repeat x5, interleaved/grouped, factor 2.0 (fused into K+iV bias in decode)",
    "model.layers.*.mlp.gate_proj.weight": "fold norm2 gamma*(1/xmax) -> (8192,32768), or LLAMA_MLP_SPLIT=4 slices",
    "model.layers.*.mlp.up_proj.weight": "fold norm2 gamma -> (8192,32768), or slices",
    "model.layers.*.mlp.down_proj.weight": "(32768,8192), or slices",
    "model.norm.weight": "folded into lm_head rows; final RMSNorm cfg",
    "lm_head.weight": "untied (152064x5120): K=5 tiles of N=32768, 3 paired complex tiles; CutMax K=5 real tiles; feedback needs embed_tokens too",
}


def stats(spec: ModelSpec | None = None):
    spec = spec or load_spec()
    t = expected_tensors(spec)
    params = sum(int(_prod(s)) for s in t.values())
    return {"tensors": len(t), "params": params, "bf16_bytes": 2 * params}


def _prod(shape) -> int:
    n = 1
    for x in shape:
        n *= int(x)
    return n


def verify_manifest(index_path: str | Path | None = None, spec: ModelSpec | None = None) -> dict:
    """Check the manifest against the checkpoint index (names + total_size) and expected totals."""
    spec = spec or load_spec()
    t = expected_tensors(spec)
    s = stats(spec)
    report = {"tensors": s["tensors"], "params": s["params"], "bf16_bytes": s["bf16_bytes"],
              "expected_tensors": N_TENSORS, "expected_params": PARAM_COUNT, "expected_bf16_bytes": BF16_BYTES,
              "index_checked": False}
    if s["tensors"] != N_TENSORS:
        raise AssertionError(f"manifest has {s['tensors']} tensors, expected {N_TENSORS}")
    if s["params"] != PARAM_COUNT or s["bf16_bytes"] != BF16_BYTES:
        raise AssertionError(f"manifest totals {s['params']} params / {s['bf16_bytes']} bytes do not match")
    if index_path is None:
        # search the usual metadata location
        cand = Path(__file__).resolve().parents[3] / "lingshu_meta" / "model.safetensors.index.json"
        index_path = cand if cand.exists() else None
    if index_path is not None:
        j = json.loads(Path(index_path).read_text(encoding="utf-8"))
        names = set(j["weight_map"])
        missing = sorted(set(t) - names)
        extra = sorted(names - set(t))
        total = int(j.get("metadata", {}).get("total_size", -1))
        report.update(index_checked=True, index_path=str(index_path), missing=missing, extra=extra,
                      index_total_size=total)
        if missing or extra:
            raise AssertionError(f"index mismatch: missing={missing[:5]} extra={extra[:5]}")
        if total != -1 and total != s["bf16_bytes"]:
            raise AssertionError(f"index total_size {total} != manifest {s['bf16_bytes']}")
    return report


if __name__ == "__main__":
    print(json.dumps(verify_manifest(), indent=1))
