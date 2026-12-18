"""Derived cost model (arithmetic only; no measurements claimed).

Two kinds of numbers:

1. Padded Perseus linear MACs: from the geometries in spec.py (blocked prefill
   trims hidden/MLP rows and cols to whole channel blocks; padded head channels
   are still multiplied).  Used to extrapolate the published RTX PRO 6000
   timings.  Published baselines (README.md:44,74,80, p.e.):
     * ViT-B/16 224, 197 tokens, 12 blocks, 768 hidden: 17.7 s / 68.1 GiB
     * Llama-3.1-8B prefill 128 tokens: 53.6 s / 85.1 GiB
     * Llama-3.1-8B decode, 512-token context: 6.11 s/token / 53.2 GiB
2. Ciphertext counts of the blocked layout (nch=512, t=64, two chunks per
   ciphertext) and the LM-head tiles (K = ceil(vocab / N)).
"""
from __future__ import annotations

import json

from .spec import DECODER, N_SLOTS, VISION, DecoderGeometry, VisionGeometry, load_spec

# Published Perseus baselines (RTX PRO 6000, 96 GB, 128-bit security; README.md).
BASELINES = {
    "vit_b16_224": {"seconds": 17.7, "gib": 68.1, "tokens": 197, "layers": 12, "hidden": 768, "inter": 3072},
    "llama31_8b_prefill128": {"seconds": 53.6, "gib": 85.1, "tokens": 128, "layers": 32, "hidden": 4096, "inter": 14336,
                              "kv_heads": 8},
    "llama31_8b_decode512": {"seconds_per_token": 6.11, "gib": 53.2, "layers": 32, "hidden": 4096, "inter": 14336,
                             "kv_heads": 8},
}


def _prod(xs) -> int:
    n = 1
    for x in xs:
        n *= int(x)
    return n


# ── vision tower ────────────────────────────────────────────────────────────────────────────────────────────────────

def vision_cost(spec=None, geom: VisionGeometry = VISION) -> dict:
    spec = spec or load_spec()
    v = spec.vision
    g = geom
    T = 256
    # real (unpadded) MACs per token per block
    real = {
        "qkv": v.hidden * 3 * v.hidden,
        "out": v.hidden * v.hidden,
        "mlp": 3 * v.hidden * v.intermediate,
    }
    # padded Perseus blocked MACs (rows h=1536, heads 128-wide, MLP Ep=3584)
    h, a, Ep = g.Kh * g.nch, g.Ka * g.nch, g.Ep
    padded = {
        "qkv": h * (3 * a),          # K, V, Q head channels (padded 128 each)
        "out": a * h,
        "gate_up": h * (2 * Ep),
        "down": Ep * h,
    }
    per_block_real = sum(real.values())
    per_block_padded = sum(padded.values())
    return {
        "tokens": T,
        "blocks": v.depth,
        "params": 32 * (3 * v.hidden * v.hidden + 3 * v.hidden + v.hidden * v.hidden + v.hidden
                        + 2 * v.hidden * v.intermediate + 2 * v.intermediate
                        + v.hidden * v.intermediate + v.hidden + 2 * v.hidden)
                  + v.hidden * 3 * 2 * 14 * 14 + v.hidden + 2 * (v.out_hidden ** 2 + v.out_hidden) + v.hidden,
        "mac_per_token_block_real": real,
        "mac_per_token_block_real_total": per_block_real,
        "mac_per_token_block_padded": padded,
        "mac_per_token_block_padded_total": per_block_padded,
        "mac_total_real": per_block_real * T * v.depth,
        "mac_total_padded": per_block_padded * T * v.depth,
        "ciphertexts": {
            "input_layout": g.pairs_for_256 * g.Kh,
            "chunks": g.chunks_for_256,
            "pairs": g.pairs_for_256,
            "per_block_linear_out": 2 * (2 * g.Kkv + g.Ka + g.Kh + 2 * g.mlp_blocks + g.Kh),
            # 4 head groups x 4 query chunks x score ciphertexts per query chunk
            "full_attn_score_cts": 4 * 4 * 2,   # offsets 0..255 -> ceil(256/128) = 2 score cts
            "window_attn_score_cts": 4 * 4 * 1,  # own chunk only: offsets 0..63 -> 1 score ct
        },
        "ciphertexts_fullattn_tokens": "256 = 4 chunks of 64 = 2 ciphertext pairs; one window = one chunk",
        "vit_baseline_ratio": (per_block_padded * T * v.depth) / (12 * 197 * (
            1024 * 3072 + 1024 * 1024 + 1024 * 4096 + 4096 * 1024)),
    }


# ── decoder ──────────────────────────────────────────────────────────────────────────────────────────────────────────

def decoder_layer_macs(geom: DecoderGeometry = DECODER) -> dict:
    g = geom
    h, a, Ep = g.Kh * g.nch, g.Ka * g.nch, g.Ep
    # blocked prefill, GQA G=5: K/V blocks Kkv=2, Q blocks Ka=10
    prefill = {
        "qkv": h * (2 * g.Kkv * g.nch + a),
        "out": a * h,
        "gate_up": h * (2 * Ep),
        "down": Ep * h,
    }
    # decode, KV expanded to 40 heads (G=1): Q, K, V, O each hid x hid; MLP padded
    decode = {
        "q": g.hid * g.hid,
        "k": g.hid * g.hid,
        "v": g.hid * g.hid,
        "o": g.hid * g.hid,
        "gate_up": g.hid * (2 * g.E),
        "down": g.E * g.hid,
    }
    # decode with GQA G=5 implemented (K/V only 8 heads = 1024 channels)
    decode_gqa = {
        "q": g.hid * g.hid,
        "k": g.hid * (g.Kkv * g.nch),
        "v": g.hid * (g.Kkv * g.nch),
        "o": g.hid * g.hid,
        "gate_up": g.hid * (2 * g.E),
        "down": g.E * g.hid,
    }
    return {"prefill": prefill, "prefill_total": sum(prefill.values()),
            "decode_expanded": decode, "decode_expanded_total": sum(decode.values()),
            "decode_gqa": decode_gqa, "decode_gqa_total": sum(decode_gqa.values())}


def decoder_prefill_cost(T: int = 128, spec=None, geom: DecoderGeometry = DECODER) -> dict:
    spec = spec or load_spec()
    d = spec.decoder
    g = geom
    m = decoder_layer_macs(g)
    chunks = -(-T // g.t)
    pairs = -(-chunks // 2)
    qkv_blocks = 2 * g.Kkv + g.Ka
    return {
        "T": T, "layers": d.layers, "chunks": chunks, "pairs": pairs,
        "mac_per_token": m["prefill_total"] * d.layers,
        "mac_total": m["prefill_total"] * d.layers * T,
        "ciphertexts_input": pairs * g.Kh,
        "ciphertexts_per_block_linear_out": pairs * (qkv_blocks + g.Kh + 2 * g.mlp_blocks + g.Kh),
        "mlp_blocks": g.mlp_blocks,
        "mlp_split": g.mlp_parts_split,
        "note": "GQA G=5 fits blocked.Blocks for the prefill (Ka=10, Kkv=2); weight plaintexts 1x",
    }


def decoder_decode_cost(spec=None, geom: DecoderGeometry = DECODER, expanded_kv: bool = True,
                        context: int = 128) -> dict:
    spec = spec or load_spec()
    d = spec.decoder
    g = geom
    m = decoder_layer_macs(g)
    per_token = (m["decode_expanded_total"] if expanded_kv else m["decode_gqa_total"]) * d.layers
    # KV cts per token for the complex-packed decode cache (attention.ComplexKVCache):
    # K: groups of t=4 tokens paired into buckets -> evens/odds; V: d_head/2 buckets.
    # Exact count is cache-implementation detail; report the raw slot count instead.
    kv_values_per_layer = (d.kv_heads if not expanded_kv else d.q_heads) * d.head_dim * 2
    return {
        "layers": d.layers, "context": context, "expanded_kv": expanded_kv,
        "mac_per_token": per_token,
        "kv_values_per_token_per_layer": kv_values_per_layer,
        "kv_values_per_token_total": kv_values_per_layer * d.layers,
        "lm_head_mac_padded": g.hid * (5 * g.N),
        "lm_head_mac_real": d.hidden * d.vocab,
        "note": "decode uses padded hid=8192/E=32768 (GQA G=5 rejected: LLAMA_GQA needs unpadded heads; "
                "gqa_dims needs hid % G == 0, 8192 % 5 != 0). Expand K/V x5 for the first port.",
    }


def lm_head_cost(spec=None, geom: DecoderGeometry = DECODER) -> dict:
    spec = spec or load_spec()
    d = spec.decoder
    N = geom.N
    K = -(-d.vocab // N)
    wreal = [min(N, d.vocab - k * N) for k in range(K)]
    return {
        "vocab": d.vocab, "N": N, "tiles": K, "paired_complex_tiles": (K + 1) // 2,
        "tile_valid_columns": wreal,
        "padding_columns": K * N - d.vocab,                  # 11,776 over 5 real tiles
        "paired_capacity_columns": ((K + 1) // 2) * 2 * N,    # 196,608 (6 real-tile slots)
        "paired_padding_columns": ((K + 1) // 2) * 2 * N - d.vocab,  # 44,544
        "weight_mac_padded": geom.hid * (K * N),
        "weight_bytes_bf16_real": 2 * d.vocab * d.hidden,
        "weight_bytes_bf16_padded": 2 * geom.hid * (K * N),
        "cutmax": "K=5 real tiles (cutmax_argmax loops K); paired CutMax/feedback hard-coded K=2; "
                  "full-vocab TFHE argmax exceeds the 65,536 registered-position cap (~154k sign PBS)",
    }


def _ct_bytes(level: int, ring: int = 1 << 16, data_primes: int = 51, bits: int = 34) -> float:
    """Rough ciphertext payload: 2 Rq polys, (51 - level) 34-bit primes, ring coefficients."""
    n = max(1, data_primes - int(level))
    return 2 * n * ring * (bits // 8)


def estimate_all(spec=None) -> dict:
    spec = spec or load_spec()
    v = vision_cost(spec)
    p128 = decoder_prefill_cost(128, spec)
    d = decoder_decode_cost(spec)
    h = lm_head_cost(spec)
    # naive extrapolations from the published baselines (clearly labelled)
    vit_ratio = v["mac_total_padded"] / (12 * 197 * (1024 * 3072 + 1024 * 1024 + 1024 * 4096 + 4096 * 1024))
    llama_prefill_ratio = p128["mac_total"] / (32 * 128 * (4096 * 6144 + 4096 * 4096 + 4096 * 28672 + 14336 * 4096))
    weight_ratio = 66.9 / 16.1
    return {
        "vision": v,
        "decoder_prefill_128": p128,
        "decoder_decode": d,
        "lm_head": h,
        "extrapolation": {
            "vision_seconds_vit_scaled": round(17.7 * vit_ratio, 1),
            "decoder_prefill_seconds_llama_scaled": round(53.6 * llama_prefill_ratio, 1),
            "decoder_decode_seconds_per_token_weight_scaled": round(6.11 * weight_ratio, 1),
            "ratio_vision_vs_vit_macs": round(vit_ratio, 2),
            "ratio_decoder_prefill_vs_llama_macs": round(llama_prefill_ratio, 2),
            "ratio_weights_vs_llama": round(weight_ratio, 2),
            "note": "pure arithmetic scaling of published PRO 6000 numbers; no Qwen measurement exists. "
                    "Prefill is compute-dominated for Llama; decode is partly weight-streaming/refresh-bound; "
                    "vision blocks carry much more per-block overhead (see ViT throughput) than the 32B decoder.",
        },
        "ciphertext_bytes_estimate": {
            "formula": "2 * (51 - level) * 2^16 * 4 bytes (32-bit chain, README: ring 2^16, 51+13 primes)",
            "level_50": _ct_bytes(50), "level_36": _ct_bytes(36), "level_34": _ct_bytes(34), "level_0": _ct_bytes(0),
            "note": "derived payload estimate for planning, not a runtime measurement; key material and plan-specific "
                    "levels differ",
        },
    }


if __name__ == "__main__":
    print(json.dumps(estimate_all(), indent=1, default=list))
