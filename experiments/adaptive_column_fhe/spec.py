"""Fixed public geometry for the vision-block-0 FFN study.

The numbers are read from the official Lingshu-32B config at the pinned
revision (``vision_config``): 256 patches of 1280 features, 3456 hidden, 1280
output.  Perseus n32 provides S=32768 real slots (N=65536 complex ring, the
real payload uses one slot per coefficient pair); with M=256 tokens per column
pack the pack width is P=S/M=128.  1280/128 = 10 input packs, 3456/128 = 27
hidden packs and 1280/128 = 10 output packs, with no padding.

The module also defines the block-0 FFN tensor names; all weights are public.
"""
from __future__ import annotations

M = 256          # visual patch tokens (16 x 16)
S = 32768        # actual real slots of the Perseus n32 session used here
P = S // M       # 128 columns per column-packed ciphertext
INPUT = 1280
HIDDEN = 3456
OUTPUT = 1280
I_PACKS = INPUT // P
H_PACKS = HIDDEN // P
O_PACKS = OUTPUT // P
B_DEFAULT = 8    # BSGS baby-step count dividing P
EPS = 1e-6       # Qwen2RMSNorm variance_epsilon
PATCH_GRID = (16, 16)
FULL_ATTENTION_BLOCKS = (7, 15, 23, 31)
VISION_BLOCKS = 32
HEADS = 16
HEAD_DIM = 80
WINDOW_PATCHES = 64

FFN_WEIGHTS = {
    "norm2": "visual.blocks.0.norm2.weight",
    "gate_w": "visual.blocks.0.mlp.gate_proj.weight",
    "gate_b": "visual.blocks.0.mlp.gate_proj.bias",
    "up_w": "visual.blocks.0.mlp.up_proj.weight",
    "up_b": "visual.blocks.0.mlp.up_proj.bias",
    "down_w": "visual.blocks.0.mlp.down_proj.weight",
    "down_b": "visual.blocks.0.mlp.down_proj.bias",
}
BLOCK0_WEIGHTS = [
    "visual.patch_embed.proj.weight",
    "visual.blocks.0.norm1.weight", "visual.blocks.0.norm2.weight",
    "visual.blocks.0.attn.qkv.weight", "visual.blocks.0.attn.qkv.bias",
    "visual.blocks.0.attn.proj.weight", "visual.blocks.0.attn.proj.bias",
    "visual.blocks.0.mlp.gate_proj.weight", "visual.blocks.0.mlp.gate_proj.bias",
    "visual.blocks.0.mlp.up_proj.weight", "visual.blocks.0.mlp.up_proj.bias",
    "visual.blocks.0.mlp.down_proj.weight", "visual.blocks.0.mlp.down_proj.bias",
]


def check_geometry(m: int = M, p: int = P, s: int = S, c_in: int = INPUT,
                   c_hid: int = HIDDEN, c_out: int = OUTPUT) -> dict:
    """Explicit divisibility/padding report; the production layout is exact."""
    return {
        "M": m, "P": p, "S": s, "S_equals_MxP": m * p == s,
        "input_packs": -(-c_in // p), "input_padding_columns": (-c_in) % p,
        "hidden_packs": -(-c_hid // p), "hidden_padding_columns": (-c_hid) % p,
        "output_packs": -(-c_out // p), "output_padding_columns": (-c_out) % p,
        "exact_no_padding": (m * p == s and c_in % p == 0 and c_hid % p == 0 and c_out % p == 0),
    }
