"""Qwen2.5-VL / Lingshu-32B -> Perseus mapping library (Route A research scaffold).

Pure NumPy: no torch, no perseus import, no network, no checkpoint access.  It
holds the verified *geometry and index arithmetic* that the Perseus port needs:
vision window order, 2D vision RoPE, mRoPE position ids and tables, the padded
head layouts Perseus's blocked attention expects, the weight-name manifest and
the ciphertext/cost estimates.  See README.md and ../../design_qwen25vl_perseus.md.
"""

from .spec import (  # noqa: F401
    DecoderSpec,
    VisionSpec,
    ModelSpec,
    VisionGeometry,
    DecoderGeometry,
    load_config,
    load_spec,
)
from .positions import (  # noqa: F401
    WindowPlan,
    window_plan,
    mrope_position_ids,
    mrope_decode_positions,
    mrope_cos_sin,
    mrope_dim_sources,
    vision_rope_angles,
)
from .rope import (  # noqa: F401
    phi_vision,
    inverse_phi_vision,
    to_perseus_table,
    vision_table_from_plan,
    TableRope,
    MropeRope,
)
from .mapping import (  # noqa: F401
    vision_block_matrices,
    vision_merger_matrices,
    decoder_block_matrices,
    decoder_lm_head_matrix,
    vision_phi,
)
from .manifest import (  # noqa: F401
    expected_tensors,
    verify_manifest,
    PARAM_COUNT,
    BF16_BYTES,
)
from .cost import (  # noqa: F401
    vision_cost,
    decoder_prefill_cost,
    decoder_decode_cost,
    lm_head_cost,
    estimate_all,
)
