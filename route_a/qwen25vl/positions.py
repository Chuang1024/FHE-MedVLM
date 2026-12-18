"""Index arithmetic verified against transformers 4.51.3 Qwen2.5-VL.

Two different RoPE schemes are needed:

* vision tower: 2D RoPE, theta=10000, head_dim=80 (Qwen2_5_VisionRotaryEmbedding,
  Qwen2_5_VisionTransformerPretrainedModel.rot_pos_emb);
* decoder: 3-axis mRoPE, theta=1e6, head_dim=128, mrope_section=[16,24,24]
  (Qwen2_5_VLRotaryEmbedding + apply_multimodal_rotary_pos_emb), with position ids
  from Qwen2_5_VLForConditionalGeneration.get_rope_index.

Reference file (downloaded, not shipped): work/route_a/tmp/qwen_ref/modeling_qwen2_5_vl.py
line numbers below refer to it.
"""
from __future__ import annotations

import dataclasses

import numpy as np


# ── vision: window permutation (get_window_index / rot_pos_emb) ─────────────────────────────────────────────────────

@dataclasses.dataclass(frozen=True)
class WindowPlan:
    """The window permutation of one image (grid_thw with t=1).

    Attributes use HF's vocabulary:
      * ``window_index``: merged-group indices in window order (HF ``window_index``);
        each merged group is a 2x2 block of patches = 4 consecutive patches of the
        processor's patch order.
      * ``group_boundaries``: cumulative merged-token boundaries per window
        (e.g. [0, 16, 32, 48, 64]).
      * ``patch_order``: original patch index (processor order, 0..255) for every
        position in window order (length n_patches).
      * ``coords``: (h, w) grid coordinate of every position in window order;
        this is what the 2D vision RoPE indexes (rot_pos_emb).
      * ``reverse_indices``: argsort(window_index): after merger, raster token r is
        window-order merged token ``reverse_indices[r]``.
      * ``merger_groups``: the 4 window-order patch positions of each merged token
        (window order): [(0,1,2,3), (4,5,6,7), ...] for t=1, merge=2, patch=14.
    """
    grid_t: int
    grid_h: int
    grid_w: int
    merge: int
    patch: int
    window: int
    window_order: np.ndarray          # merged-group indices, window order
    group_boundaries: np.ndarray      # (n_windows + 1,) merged-token boundaries
    patch_order: np.ndarray           # (n_patches,) original patch index
    coords: np.ndarray                # (n_patches, 2) (h, w) per window-order position
    reverse_indices: np.ndarray
    n_windows: int
    patches_per_window: int
    groups_per_window: int
    n_patches: int
    n_groups: int

    @property
    def raster_merged_to_window(self) -> np.ndarray:
        """raster merged token r -> window-order merged token index (HF reverse_indices)."""
        return self.reverse_indices

    def window_of_group(self) -> np.ndarray:
        """Original merged-group index -> window ordinal."""
        out = np.empty(self.n_groups, dtype=np.int64)
        for w in range(self.n_windows):
            lo, hi = self.group_boundaries[w], self.group_boundaries[w + 1]
            for pos in range(lo, hi):
                out[self.window_order[pos]] = w
        return out

    def window_of_raster(self) -> np.ndarray:
        """Raster merged token index -> window ordinal."""
        wog = self.window_of_group()
        return np.array([wog[r] for r in range(self.n_groups)], dtype=np.int64)

    def compact_patch_order(self) -> np.ndarray:
        """Alternative patch order for the 4-slice merger (see mapping/handoff).

        Within each window chunk (64 lanes), group i's 4 patches sit at lanes
        i, i+16, i+32, i+48 instead of 4i..4i+3.  Window attention and full
        attention are permutation-equivariant, so this is the same model; it makes
        the merger gather a set of four uniform lane rotations (-16*j).
        """
        g = self.groups_per_window
        if g * 4 != self.patches_per_window:
            raise ValueError("compact layout needs the window to be 4 groups wide")
        lanes = []
        for w in range(self.n_windows):
            groups = self.window_order[self.group_boundaries[w]:self.group_boundaries[w + 1]]
            chunk = np.empty(self.patches_per_window, dtype=np.int64)
            for i in range(g):
                grp = int(groups[i])
                for slot in range(4):
                    chunk[i + g * slot] = grp * 4 + slot
            lanes.append(chunk)
        return np.concatenate(lanes)

    def compact_merger_sources(self) -> np.ndarray:
        """(n_groups, 4) lane indices (within the window's 64-lane chunk) of the
        4 patches of each merged token in compact layout, in window order."""
        g = self.groups_per_window
        out = []
        for w in range(self.n_windows):
            for i in range(g):
                out.append([i + g * slot for slot in range(4)])
        return np.asarray(out, dtype=np.int64)

    def compact_raster_index(self) -> np.ndarray:
        """Window-order merged token index -> raster merged token index (HF groups)."""
        return self.window_order.copy()


def window_plan(grid_thw, spatial_merge_size: int = 2, patch_size: int = 14,
                window_size: int = 112) -> WindowPlan:
    """HF Qwen2_5_VisionTransformerPretrainedModel.get_window_index + rot_pos_emb.

    ``grid_thw``: (t, h, w) in *patch* units (224x224 -> (1, 16, 16)).
    """
    gt, gh, gw = (int(x) for x in grid_thw)
    merge = int(spatial_merge_size)
    if gh % merge or gw % merge:
        raise ValueError("grid must be divisible by spatial_merge_size")
    lh, lw = gh // merge, gw // merge
    wsize = int(window_size) // merge // int(patch_size)
    if wsize < 1:
        raise ValueError("window smaller than one merged patch group")

    # get_window_index: pad to a whole number of windows (HF adds a full window
    # even when divisible: pad = W - n % W; empty windows are then dropped by
    # unique_consecutive on cu_seqlens).
    pad_h = wsize - lh % wsize
    pad_w = wsize - lw % wsize
    nwh = (lh + pad_h) // wsize
    nww = (lw + pad_w) // wsize
    index = np.arange(gt * lh * lw, dtype=np.int64).reshape(gt, lh, lw)
    padded = np.full((gt, lh + pad_h, lw + pad_w), -100, dtype=np.int64)
    padded[:, :lh, :lw] = index
    # (t, nh, W, nw, W) -> (t, nh, nw, W, W) -> (t, nh*nw, W*W)
    blocks = padded.reshape(gt, nwh, wsize, nww, wsize).transpose(0, 1, 3, 2, 4).reshape(gt, nwh * nww, wsize, wsize)
    seqlens = (blocks != -100).sum(axis=(2, 3)).reshape(-1)          # per window (t-major), groups
    new_index = blocks.reshape(-1)
    new_index = new_index[new_index != -100]
    window_order = new_index.astype(np.int64)

    # merged-token boundaries in window order, duplicates removed (HF unique_consecutive)
    bounds = np.concatenate([[0], np.cumsum(seqlens)])
    keep = np.concatenate([[True], np.diff(bounds) != 0])
    group_bounds = bounds[keep].astype(np.int64)
    n_windows = len(group_bounds) - 1
    # per-window patch counts (groups * merge^2)
    patch_bounds = group_bounds * (merge * merge)

    n_groups = gt * lh * lw
    n_patches = n_groups * merge * merge
    patch_order = np.empty(n_patches, dtype=np.int64)
    coords = np.empty((n_patches, 2), dtype=np.int64)
    for i, g in enumerate(window_order):
        for k in range(merge * merge):
            pos = int(i) * merge * merge + k
            patch_order[pos] = int(g) * (merge * merge) + k
            if gt == 1:
                gh_i, gw_i = int(g) // lw, int(g) % lw
            else:
                # group index = frame * (lh*lw) + gh*lw + gw
                rem = int(g) % (lh * lw)
                gh_i, gw_i = rem // lw, rem % lw
            a, b = divmod(k, merge)
            coords[pos] = (merge * gh_i + a, merge * gw_i + b)

    per_win_groups = np.diff(group_bounds)
    if len(set(per_win_groups.tolist())) != 1:
        raise ValueError("scaffold assumes equal window sizes (224x224: 4 windows of 16 merged groups)")
    reverse = np.argsort(window_order).astype(np.int64)
    return WindowPlan(
        grid_t=gt, grid_h=gh, grid_w=gw, merge=merge, patch=int(patch_size), window=int(window_size),
        window_order=window_order, group_boundaries=group_bounds, patch_order=patch_order, coords=coords,
        reverse_indices=reverse, n_windows=n_windows,
        patches_per_window=int(per_win_groups[0]) * merge * merge,
        groups_per_window=int(per_win_groups[0]), n_patches=n_patches, n_groups=n_groups,
    )


# ── vision: 2D RoPE angles ──────────────────────────────────────────────────────────────────────────────────────────

def vision_rope_angles(coords, head_dim: int = 80, theta: float = 10000.0):
    """HF Qwen2_5_VisionRotaryEmbedding + rot_pos_emb + emb.cat((r, r)).

    Returns (cos, sin) of shape (T, head_dim).  ``coords``: (T, 2) (h, w).
    For head_dim=80: 20 frequencies per axis, cos = [c_h, c_w, c_h, c_w].
    """
    coords = np.asarray(coords, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] != 2:
        raise ValueError("coords must be (T, 2)")
    half = head_dim // 2                       # 40
    inv_freq = 1.0 / (theta ** (np.arange(0, half, 2, dtype=np.float64) / half))  # 20
    fh = coords[:, 0:1] * inv_freq[None, :]
    fw = coords[:, 1:2] * inv_freq[None, :]
    emb = np.concatenate([fh, fw], axis=1)     # 40
    emb = np.concatenate([emb, emb], axis=1)   # 80
    return np.cos(emb), np.sin(emb)


# ── decoder: mRoPE position ids (get_rope_index) ────────────────────────────────────────────────────────────────────

def mrope_position_ids(input_ids, image_grid_thw=None, video_grid_thw=None,
                       image_token_id: int = 151655, video_token_id: int = 151656,
                       vision_start_token_id: int = 151652, spatial_merge_size: int = 2,
                       tokens_per_second: int = 2):
    """HF Qwen2_5_VLForConditionalGeneration.get_rope_index for batch size 1.

    Returns (position_ids (3, T) int64 [t; h; w], mrope_position_delta int).
    """
    ids = np.asarray(input_ids, dtype=np.int64).reshape(-1)
    T = int(len(ids))
    if image_grid_thw is None and video_grid_thw is None:
        pos = np.arange(T, dtype=np.int64)
        return np.stack([pos, pos, pos], axis=0), 0

    image_grid_thw = [] if image_grid_thw is None else [tuple(int(x) for x in g) for g in np.asarray(image_grid_thw).reshape(-1, 3)]
    video_grid_thw = [] if video_grid_thw is None else [tuple(int(x) for x in g) for g in np.asarray(video_grid_thw).reshape(-1, 3)]
    tokens = ids.tolist()
    starts = np.flatnonzero(ids == vision_start_token_id)
    nxt = ids[np.minimum(starts + 1, T - 1)] if len(starts) else np.array([], dtype=np.int64)
    image_nums = int((nxt == image_token_id).sum())
    video_nums = int((nxt == video_token_id).sum())

    chunks: list[np.ndarray] = []
    st = 0
    image_index = video_index = 0
    remain_images, remain_videos = image_nums, video_nums
    for _ in range(image_nums + video_nums):
        if image_token_id in tokens and remain_images > 0:
            ed_image = tokens.index(image_token_id, st)
        else:
            ed_image = len(tokens) + 1
        if video_token_id in tokens and remain_videos > 0:
            ed_video = tokens.index(video_token_id, st)
        else:
            ed_video = len(tokens) + 1
        if ed_image < ed_video:
            t, h, w = image_grid_thw[image_index]
            image_index += 1
            remain_images -= 1
            ed = ed_image
            second_per_grid_t = 0
        else:
            t, h, w = video_grid_thw[video_index]
            video_index += 1
            remain_videos -= 1
            ed = ed_video
            second_per_grid_t = 1.0
        llm_grid_t = int(t)
        llm_grid_h = int(h) // spatial_merge_size
        llm_grid_w = int(w) // spatial_merge_size
        text_len = ed - st
        st_idx = int(chunks[-1].max()) + 1 if chunks else 0
        if text_len:
            chunks.append(np.arange(text_len, dtype=np.int64).reshape(1, -1).repeat(3, axis=0) + st_idx)
        rng_t = np.arange(llm_grid_t, dtype=np.int64).reshape(-1, 1)
        expanded = np.broadcast_to(rng_t, (llm_grid_t, llm_grid_h * llm_grid_w))
        time_tensor = expanded * (second_per_grid_t * tokens_per_second if second_per_grid_t else 0)
        t_index = np.asarray(time_tensor, dtype=np.int64).flatten()
        h_index = np.broadcast_to(np.arange(llm_grid_h, dtype=np.int64).reshape(1, -1, 1),
                                  (llm_grid_t, llm_grid_h, llm_grid_w)).flatten()
        w_index = np.broadcast_to(np.arange(llm_grid_w, dtype=np.int64).reshape(1, 1, -1),
                                  (llm_grid_t, llm_grid_h, llm_grid_w)).flatten()
        block = np.stack([t_index, h_index, w_index], axis=0) + text_len + st_idx
        chunks.append(block)
        st = ed + llm_grid_t * llm_grid_h * llm_grid_w
    if st < len(tokens):
        st_idx = int(chunks[-1].max()) + 1 if chunks else 0
        text_len = len(tokens) - st
        chunks.append(np.arange(text_len, dtype=np.int64).reshape(1, -1).repeat(3, axis=0) + st_idx)
    position_ids = np.concatenate(chunks, axis=1).reshape(3, -1)
    if position_ids.shape[1] != T:
        raise ValueError(f"rope index produced {position_ids.shape[1]} positions for {T} tokens")
    delta = int(position_ids.max()) + 1 - T
    return position_ids, delta


def mrope_decode_positions(prompt_len: int, n_new: int, rope_delta: int) -> np.ndarray:
    """Position ids of generated tokens (HF forward: cache_position + rope_deltas).

    Sequence index ``i`` (>= prompt_len) gets the same scalar on all three axes:
    ``i + rope_delta``.
    """
    idx = np.arange(prompt_len, prompt_len + n_new, dtype=np.int64)
    pos = idx + int(rope_delta)
    return np.stack([pos, pos, pos], axis=0)


def mrope_generation_positions(prompt_positions, n_new: int, rope_delta: int) -> np.ndarray:
    """(3, prompt_len + n_new): prompt ids followed by generated ids."""
    prompt_positions = np.asarray(prompt_positions, dtype=np.int64)
    if prompt_positions.ndim != 2 or prompt_positions.shape[0] != 3:
        raise ValueError("prompt_positions must be (3, T)")
    T = prompt_positions.shape[1]
    gen = mrope_decode_positions(T, n_new, rope_delta)
    return np.concatenate([prompt_positions, gen], axis=1)


# ── decoder: mRoPE angles ────────────────────────────────────────────────────────────────────────────────────────────

def mrope_dim_sources(head_dim: int = 128, mrope_section=(16, 24, 24)):
    """Per head dim: (position axis, frequency index) actually used by HF 4.51.3.

    apply_multimodal_rotary_pos_emb does
        mrope_section = mrope_section * 2                 # [32, 48, 48]
        cos = cat([m[i % 3] for i, m in enumerate(cos.split(mrope_section, -1))], -1)
    on the 128-wide duplicated cos (emb = cat(freqs, freqs)).  The result is the
    *mixed* mapping below (verified numerically against that formula):
        dims   0..31: temporal, freqs 0..31
        dims  32..63: height,   freqs 32..63
        dims  64..79: height,   freqs 0..15
        dims  80..127: width,   freqs 16..63
    The two halves are NOT equal; rotate_half still pairs j with j+64, so a
    Perseus RoPE table must carry independent cos/sin for both halves.
    """
    half = head_dim // 2
    if 2 * sum(mrope_section) != head_dim:
        raise ValueError(f"2 * sum(mrope_section) must equal head_dim ({head_dim})")
    pos_axis = np.empty(head_dim, dtype=np.int64)
    freq = np.empty(head_dim, dtype=np.int64)
    edges = np.cumsum([2 * s for s in mrope_section])
    lo = 0
    for seg, hi in enumerate(edges):
        for d in range(lo, hi):
            pos_axis[d] = seg % 3
            freq[d] = d % half
        lo = hi
    return pos_axis, freq


def mrope_cos_sin(position_ids, head_dim: int = 128, theta: float = 1_000_000.0,
                  mrope_section=(16, 24, 24)):
    """HF Qwen2_5_VLRotaryEmbedding.forward + apply_multimodal_rotary_pos_emb.

    ``position_ids``: (3, T) [t; h; w].  Returns (cos, sin) of shape (T, head_dim)
    *before* rotate_half.  attention_scaling is 1.0 (default rope type).
    """
    pos = np.asarray(position_ids, dtype=np.float64)
    if pos.ndim != 2 or pos.shape[0] != 3:
        raise ValueError("position_ids must be (3, T)")
    half = head_dim // 2
    inv_freq = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float64) / head_dim))
    freqs = pos[:, :, None] * inv_freq[None, None, :]          # (3, T, half)
    emb = np.concatenate([freqs, freqs], axis=-1)              # (3, T, head_dim)
    cos3, sin3 = np.cos(emb), np.sin(emb)
    edges = np.cumsum([2 * s for s in mrope_section])[:-1]
    cos = np.concatenate([part[i % 3] for i, part in enumerate(np.split(cos3, edges, axis=-1))], axis=-1)
    sin = np.concatenate([part[i % 3] for i, part in enumerate(np.split(sin3, edges, axis=-1))], axis=-1)
    return cos, sin
