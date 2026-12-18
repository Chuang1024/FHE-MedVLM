"""Blocked-layout hand-off plans between the vision tower and the decoder.

Two layout problems are solved here in pure NumPy (the encrypted version uses
only Perseus masks + ``prefill.lane_rotate`` + ``split``/``join``):

1. **Image rows into the decoder prefill.**  The 64 merged visual tokens must end
   up at the decoder prompt's 64 image-token positions ``p .. p+63``.  In the
   decoder blocked layout (``nch=512, t=64``) those rows are lanes
   ``(p+r) mod 64`` of chunk ``(p+r)//64`` (pair ``chunk//2``, axis
   ``chunk % 2``).  After the merger's 4-slice sum, merged tokens sit at lanes
   ``i`` (0..15) of the four vision chunks (window order, compact layout).  The
   plan below is a list of masked lane rotations: mask the source lanes, rotate
   by ``(dst_lane - src_lane) mod 64``, move to the target axis (i or 1) and
   accumulate into the target ciphertext pair.  Each move costs one mask + one
   ``lane_rotate`` (2 rotations) + an axis placement; no refresh.

2. **Window attention without a Perseus patch (fallback).**  With ``t=64`` one
   window (8x8 patches) is exactly one chunk.  Running a window block as four
   T=64 bidirectional calls (``Chunks(64, 64, bidir=True, keys=64, base=64*w)``,
   one per window) needs only ``split``/``join`` at full-attention boundaries:
   a T=64 single-chunk call uses the real axis of pair 0; four chunks join into
   the T=256 layout as pair0 = join(c0, c1), pair1 = join(c2, c3).  This costs 2x
   the linear ciphertexts of the packed 4-chunk layout (each T=64 call wastes
   the imaginary axis), so it is a milestone-1 / no-patch fallback, not the
   production path.
"""
from __future__ import annotations

import dataclasses
import json

import numpy as np

from .positions import WindowPlan, mrope_position_ids, window_plan
from .spec import DECODER, NCH, DecoderGeometry


@dataclasses.dataclass(frozen=True)
class Move:
    """Masked lane rotation from one chunk axis to another (nch channels at once)."""
    src_pair: int
    src_half: int
    src_lanes: tuple[int, ...]
    dst_pair: int
    dst_half: int
    rotate: int                    # lane_rotate step: out[(i + rotate) % t] = in[i]
    dst_lanes: tuple[int, ...]

    @property
    def key(self):
        return (self.src_pair, self.src_half, self.dst_pair, self.dst_half, self.rotate)


def image_positions(input_ids, image_token_id: int = 151655) -> np.ndarray:
    """Indices of the image placeholder tokens in the prompt (contiguous 64)."""
    ids = np.asarray(input_ids, dtype=np.int64).reshape(-1)
    return np.flatnonzero(ids == image_token_id)


def image_row_targets(image_pos: int, n_visual: int = 64, t: int = 64) -> list[dict]:
    """Raster visual token r -> decoder blocked (chunk, lane, pair, half), row p+r."""
    out = []
    for r in range(n_visual):
        row = int(image_pos) + r
        chunk = row // t
        out.append({"r": r, "row": row, "chunk": chunk, "pair": chunk // 2, "half": chunk % 2,
                    "lane": row % t})
    return out


def window_token_map(plan: WindowPlan, t: int = 64, compact: bool = True) -> list[dict]:
    """Window-order merged tokens: (chunk, lane, original group, raster index).

    Compact layout: chunk w, lane i (0..15) holds group ``plan.window_order[16*w+i]``;
    that group is raster token ``window_order[16*w+i]``.  HF layout: chunk w,
    lanes 4i..4i+3 hold group ``window_order[16*w+i]``; report lane 4i (the
    merger's grouping is then consecutive lanes).
    """
    g = plan.groups_per_window
    out = []
    for w in range(plan.n_windows):
        for i in range(g):
            grp = int(plan.window_order[w * g + i])
            lane = i if compact else 4 * i
            out.append({"window": w, "chunk": w, "lane": lane, "group": grp, "raster": grp,
                        "compact": compact})
    return out


def image_scatter_plan(plan: WindowPlan, image_pos: int, t: int = 64,
                       compact: bool = True) -> list[Move]:
    """Moves taking merger outputs (lanes 0..15 of the 4 vision chunks) to the
    decoder image rows p..p+63.  ``compact=True`` assumes the 4-slice merger sum
    (merged token i at lane i of chunk w).  ``compact=False`` assumes HF order
    (merged token i at lane 4i); the moves are then per-patch to 4i lanes and
    need a lane compaction first (not generated here)."""
    if not compact:
        raise NotImplementedError("image_scatter_plan: use compact=True layout")
    targets = {x["r"]: x for x in image_row_targets(image_pos, plan.n_groups, t)}
    groups: dict[tuple, list[tuple[int, int]]] = {}
    for wt in window_token_map(plan, t=t, compact=True):
        r = wt["raster"]
        tgt = targets[r]
        src_lane = wt["lane"]
        rot = (tgt["lane"] - src_lane) % t
        key = (wt["chunk"] // 2, wt["chunk"] % 2, tgt["pair"], tgt["half"], rot)
        groups.setdefault(key, []).append((src_lane, tgt["lane"]))
    moves = []
    for (sp, sh, dp, dh, rot), pairs in sorted(groups.items()):
        src = tuple(sorted(p[0] for p in pairs))
        dst = tuple(sorted(p[1] for p in pairs))
        # cyclic rotation maps src_lane -> (src_lane + rot) % t; verify exact
        got = tuple(sorted((s + rot) % t for s in src))
        if got != dst:
            raise AssertionError((key := (sp, sh, dp, dh, rot), src, dst, got))
        moves.append(Move(sp, sh, src, dp, dh, rot, dst))
    # every target lane covered exactly once
    covered = []
    for m in moves:
        covered += [(m.dst_pair, m.dst_half, l) for l in m.dst_lanes]
    want = sorted((x["pair"], x["half"], x["lane"]) for x in targets.values())
    if sorted(covered) != want:
        raise AssertionError("image scatter plan does not cover the image rows exactly once")
    return moves


def simulate_scatter(plan: WindowPlan, image_pos: int, moves: list[Move], t: int = 64,
                     n_pairs: int | None = None) -> np.ndarray:
    """Token-identity simulation of the scatter at the blocked slot level.

    Returns a (n_rows, 2, t) array of token identities: [pair*2 + half][lane]
    holds the raster token id placed there, or -1.  Row r is image token r.
    """
    n_chunks = 64 // t + 2
    need = max([m.dst_pair for m in moves] + [m.src_pair for m in moves] + [0]) + 1
    n_pairs = max(n_pairs or 1, need)
    src = np.full((n_pairs, 2, t), -1, dtype=np.int64)
    for wt in window_token_map(plan, t=t, compact=True):
        ch = wt["chunk"]
        src[ch // 2, ch % 2, wt["lane"]] = wt["raster"]
    dst = np.full_like(src, -1)
    for m in moves:
        vals = src[m.src_pair, m.src_half, list(m.src_lanes)]
        if (vals < 0).any():
            raise AssertionError(f"empty source lane in move {m}")
        for lane, v in zip(m.src_lanes, vals):
            l2 = (lane + m.rotate) % t
            if dst[m.dst_pair, m.dst_half, l2] != -1:
                raise AssertionError("collision in scatter")
            dst[m.dst_pair, m.dst_half, l2] = v
    return dst


def verify_scatter(plan: WindowPlan, image_pos: int, t: int = 64) -> None:
    moves = image_scatter_plan(plan, image_pos, t=t)
    dst = simulate_scatter(plan, image_pos, moves, t=t)
    for r in range(plan.n_groups):
        row = image_pos + r
        if dst[row // (2 * t), (row // t) % 2, row % t] != r:
            raise AssertionError(f"raster token {r} not at row {row}")


# ── window fallback: four T=64 calls join into the T=256 layout ──────────────────────────────────────────────────────

def window_fallback(plan: WindowPlan, t: int = 64) -> dict:
    """Parameters of the no-patch window block: 4 calls, one per window.

    Each call: prompt = that window's 64 patches (window order), Chunks(T=64, t=64,
    bidir=True, keys=64, base=64*w) so the absolute positions 64w..64w+63 index
    the 256-row vision RoPE table; output = pair 0 real axis.  Join:
    pair0 = c0 + i*c1, pair1 = c2 + i*c3.  Split for the next window block:
    c0 = Re(pair0), c1 = Im(pair0), c2 = Re(pair1), c3 = Im(pair1) (split()
    returns 2 Re / 2 Im; halve with the masks).
    """
    if plan.patches_per_window != t:
        raise ValueError(f"window fallback needs patches_per_window == t, got {plan.patches_per_window} vs {t}")
    out = []
    for w in range(plan.n_windows):
        lo, hi = plan.group_boundaries[w], plan.group_boundaries[w + 1]
        out.append({
            "window": w, "base": t * w, "chunk": w, "pair": w // 2, "half": w % 2,
            "patch_positions": list(range(t * w, t * (w + 1))),
            "groups": [int(g) for g in plan.window_order[lo:hi]],
        })
    return {"calls": out, "join": "pair0=join(c0,c1); pair1=join(c2,c3)",
            "linear_ct_factor": 2.0,
            "attention_offsets": "own chunk only: 64 offsets vs 255 for the 4-chunk full attention",
            "note": "T=64 call uses the real axis only: 2x the linear ciphertexts of the packed layout"}


def handoff_brief(grid_thw=(1, 16, 16), image_pos: int = 20, t: int = 64) -> dict:
    """Everything the runner needs for the image hand-off, for one prompt."""
    plan = window_plan(grid_thw)
    moves = image_scatter_plan(plan, image_pos, t=t)
    return {
        "grid_thw": tuple(grid_thw),
        "image_pos": int(image_pos),
        "image_rows": [int(image_pos), int(image_pos) + plan.n_groups - 1],
        "windows": plan.n_windows,
        "patches_per_window": plan.patches_per_window,
        "window_order_head": plan.window_order[:8].tolist(),
        "raster_source_head": plan.reverse_indices[:8].tolist(),
        "moves": [dataclasses.asdict(m) for m in moves],
        "n_moves": len(moves),
        "n_lane_rotations": sum(1 for m in moves if m.rotate != 0),
    }


if __name__ == "__main__":
    print(json.dumps(handoff_brief(), indent=1))
