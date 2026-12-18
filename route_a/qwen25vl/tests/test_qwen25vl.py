"""Pure-NumPy verification of the Qwen2.5-VL -> Perseus mapping (no perseus import).

Run:  python -m unittest -v route_a.qwen25vl.tests.test_qwen25vl
"""
from __future__ import annotations

import dataclasses
import unittest

import numpy as np

from route_a.qwen25vl import cost, handoff, manifest, mapping, positions, rope, spec
from route_a.qwen25vl.spec import DECODER, VISION


def rotate_half(x):
    h = x.shape[-1] // 2
    return np.concatenate([-x[..., h:], x[..., :h]], axis=-1)


def rot_n2(x):
    """Perseus rotate(x, N/2) on a single head vector: partner is j + d_head/2."""
    h = x.shape[-1] // 2
    return np.concatenate([x[..., h:], x[..., :h]], axis=-1)


class TestSpec(unittest.TestCase):
    def test_config(self):
        s = spec.load_spec()
        s.validate()
        self.assertEqual((s.vision.depth, s.vision.hidden, s.vision.heads, s.vision.head_dim), (32, 1280, 16, 80))
        self.assertEqual((s.vision.intermediate, s.vision.fullatt, s.vision.window), (3456, (7, 15, 23, 31), 112))
        self.assertEqual((s.decoder.layers, s.decoder.hidden, s.decoder.q_heads, s.decoder.kv_heads), (64, 5120, 40, 8))
        self.assertEqual((s.decoder.intermediate, s.decoder.vocab, s.decoder.mrope_section), (27648, 152064, (16, 24, 24)))
        self.assertEqual(s.patches_224, 256)
        self.assertEqual(s.visual_tokens_224, 64)

    def test_vision_geometry(self):
        g = VISION
        self.assertEqual((g.hid, g.dim, g.H, g.H_real, g.head_real), (2048, 1280, 16, 16, 80))
        self.assertEqual((g.t, g.t_dims, g.d_head, g.d_head_real), (64, 16, 128, 80))
        self.assertEqual((g.tH, g.tH_group), (256, 256))
        self.assertEqual((g.K, g.Kh, g.Ka, g.hg, g.Kkv), (4, 3, 4, 4, 4))
        self.assertEqual((g.Ep, g.mlp_blocks, g.residual_channels), (3584, 7, 1536))
        self.assertEqual((g.chunks_for_256, g.pairs_for_256), (4, 2))
        # the constraints blocked.Blocks.__post_init__ checks
        self.assertEqual(g.hid % g.nch, 0)
        self.assertLessEqual(g.t, g.d_head)
        self.assertEqual(g.nch % g.d_head, 0)
        g.validate()

    def test_decoder_geometry(self):
        g = DECODER
        self.assertEqual((g.hid, g.dim, g.H, g.H_real, g.head_real), (8192, 5120, 64, 40, 128))
        self.assertEqual((g.t, g.tH, g.tH_group, g.K, g.Kh, g.Ka, g.Kkv, g.hg, g.G), (64, 256, 256, 16, 10, 10, 2, 4, 5))
        self.assertEqual((g.Ep, g.mlp_blocks), (27648, 54))
        self.assertEqual(g.mlp_parts_split, ((0, 16384, 16384), (16384, 8192, 8192), (24576, 2048, 2048), (26624, 1024, 1024)))
        # Blocks.__post_init__ conditions for G=5 with padded heads
        self.assertEqual(g.Ka % g.G, 0)
        self.assertEqual(g.H_real % (g.G * g.hg), 0)
        self.assertEqual(g.t_decode, 4)
        g.validate()


class TestManifest(unittest.TestCase):
    def test_totals(self):
        r = manifest.verify_manifest()
        self.assertEqual(r["tensors"], 1161)
        self.assertEqual(r["params"], 33_452_718_336)
        self.assertEqual(r["bf16_bytes"], 66_905_436_672)
        self.assertEqual(r["bf16_bytes"], 66905436672)   # index metadata total_size (66.91 GB)
        t = manifest.expected_tensors()
        self.assertEqual(t["visual.patch_embed.proj.weight"], (1280, 3, 2, 14, 14))
        self.assertEqual(t["visual.merger.mlp.0.weight"], (5120, 5120))
        self.assertEqual(t["model.layers.0.self_attn.k_proj.weight"], (1024, 5120))
        self.assertEqual(t["lm_head.weight"], (152064, 5120))

    def test_index_reference(self):
        """If the cached index exists, names and total_size agree exactly."""
        r = manifest.verify_manifest()
        if not r["index_checked"]:
            self.skipTest("lingshu_meta/model.safetensors.index.json not present")
        self.assertEqual(r["missing"], [])
        self.assertEqual(r["extra"], [])


class TestWindow(unittest.TestCase):
    def test_224_window_order(self):
        p = positions.window_plan((1, 16, 16))
        self.assertEqual((p.n_windows, p.patches_per_window, p.groups_per_window, p.n_patches), (4, 64, 16, 256))
        self.assertEqual(p.group_boundaries.tolist(), [0, 16, 32, 48, 64])
        # window 0 = merged rows 0..3 x cols 0..3 of an 8x8 merged grid
        self.assertEqual(p.window_order[:16].tolist(), [0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 24, 25, 26, 27])
        self.assertEqual(p.window_order[16:20].tolist(), [4, 5, 6, 7])
        self.assertEqual(p.window_order[32:36].tolist(), [32, 33, 34, 35])
        self.assertEqual(p.window_order[48:52].tolist(), [36, 37, 38, 39])
        # coords follow rot_pos_emb: (h, w) in patch units 0..15
        self.assertEqual(tuple(p.coords[0]), (0, 0))
        self.assertEqual(tuple(p.coords[3]), (1, 1))
        self.assertEqual(tuple(p.coords[4]), (0, 2))
        self.assertEqual(tuple(p.coords[63]), (7, 7))
        self.assertEqual(tuple(p.coords[64]), (0, 8))
        self.assertEqual(tuple(p.coords[255]), (15, 15))
        # reverse_indices: raster r -> window position
        for r in range(64):
            self.assertEqual(p.window_order[p.reverse_indices[r]], r)
        wog = p.window_of_group()
        self.assertEqual((wog[0], wog[4], wog[32], wog[36]), (0, 1, 2, 3))

    def test_compact_layout_identity(self):
        p = positions.window_plan((1, 16, 16))
        order = p.compact_patch_order()
        self.assertEqual(sorted(order.tolist()), list(range(256)))
        src = p.compact_merger_sources()
        self.assertEqual(src[0].tolist(), [0, 16, 32, 48])
        # merged token (window w, lane i) gathers exactly the 4 patches of the group
        # at window_order[16w + i], and that group's raster index is its own index
        for w in range(4):
            for i in range(16):
                g = int(p.window_order[16 * w + i])
                lanes = [64 * w + l for l in src[16 * w + i]]
                patches = sorted(int(order[l]) for l in lanes)
                self.assertEqual(patches, [4 * g, 4 * g + 1, 4 * g + 2, 4 * g + 3])
                self.assertEqual(int(p.compact_raster_index()[16 * w + i]), g)

    def test_224_no_temporal(self):
        p = positions.window_plan((1, 16, 16))
        self.assertEqual(p.n_groups, 64)


class TestMRoPE(unittest.TestCase):
    def test_dim_sources_match_hf_formula(self):
        rng = np.random.default_rng(0)
        T = 7
        pos = rng.integers(0, 40, size=(3, T))
        pos[0] = np.arange(T)
        cos, sin = positions.mrope_cos_sin(pos, 128, 1e6, (16, 24, 24))
        # independent HF-style split/cat formula
        inv = 1.0 / (1e6 ** (np.arange(0, 128, 2, dtype=np.float64) / 128))
        freqs = pos[:, :, None] * inv[None, None, :]
        emb = np.concatenate([freqs, freqs], axis=-1)
        cos3, sin3 = np.cos(emb), np.sin(emb)
        edges = np.cumsum([32, 48, 48])[:-1]
        cos_hf = np.concatenate([m[i % 3] for i, m in enumerate(np.split(cos3, edges, axis=-1))], axis=-1)
        sin_hf = np.concatenate([m[i % 3] for i, m in enumerate(np.split(sin3, edges, axis=-1))], axis=-1)
        np.testing.assert_allclose(cos, cos_hf, atol=1e-12)
        np.testing.assert_allclose(sin, sin_hf, atol=1e-12)
        ax, fr = positions.mrope_dim_sources(128, (16, 24, 24))
        # the documented mixed mapping
        self.assertTrue(np.all(ax[0:32] == 0) and np.all(fr[0:32] == np.arange(32)))
        self.assertTrue(np.all(ax[32:64] == 1) and np.all(fr[32:64] == np.arange(32, 64)))
        self.assertTrue(np.all(ax[64:80] == 1) and np.all(fr[64:80] == np.arange(0, 16)))
        self.assertTrue(np.all(ax[80:128] == 2) and np.all(fr[80:128] == np.arange(16, 64)))
        # halves are not equal (t vs h/w): the key fact for the Perseus table
        self.assertGreater(np.abs(cos[:, :64] - cos[:, 64:]).max(), 1e-3)

    def test_hf_apply_equals_perseus_table(self):
        rng = np.random.default_rng(1)
        T = 5
        pos = rng.integers(0, 30, size=(3, T))
        cos, sin = positions.mrope_cos_sin(pos, 128, 1e6, (16, 24, 24))
        c, s = rope.to_perseus_table(cos, sin)
        q = rng.standard_normal((T, 4, 128))
        hf = q * cos[:, None, :] + rotate_half(q) * sin[:, None, :]
        ours = q * c[:, None, :] + rot_n2(q) * s[:, None, :]
        np.testing.assert_allclose(ours, hf, atol=1e-12)

    def test_position_ids(self):
        img = 151655
        ids = [151644, 151652] + [img] * 64 + [151653, 10, 11, 12]
        pos, delta = positions.mrope_position_ids(ids, image_grid_thw=[[1, 16, 16]])
        T = len(ids)
        self.assertEqual(pos.shape, (3, T))
        # two text tokens before the image: positions 0,1 on all axes
        np.testing.assert_array_equal(pos[:, 0], [0, 0, 0])
        np.testing.assert_array_equal(pos[:, 1], [1, 1, 1])
        # image tokens at columns 2..65: t=2, h=2..9, w=2..9
        imgpos = pos[:, 2:66]
        self.assertTrue(np.all(imgpos[0] == 2))
        self.assertEqual(imgpos[1].reshape(8, 8).tolist(), [[2 + r] * 8 for r in range(8)])
        self.assertEqual(imgpos[2].reshape(8, 8).tolist(), [list(range(2, 10)) for _ in range(8)])
        # remaining four tokens (vision_end + 3 text) continue at 10..13
        last = pos[:, 66:]
        np.testing.assert_array_equal(last, np.tile(np.arange(10, 14), (3, 1)))
        self.assertEqual(delta, 14 - T)
        gen = positions.mrope_decode_positions(T, 2, delta)
        np.testing.assert_array_equal(gen, np.tile([[14, 15]], (3, 1)))
        # table through rope: text decode uses the same scalar on all axes
        r = rope.MropeRope.from_prompt(pos, n_new=2, rope_delta=delta)
        c, s = r.lane_cs(None, T)
        self.assertEqual(c.shape, (128,))
        self.assertEqual(r.n_positions, T + 2)
        np.testing.assert_allclose(c, r.cos[T])

    def test_no_image_plain_text(self):
        pos, delta = positions.mrope_position_ids([5, 6, 7, 8])
        self.assertEqual(delta, 0)
        np.testing.assert_array_equal(pos, np.tile(np.arange(4), (3, 1)))


class TestVisionRoPE(unittest.TestCase):
    def test_80_in_128_equals_hf(self):
        p = positions.window_plan((1, 16, 16))
        cos80, sin80 = positions.vision_rope_angles(p.coords)
        c, s = rope.vision_table_from_plan(p)
        self.assertEqual(c.shape, (256, 128))
        cos128, sin128 = rope.pad_vision_rope(cos80, sin80)
        rng = np.random.default_rng(2)
        q = rng.standard_normal((256, 3, 80))
        x128 = np.zeros((256, 3, 128))
        phi = rope.phi_vision()
        x128[:, :, phi] = q
        hf = q * cos80[:, None, :] + rotate_half(q) * sin80[:, None, :]
        ours128 = x128 * c[:, None, :] + rot_n2(x128) * s[:, None, :]
        np.testing.assert_allclose(ours128[:, :, phi], hf, atol=1e-12)
        pads = np.setdiff1d(np.arange(128), phi)
        self.assertEqual(np.abs(ours128[:, :, pads]).max(), 0.0)
        # pads: cos=1, sin'=0
        np.testing.assert_array_equal(c[:, pads], 1.0)
        np.testing.assert_array_equal(s[:, pads], 0.0)

    def test_phi(self):
        phi = rope.phi_vision()
        self.assertEqual(phi.tolist(), list(range(40)) + list(range(64, 104)))
        inv = rope.inverse_phi_vision()
        self.assertEqual(inv[phi].tolist(), list(range(80)))
        self.assertTrue(np.all(inv[40:64] == -1) and np.all(inv[104:128] == -1))

    def test_position_index_is_window_order(self):
        p = positions.window_plan((1, 16, 16))
        c, _ = rope.vision_table_from_plan(p)
        c0, _ = positions.vision_rope_angles(p.coords[:1])
        cos128, _ = rope.pad_vision_rope(c0, np.zeros((1, 80)))
        self.assertAlmostEqual(c[0, int(rope.phi_vision()[0])], cos128[0, 0], places=12)


class TestBiasLayout(unittest.TestCase):
    def test_blocked_bias(self):
        v = mapping.blocked_bias_vector(np.arange(4.0), 4, 2, 2, 1)
        self.assertEqual(v.shape, (8,))
        # channel 1 (slots 2,3): real lane 0 -> 1, real lane 1 -> 1; imag lane 0 -> +1j
        self.assertEqual(v[2], 1.0 + 1j)
        self.assertEqual(v[3], 1.0)
        # channel 2 (slots 4,5): 2 + 2j on lane 0, 2 on lane 1
        self.assertEqual(v[4], 2.0 + 2.0j)
        self.assertEqual(v[5], 2.0)


class TestVisionMapping(unittest.TestCase):
    def _inverse_groups(self, y_blocks, geom, n_blocks, K=None):
        """blocked output channels -> head-interleaved channels (length hid)."""
        from route_a.qwen25vl.mapping import block_head_perm
        y = np.zeros(geom.hid, dtype=np.float64)
        perm = block_head_perm(geom.dims_tuple, geom.nch, 1)
        for r in range(geom.hid):
            y[r] = y_blocks[perm[r]]
        return y

    def test_qkv_layout_roundtrip(self):
        rng = np.random.default_rng(3)
        d = VISION.dim
        q_w, k_w, v_w = (rng.standard_normal((d, d)) for _ in range(3))
        q_b, k_b, v_b = (rng.standard_normal(d) for _ in range(3))
        res = mapping.vision_block_matrices(
            np.vstack([q_w, k_w, v_w]), np.concatenate([q_b, k_b, v_b]),
            rng.standard_normal((d, d)), rng.standard_normal(d),
            rng.standard_normal((3456, 1280)), rng.standard_normal(3456),
            rng.standard_normal((3456, 1280)), rng.standard_normal(3456),
            rng.standard_normal((1280, 3456)), rng.standard_normal(1280),
            np.ones(d), np.ones(d), bias_factors={"qkv": 1.0, "out": 1.0, "gate_up": 1.0, "down": 1.0})
        self.assertEqual(res["qkv_w"].shape, (1536, 6144))
        self.assertEqual(res["out_w"].shape, (2048, 1536))
        self.assertEqual(res["gate_up_w"].shape, (1536, 7168))
        self.assertEqual(res["down_w"].shape, (3584, 1536))
        x = rng.standard_normal(d)
        xp = np.zeros(1536)
        xp[:d] = x
        y = xp @ res["qkv_w"]
        Kb, Vb, Qb = y[:2048], y[2048:4096], y[4096:]
        # reconstruct HF head-major 80-dim vectors
        phi = rope.phi_vision()
        def ungroup(yb):
            yi = np.zeros(2048)
            for r in range(2048):
                yi[r] = yb[mapping.block_head_perm(VISION.dims_tuple, VISION.nch, 1)[r]]
            out = np.zeros(1280)
            for h in range(16):
                for dd in range(80):
                    out[h * 80 + dd] = yi[phi[dd] * 16 + h]
            return out
        np.testing.assert_allclose(ungroup(Qb), x @ q_w.T, atol=1e-10)
        np.testing.assert_allclose(ungroup(Kb), x @ k_w.T, atol=1e-10)
        np.testing.assert_allclose(ungroup(Vb), x @ v_w.T, atol=1e-10)
        # biases: stored factor 1 -> reconstruct directly
        for got, want, part in ((res["qkv_b"][:2048], k_b, "k"), (res["qkv_b"][2048:4096], v_b, "v"),
                                (res["qkv_b"][4096:], q_b, "q")):
            bi = np.zeros(2048)
            for r in range(2048):
                bi[r] = got[mapping.block_head_perm(VISION.dims_tuple, VISION.nch, 1)[r]]
            out = np.zeros(1280)
            for h in range(16):
                for dd in range(80):
                    out[h * 80 + dd] = bi[phi[dd] * 16 + h]
            np.testing.assert_allclose(out, want, atol=1e-10)

    def test_out_layout(self):
        rng = np.random.default_rng(4)
        d = VISION.dim
        proj_w = rng.standard_normal((d, d))
        proj_b = rng.standard_normal(d)
        res = mapping.vision_block_matrices(
            np.zeros((3 * d, d)), np.zeros(3 * d), proj_w, proj_b,
            np.zeros((3456, 1280)), np.zeros(3456), np.zeros((3456, 1280)), np.zeros(3456),
            np.zeros((1280, 3456)), np.zeros(1280), np.ones(d), np.ones(d),
            bias_factors={"qkv": 1.0, "out": 1.0, "gate_up": 1.0, "down": 1.0})
        x = rng.standard_normal(2048)              # Perseus head-interleaved attention output
        perm = mapping.block_head_perm(VISION.dims_tuple, VISION.nch, 1)
        xb = np.zeros(2048)
        xb[perm] = x                               # out_proj rows are in blocked order
        y = xb @ res["out_w"]                      # (1536,)
        attn = np.zeros(1280)
        phi = rope.phi_vision()
        for h in range(16):
            for dd in range(80):
                attn[h * 80 + dd] = x[phi[dd] * 16 + h]
        np.testing.assert_allclose(y[:d], attn @ proj_w.T, atol=1e-10)
        np.testing.assert_allclose(res["out_b"][:d], proj_b, atol=1e-12)

    def test_mlp_layout(self):
        rng = np.random.default_rng(5)
        d = VISION.dim
        gate_w = rng.standard_normal((3456, 1280))
        up_w = rng.standard_normal((3456, 1280))
        down_w = rng.standard_normal((1280, 3456))
        res = mapping.vision_block_matrices(
            np.zeros((3 * d, d)), np.zeros(3 * d), np.zeros((d, d)), np.zeros(d),
            gate_w, np.zeros(3456), up_w, np.zeros(3456), down_w, np.zeros(1280),
            np.ones(d), np.ones(d), bias_factors={"qkv": 1.0, "out": 1.0, "gate_up": 1.0, "down": 1.0})
        x = rng.standard_normal(1280)
        xp = np.zeros(1536)
        xp[:1280] = x
        gu = xp @ res["gate_up_w"]                 # 7168
        gate = gu[:3584][:3456]
        up = gu[3584:][:3456]
        np.testing.assert_allclose(gate, x @ gate_w.T, atol=1e-9)
        np.testing.assert_allclose(up, x @ up_w.T, atol=1e-9)
        h = rng.standard_normal(3456)
        hp = np.zeros(3584)
        hp[:3456] = h
        y = hp @ res["down_w"]
        np.testing.assert_allclose(y[:1280], x @ np.zeros(1280) + down_w @ h, atol=1e-9)

    def test_merger_shapes(self):
        rng = np.random.default_rng(6)
        w0 = rng.standard_normal((5120, 5120))
        w2 = rng.standard_normal((5120, 5120))
        res = mapping.vision_merger_matrices(np.ones(1280), w0, np.zeros(5120), w2, np.zeros(5120))
        self.assertEqual(len(res["w0_slices"]), 4)
        for s in res["w0_slices"]:
            self.assertEqual(s.shape, (1536, 5120))
        self.assertEqual(res["w2"].shape, (5120, 5120))
        # 4-slice sum equals the full W0 applied to a concatenated 4x1280 vector
        x = rng.standard_normal(5120)
        z = sum((np.pad(x[j * 1280:(j + 1) * 1280], (0, 256)) @ res["w0_slices"][j]) for j in range(4))
        np.testing.assert_allclose(z, x @ w0.T, atol=1e-9)


# A tiny geometry with the Qwen ratio structure (G=5, padded heads, hg=2, Kkv=1)
# so the mapping logic is exercised without allocating multi-GB padded matrices.
MINI = spec.DecoderGeometry(N=32, nch=8, hid=64, dim=40, H=16, H_real=10, E=64, E_real=40,
                            head_real=4, G=5)


class TestDecoderMapping(unittest.TestCase):
    def test_mini_geometry_is_valid(self):
        self.assertEqual((MINI.t, MINI.d_head, MINI.hg, MINI.Ka, MINI.Kkv, MINI.Kh), (4, 4, 2, 5, 1, 5))
        self.assertEqual(MINI.H_real % (MINI.G * MINI.hg), 0)
        MINI.validate()

    def test_qkv_gqa_layout(self):
        rng = np.random.default_rng(7)
        g = MINI
        d, H, Hk, dh = g.dim, g.H_real, g.H_real // g.G, g.d_head_real
        self.assertEqual((d, H, Hk, dh), (40, 10, 2, 4))
        q_w = rng.standard_normal((H * dh, d))
        k_w = rng.standard_normal((Hk * dh, d))
        v_w = rng.standard_normal((Hk * dh, d))
        o_w = rng.standard_normal((d, H * dh))
        gate_w = rng.standard_normal((g.E_real, d))
        up_w = rng.standard_normal((g.E_real, d))
        down_w = rng.standard_normal((d, g.E_real))
        q_b = rng.standard_normal(H * dh)
        k_b = rng.standard_normal(Hk * dh)
        v_b = rng.standard_normal(Hk * dh)
        res = mapping.decoder_block_matrices(
            q_w=q_w, k_w=k_w, v_w=v_w, q_b=q_b, k_b=k_b, v_b=v_b, o_w=o_w,
            gate_w=gate_w, up_w=up_w, down_w=down_w, gamma1=np.ones(d), gamma2=np.ones(d),
            geom=g, bias_factors={"qkv": 1.0, "out": 1.0, "gate_up": 1.0, "down": 1.0})
        n_q, n_kv = g.Ka * g.nch, g.Kkv * g.nch
        self.assertEqual(res["qkv_w"].shape, (g.Kh * g.nch, 2 * n_kv + n_q))
        self.assertEqual(res["O"].shape, (g.hid, g.hid))
        self.assertEqual(res["out_w"].shape, (n_q, g.Kh * g.nch))
        self.assertEqual(res["Gate"].shape, (g.hid, g.E))
        self.assertEqual(res["Down"].shape, (g.E, g.hid))
        x = rng.standard_normal(d)
        y = x @ res["qkv_w"]
        Kc, Vc, Qc = y[:n_kv], y[n_kv:2 * n_kv], y[2 * n_kv:]
        perm = mapping.block_head_perm(g.dims_tuple, g.nch, g.G)
        # Q: blocked (Ka blocks of 8) -> interleaved -> HF head-major (10x4)
        yi = np.zeros(g.hid)
        for r in range(g.hid):
            yi[r] = Qc[perm[r]] if perm[r] < len(Qc) else 0.0
        q_hf = np.array([yi[j * g.H + h] for h in range(H) for j in range(dh)])
        np.testing.assert_allclose(q_hf, x @ q_w.T, atol=1e-10)
        # K/V blocks hold each KV head once: block channel j*hg + kv for kv in 0..1
        kvq = x @ k_w.T                       # (Hk*dh,) HF head-major
        exp_k = np.array([kvq[kv * dh + j] for j in range(dh) for kv in range(Hk)])
        np.testing.assert_allclose(Kc, exp_k, atol=1e-10)
        kvv = x @ v_w.T
        exp_v = np.array([kvv[kv * dh + j] for j in range(dh) for kv in range(Hk)])
        np.testing.assert_allclose(Vc, exp_v, atol=1e-10)
        # decode-layout biases: interleaved -> HF head-major
        bq = res["bq_decode"]
        out = np.array([bq[j * g.H + h] for h in range(H) for j in range(dh)])
        np.testing.assert_allclose(out, q_b, atol=1e-10)
        bk = np.array([res["bk_decode"][j * g.H + h] for h in range(H) for j in range(dh)])
        exp_bk = np.repeat(k_b.reshape(Hk, dh), g.G, axis=0).ravel()
        np.testing.assert_allclose(bk, exp_bk, atol=1e-10)

    def test_out_layout(self):
        rng = np.random.default_rng(8)
        g = MINI
        d = g.dim
        o_w = rng.standard_normal((d, d))
        res = mapping.decoder_block_matrices(
            q_w=np.zeros((d, d)), k_w=np.zeros((g.H_real // g.G * g.d_head_real, d)),
            v_w=np.zeros((g.H_real // g.G * g.d_head_real, d)),
            q_b=np.zeros(d), k_b=np.zeros(g.H_real // g.G * g.d_head_real),
            v_b=np.zeros(g.H_real // g.G * g.d_head_real), o_w=o_w,
            gate_w=np.zeros((g.E_real, d)), up_w=np.zeros((g.E_real, d)), down_w=np.zeros((d, g.E_real)),
            gamma1=np.ones(d), gamma2=np.ones(d), geom=g)
        x = rng.standard_normal(g.hid)             # decode layout: interleaved channels
        y = x @ res["O"]                           # (hid,) ; real residual 0..dim-1
        attn = np.array([x[j * g.H + h] for h in range(g.H_real) for j in range(g.d_head_real)])
        np.testing.assert_allclose(y[:d], attn @ o_w.T, atol=1e-10)
        # prefill layout: blocked rows, trimmed to (Ka*nch, Kh*nch); the attention
        # output carries only the real head blocks (Ka*nch channels)
        xb = np.zeros(g.Ka * g.nch)
        perm = mapping.block_head_perm(g.dims_tuple, g.nch, g.G)
        for r in range(g.hid):
            if perm[r] < len(xb):
                xb[perm[r]] = x[r]
        yb = xb @ res["out_w"]
        np.testing.assert_allclose(yb[:d], attn @ o_w.T, atol=1e-10)

    def test_lm_head_tiles(self):
        # small geometry: 4 tiles of N=32, vocab=100 -> last tile 4 valid columns
        w = np.ones((100, MINI.dim))
        W, wreal = mapping.decoder_lm_head_matrix(w, np.ones(MINI.dim), geom=MINI, vocab=100)
        self.assertEqual(W.shape, (MINI.hid, 4 * 32))
        self.assertEqual(wreal, [32, 32, 32, 4])
        np.testing.assert_allclose(W[:MINI.dim, :100], 1.0)
        self.assertEqual(np.abs(W[:MINI.dim, 100:]).max(), 0.0)
        # full shape (arithmetic only; no allocation)
        c = cost.lm_head_cost()
        self.assertEqual((c["tiles"], c["paired_complex_tiles"], c["padding_columns"]), (5, 3, 11776))
        self.assertEqual(c["paired_capacity_columns"], 196608)
        self.assertEqual(c["paired_padding_columns"], 44544)
        self.assertEqual(c["tile_valid_columns"], [32768, 32768, 32768, 32768, 20992])
        self.assertEqual(c["weight_bytes_bf16_real"], 2 * 152064 * 5120)


class TestHandoff(unittest.TestCase):
    def test_scatter_multiple_positions(self):
        p = positions.window_plan((1, 16, 16))
        for image_pos in (0, 1, 7, 20, 30, 45, 63, 64, 90):
            handoff.verify_scatter(p, image_pos)
            moves = handoff.image_scatter_plan(p, image_pos)
            self.assertGreater(len(moves), 0)
            # every image row p..p+63 covered once
            dst = handoff.simulate_scatter(p, image_pos, moves)
            for r in range(64):
                row = image_pos + r
                self.assertEqual(int(dst[row // 128, (row // 64) % 2, row % 64]), r)

    def test_brief(self):
        b = handoff.handoff_brief(image_pos=20)
        self.assertEqual(b["windows"], 4)
        self.assertEqual(b["patches_per_window"], 64)
        self.assertEqual(b["image_rows"], [20, 83])
        self.assertGreater(b["n_moves"], 0)

    def test_window_fallback(self):
        p = positions.window_plan((1, 16, 16))
        wf = handoff.window_fallback(p)
        self.assertEqual(len(wf["calls"]), 4)
        self.assertEqual([c["base"] for c in wf["calls"]], [0, 64, 128, 192])
        # each call's 64 patch positions are window-order positions of that window
        for c in wf["calls"]:
            self.assertEqual(len(c["patch_positions"]), 64)
            self.assertEqual(len(c["groups"]), 16)

    def test_image_positions(self):
        ids = [151644, 151652] + [151655] * 64 + [151653]
        pos = handoff.image_positions(ids)
        self.assertEqual(pos.tolist(), list(range(2, 66)))


class TestCost(unittest.TestCase):
    def test_costs(self):
        e = cost.estimate_all()
        v = e["vision"]
        self.assertEqual(v["tokens"], 256)
        self.assertEqual(v["blocks"], 32)
        self.assertEqual(v["ciphertexts"]["pairs"], 2)
        self.assertEqual(v["ciphertexts"]["chunks"], 4)
        p = e["decoder_prefill_128"]
        self.assertEqual((p["chunks"], p["pairs"], p["mlp_blocks"]), (2, 1, 54))
        # 31.2G padded MACs/token (blocked prefill), 4.47x Llama-3.1-8B
        self.assertAlmostEqual(p["mac_per_token"] / 1e9, 31.2, delta=0.2)
        self.assertAlmostEqual(p["mac_total"] / 1e9, 31.2 * 128, delta=30)
        self.assertEqual(p["mac_total"], p["mac_per_token"] * 128)
        d = e["decoder_decode"]
        self.assertGreater(d["mac_per_token"], p["mac_per_token"])
        self.assertEqual(e["lm_head"]["tiles"], 5)
        # extrapolations are finite, clearly derived
        ex = e["extrapolation"]
        self.assertGreater(ex["vision_seconds_vit_scaled"], 60)
        self.assertGreater(ex["decoder_prefill_seconds_llama_scaled"], 120)
        self.assertGreater(ex["decoder_decode_seconds_per_token_weight_scaled"], 10)
        self.assertLess(ex["ratio_vision_vs_vit_macs"], 12)


if __name__ == "__main__":
    unittest.main()
