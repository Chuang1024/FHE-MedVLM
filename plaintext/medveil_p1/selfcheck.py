"""Offline unit/contract checks for the MedVeil P1 module.

Run on the server with:
    python -m plaintext.medveil_p1.selfcheck --data /path/to/isic16

No model weights or GPU are needed.  The real-model isolation/boundary/S/Q-U/
label-invariance checks are run in the `debug` stage and recorded in
`artifacts/runs/debug_checks.json`.
"""
from __future__ import annotations

import argparse
import inspect
import json
import math
import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from .config import CODING_EXPLANATION, FIELD_KEYS, FIELD_NAMES, UNKNOWN
from .features import compute_features, encode_row, encode_value, fit_bins, level_counts
from .isic import parse_labels
from .prompts import (
    build_messages,
    build_user_text,
    render_compact_evidence,
    render_paired_evidence,
    validate_rendered_user_text,
)
from .protocol import derangement, mapping_from_ids, mapping_hash, sha256_text
from .scoring import decode_permutation_pairs, semantic_scores
from .stats import (
    apply_decision,
    auroc,
    ba_from_pred,
    binary_metrics,
    discordance,
    paired_bootstrap,
    pattern_ambiguity,
)


def _disk_image():
    h = w = 128
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    rgb[:, :] = (200, 150, 120)
    mask = np.zeros((h, w), dtype=np.uint8)
    yy, xx = np.mgrid[0:h, 0:w]
    inside = (yy - 64) ** 2 + (xx - 64) ** 2 <= 30**2
    rgb[inside] = (80, 50, 40)
    mask[inside] = 255
    return rgb, mask


class PromptTests(unittest.TestCase):
    def test_system_message_exact(self):
        from .config import SYSTEM_MESSAGE

        self.assertEqual(
            SYSTEM_MESSAGE,
            "你正在参加离线皮肤图像研究基准。请根据本次提供的证据完成一道强制二选一题。"
            "字段未知表示没有该项信息。不得把未知当作未见。只输出一个大写字母 A 或 B，不写解释。",
        )

    def test_all_conditions_render_cleanly(self):
        codes = ("高", "低", "中", "?", "低", "中", "高", "低")
        for cond in ("Q", "I", "C", "S", "U", "CP"):
            for perm in (0, 1):
                if cond == "U":
                    u_codes = (UNKNOWN,) * len(FIELD_KEYS)
                    text = build_user_text(cond, perm, u_codes)
                    self.assertEqual(validate_rendered_user_text(cond, text, u_codes), [])
                else:
                    text = build_user_text(cond, perm, codes if cond in ("C", "S", "CP") else None)
                    self.assertEqual(validate_rendered_user_text(cond, text, codes if cond in ("C", "S", "CP") else None), [])
                self.assertNotIn("{", text)
                self.assertNotIn("组", text)
        q = build_user_text("Q", 0)
        self.assertEqual(q.splitlines(), ["问题：这份样本更符合哪一类数据集标签？", "A. 良性", "B. 恶性"])
        swapped = build_user_text("Q", 1)
        self.assertEqual(swapped.splitlines(), ["问题：这份样本更符合哪一类数据集标签？", "A. 恶性", "B. 良性"])
        self.assertNotEqual(q, swapped)

    def test_u_all_unknown_and_paired_format(self):
        u = build_user_text("U", 0)
        record_line = [line for line in u.splitlines() if line.startswith("按上述顺序给出的记录：")][0]
        vals = record_line.split("：", 1)[1].split()
        self.assertEqual(vals, [UNKNOWN] * len(FIELD_KEYS))
        self.assertNotIn("低", record_line)
        self.assertIn("低、中、高", u)
        self.assertNotIn("1 为观察到", u)
        paired = build_user_text("CP", 0, ("高", "低", "中", "?", "低", "中", "高", "低"))
        self.assertIn("字段与值：面积占比=高，轮廓圆度=低", paired)
        self.assertNotIn("按上述顺序给出的记录", paired)

    def test_compact_format(self):
        text = build_user_text("C", 0, ("高", "低", "中", "?", "低", "中", "高", "低"))
        self.assertIn("记录顺序：" + "、".join(FIELD_NAMES), text)
        self.assertIn(CODING_EXPLANATION, text)
        self.assertIn("按上述顺序给出的记录：高 低 中 ? 低 中 高 低", text)

    def test_no_label_parameter(self):
        for fn in (build_messages, build_user_text, render_compact_evidence, render_paired_evidence):
            params = inspect.signature(fn).parameters
            self.assertFalse(any("label" in p.lower() for p in params), fn)


class FeatureTests(unittest.TestCase):
    def test_disk_features(self):
        rgb, mask = _disk_image()
        f = compute_features(rgb, mask)
        self.assertGreater(f["area_ratio"], 0.1)
        self.assertLess(f["area_ratio"], 0.25)
        self.assertGreater(f["circularity"], 0.85)
        self.assertLess(f["circularity"], 1.15)
        self.assertAlmostEqual(f["bbox_aspect"], 1.0, delta=0.1)
        self.assertAlmostEqual(f["lr_reflection"], 0.0, delta=1.0)
        self.assertAlmostEqual(f["tb_reflection"], 0.0, delta=1.0)
        self.assertAlmostEqual(f["mean_luma"], 0.299 * 80 + 0.587 * 50 + 0.114 * 40, delta=1.0)
        self.assertLess(f["std_luma"], 1.0)
        self.assertGreater(f["lab_color_contrast"], 10.0)

    def test_rectangle_and_asymmetry(self):
        h = w = 100
        rgb = np.zeros((h, w, 3), dtype=np.uint8)
        mask = np.zeros((h, w), dtype=np.uint8)
        rgb[:, :] = (50, 50, 50)
        # Asymmetric luminance inside the mask: bright top-left, dark elsewhere.
        rgb[30:40, 10:40] = (220, 220, 220)
        rgb[30:50, 40:70] = (60, 60, 60)
        rgb[40:50, 10:40] = (60, 60, 60)
        mask[30:50, 10:70] = 255
        f = compute_features(rgb, mask)
        self.assertAlmostEqual(f["bbox_aspect"], 3.0, delta=0.05)
        self.assertAlmostEqual(f["area_ratio"], 1200 / 10000, delta=1e-6)
        self.assertGreater(f["lr_reflection"], 1.0)
        self.assertGreater(f["tb_reflection"], 1.0)

    def test_empty_and_full_masks(self):
        rgb = np.full((16, 16, 3), 100, dtype=np.uint8)
        empty = np.zeros((16, 16), dtype=np.uint8)
        f = compute_features(rgb, empty)
        self.assertTrue(all(v is None for v in f.values()))
        full = np.full((16, 16), 255, dtype=np.uint8)
        f2 = compute_features(rgb, full)
        self.assertIsNone(f2["lab_color_contrast"])
        self.assertEqual(f2["area_ratio"], 1.0)

    def test_hole_and_components(self):
        h = w = 100
        rgb = np.full((h, w, 3), 120, dtype=np.uint8)
        mask = np.zeros((h, w), dtype=np.uint8)
        mask[10:30, 10:30] = 255
        mask[50:70, 50:70] = 255
        mask[15:20, 15:20] = 0  # hole
        f = compute_features(rgb, mask)
        self.assertGreater(f["area_ratio"], 0.05)
        self.assertIsNotNone(f["circularity"])
        self.assertTrue(math.isfinite(f["circularity"]))
        self.assertAlmostEqual(f["bbox_aspect"], 1.0, delta=0.01)

    def test_bins_and_unknown(self):
        rows = [{"area_ratio": float(i), "circularity": None} for i in range(1, 10)]
        bins = fit_bins(rows)
        q1, q2 = bins["thresholds"]["area_ratio"]
        self.assertAlmostEqual(q1, 11.0 / 3.0, places=6)
        self.assertAlmostEqual(q2, 19.0 / 3.0, places=6)
        self.assertEqual(encode_value(q1, [q1, q2]), "低")
        self.assertEqual(encode_value(q2, [q1, q2]), "中")
        self.assertEqual(encode_value(q2 + 0.01, [q1, q2]), "高")
        self.assertEqual(encode_value(None, [q1, q2]), UNKNOWN)
        self.assertEqual(encode_value(1.0, None), UNKNOWN)
        coded = [encode_row(r, bins) for r in rows]
        self.assertEqual(coded[0][1], UNKNOWN)
        self.assertEqual(level_counts(coded)["counts"]["area_ratio"][UNKNOWN], 0)


class MetricTests(unittest.TestCase):
    def test_confusion_and_ba(self):
        y = [0, 0, 1, 1]
        p = [0, 1, 0, 1]
        m = binary_metrics(y, p, [0.1, 0.4, 0.35, 0.8])
        self.assertEqual(m["confusion"]["matrix_actual_by_predicted"], [[1, 1], [1, 1]])
        self.assertEqual(m["ba"], 0.5)
        self.assertEqual(m["sensitivity"], 0.5)
        self.assertEqual(m["specificity"], 0.5)
        self.assertEqual(m["auroc"], 0.75)

    def test_auroc_ties_and_constant(self):
        self.assertEqual(auroc([0, 0, 1, 1], [0.5, 0.5, 0.5, 0.5]), 0.5)
        self.assertEqual(auroc([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]), 0.75)
        self.assertIsNone(auroc([0, 0], [0.1, 0.2]))

    def test_ba_from_pred_constant(self):
        y = np.array([0, 0, 1, 1, 1])
        self.assertEqual(ba_from_pred(y, np.zeros_like(y)), 0.5)
        self.assertEqual(ba_from_pred(y, np.ones_like(y)), 0.5)

    def test_label_flip_auroc(self):
        y = np.array([0, 1, 0, 1, 1, 0])
        s = np.array([0.1, 0.9, 0.4, 0.7, 0.6, 0.2])
        self.assertAlmostEqual(auroc(y, s) + auroc(1 - y, s), 1.0, places=12)

    def test_bootstrap_paired_and_redraw(self):
        ids = [f"s{i}" for i in range(20)]
        labels = {i: (1 if idx >= 10 else 0) for idx, i in enumerate(ids)}
        p_a = {i: labels[i] for i in ids}
        p_b = {i: 1 - labels[i] for i in ids}
        res = paired_bootstrap(ids, labels, {"A": p_a, "B": p_b}, (("A", "B"),), replicates=200, seed=20261217)
        self.assertEqual(res["n"], 20)
        self.assertEqual(res["differences_pp"]["A-B"]["point"], 100.0)
        self.assertEqual(res["differences_pp"]["A-B"]["ci95"], [100.0, 100.0])
        # Imbalanced small set exercises single-class redraws.
        ids2 = ["a", "b", "c", "d"]
        labels2 = {"a": 0, "b": 0, "c": 0, "d": 1}
        preds2 = {i: 0 for i in ids2}
        r2 = paired_bootstrap(ids2, labels2, {"Q": preds2}, (), replicates=500, seed=20261217)
        self.assertGreater(r2["single_class_redraws"], 0)
        self.assertEqual(r2["ba"]["Q"]["point"], 0.5)

    def test_discordance_and_ambiguity(self):
        ids = ["a", "b", "c", "d"]
        labels = {"a": 0, "b": 0, "c": 1, "d": 1}
        p_i = {"a": 0, "b": 1, "c": 1, "d": 0}
        p_c = {"a": 0, "b": 0, "c": 0, "d": 1}
        d = discordance(ids, labels, p_i, p_c, "I", "C")
        # a: both correct; b: I wrong / C correct; c: I correct / C wrong;
        # d: I wrong / C correct.
        self.assertEqual(d["both_correct"], 1)
        self.assertEqual(d["both_wrong"], 0)
        self.assertEqual(d["I_wrong_C_correct"], 2)
        self.assertEqual(d["I_correct_C_wrong"], 1)
        codes = {"a": ("低",) * 8, "b": ("低",) * 8, "c": ("高",) * 8, "d": ("高",) * 8}
        labels_mixed = {"a": 0, "b": 1, "c": 1, "d": 0}
        amb = pattern_ambiguity(codes, labels_mixed, ids)
        self.assertEqual(amb["unique_patterns"], 2)
        self.assertEqual(amb["patterns_both_classes"], 2)
        self.assertEqual(amb["samples_in_ambiguous_patterns"], 4)

    def test_decision_rules(self):
        def mk(ci_c_i, ci_c_s, ci_c_u, ci_i_q, cp=(-1.0, 2.0)):
            return {
                "C-I": {"point": (ci_c_i[0] + ci_c_i[1]) / 2, "ci95": list(ci_c_i)},
                "C-S": {"point": (ci_c_s[0] + ci_c_s[1]) / 2, "ci95": list(ci_c_s)},
                "C-U": {"point": (ci_c_u[0] + ci_c_u[1]) / 2, "ci95": list(ci_c_u)},
                "I-Q": {"point": (ci_i_q[0] + ci_i_q[1]) / 2, "ci95": list(ci_i_q)},
                "CP-C": {"point": (cp[0] + cp[1]) / 2, "ci95": list(cp)},
            }
        d = apply_decision(mk((-3, 2), (2, 10), (3, 11), (1, 9)))
        self.assertTrue(d["predicates"]["discuss_closeness"])
        self.assertEqual(d["verdict"], "tolerance_zone_with_prerequisites_met")
        d2 = apply_decision(mk((-7, 2), (2, 10), (3, 11), (1, 9)))
        self.assertTrue(d2["predicates"]["C-I_CI_spans_-5pp"])
        self.assertFalse(d2["predicates"]["discuss_closeness"])
        d3 = apply_decision(mk((-12, -6), (2, 10), (3, 11), (1, 9)))
        self.assertTrue(d3["predicates"]["C-I_upper_lt_-5pp"])
        d4 = apply_decision(mk((-3, 2), (-2, 3), (3, 11), (1, 9)))
        self.assertFalse(d4["predicates"]["attribute_benefit_C-S_lower_gt_0"])
        self.assertFalse(d4["predicates"]["discuss_closeness"])
        d5 = apply_decision(mk((-3, 2), (2, 10), (3, 11), (1, 9), cp=(6, 12)))
        self.assertTrue(d5["predicates"]["Cpaired_clearly_better_than_C"])


class ProtocolTests(unittest.TestCase):
    def test_derangement_and_mapping(self):
        ids = [f"s{i:02d}" for i in range(16)]
        perm = derangement(16, 20261216)
        self.assertEqual(sorted(perm), list(range(16)))
        self.assertTrue(all(i != p for i, p in enumerate(perm)))
        mapping = mapping_from_ids(ids, perm)
        self.assertEqual(len(mapping), 16)
        self.assertEqual(len(set(mapping.values())), 16)
        self.assertTrue(all(k != v for k, v in mapping.items()))
        # Deterministic and label-independent (labels are not an argument).
        self.assertEqual(mapping_hash(mapping), mapping_hash(mapping_from_ids(ids, derangement(16, 20261216))))

    def test_semantic_mapping_and_flip(self):
        from .scoring import semantic_scores

        # perm0: A benign, B malignant; B higher -> positive -> malignant
        s0 = semantic_scores(logp_A=-2.0, logp_B=-1.0, permutation=0)
        self.assertAlmostEqual(s0["score"], 1.0)
        self.assertEqual(s0["pred"], 1)
        # perm1: A malignant, B benign; A higher -> positive -> malignant
        s1 = semantic_scores(logp_A=-1.0, logp_B=-2.0, permutation=1)
        self.assertAlmostEqual(s1["score"], 1.0)
        self.assertEqual(s1["pred"], 1)
        # exact tie -> benign
        tie = semantic_scores(logp_A=-1.0, logp_B=-1.0, permutation=0)
        self.assertTrue(tie["tie"])
        self.assertEqual(tie["pred"], 0)

    def test_s_derivation_direction(self):
        from .evaluate import derive_s_records, validate_s_derivation

        ids = ["s0", "s1", "s2", "s3"]
        mapping = {"s0": "s1", "s1": "s0", "s2": "s3", "s3": "s2"}
        c_records = []
        for idx, sid in enumerate(ids):
            for perm in (0, 1):
                c_records.append(
                    {
                        "model": "mock",
                        "condition": "C",
                        "sample_id": sid,
                        "permutation": perm,
                        "status": "ok",
                        "prompt_sha256": f"p-{sid}-{perm}",
                        "input_hash": f"i-{sid}-{perm}",
                        "token_count": 10,
                        "image_tokens": 0,
                        "vision_calls": 0,
                        "candidate_mode": "single_token",
                        "isolation_passed": True,
                        "logp_A": -1.0,
                        "logp_B": -1.0 + 0.1 * idx,
                        "score": 0.1 * idx,
                        "pred": 1 if idx > 0 else 0,
                        "tie": False,
                    }
                )
        s_records = derive_s_records(c_records, mapping, ids)
        self.assertEqual(len(s_records), 8)
        for r in s_records:
            src = mapping[r["sample_id"]]
            cr = [x for x in c_records if x["sample_id"] == src and x["permutation"] == r["permutation"]][0]
            self.assertEqual(r["source_id"], src)
            self.assertEqual(r["prompt_sha256"], cr["prompt_sha256"])
            self.assertEqual(r["score"], cr["score"])
        self.assertTrue(validate_s_derivation(c_records, s_records, mapping)["passed"])

    def test_q_u_constant_decisions(self):
        from .scoring import decode_permutation_pairs

        # Simulate Q with two option orders that disagree in prediction -> flip.
        recs = [
            {"sample_id": "a", "permutation": 0, "score": 1.0, "pred": 1, "tie": False},
            {"sample_id": "a", "permutation": 1, "score": -1.0, "pred": 0, "tie": False},
            {"sample_id": "b", "permutation": 0, "score": 1.0, "pred": 1, "tie": False},
            {"sample_id": "b", "permutation": 1, "score": -1.0, "pred": 0, "tie": False},
        ]
        d = decode_permutation_pairs(recs)
        self.assertTrue(d["a"]["tie"])
        self.assertEqual(d["a"]["pred"], 0)
        self.assertTrue(d["a"]["flip"])
        self.assertEqual(d["b"]["pred"], 0)


class DataTests(unittest.TestCase):
    def test_headerless_labels(self):
        data = Path(self.data_dir) if getattr(self, "data_dir", None) else None
        if data is None or not (data / "ISBI2016_ISIC_Part3_Training_GroundTruth.csv").is_file():
            self.skipTest("--data not provided")
        train = parse_labels(data / "ISBI2016_ISIC_Part3_Training_GroundTruth.csv", "train")
        test = parse_labels(data / "ISBI2016_ISIC_Part3_Test_GroundTruth.csv", "test")
        self.assertEqual(len(train), 900)
        self.assertEqual(len(test), 379)
        self.assertIn("ISIC_0000000", train)
        self.assertIn("ISIC_0000003", test)
        self.assertEqual(sum(v == 0 for v in train.values()), 727)
        self.assertEqual(sum(v == 1 for v in train.values()), 173)
        self.assertEqual(sum(v == 0 for v in test.values()), 304)
        self.assertEqual(sum(v == 1 for v in test.values()), 75)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="")
    args = parser.parse_args(argv)
    if args.data:
        DataTests.data_dir = args.data
    loader = unittest.TestLoader()
    suites = [
        loader.loadTestsFromTestCase(PromptTests),
        loader.loadTestsFromTestCase(FeatureTests),
        loader.loadTestsFromTestCase(MetricTests),
        loader.loadTestsFromTestCase(ProtocolTests),
        loader.loadTestsFromTestCase(DataTests),
    ]
    suite = unittest.TestSuite(suites)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
