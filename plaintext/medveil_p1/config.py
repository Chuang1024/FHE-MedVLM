"""Frozen constants for the MedVeil P1 ISIC-2016 proxy-attribute pretrial.

The DDI main experiment could not be run because the DDI images, pathology
labels, metadata and subject identifiers are gated behind the Stanford AIMI /
Redivis Research Use Agreement and no authorised copy was present in the
environment.  This module therefore implements the public fallback described in
section 7 of the task book.  The fallback attributes are mask-derived proxies,
not SkinCon expert attributes.
"""
from __future__ import annotations

MODULE = "plaintext.medveil_p1"
PROTOCOL_VERSION = "medveil-p1-isic16-proxy-v1"

# ---------------------------------------------------------------------------
# Prompt text (verbatim from the task book, section 4)
# ---------------------------------------------------------------------------
SYSTEM_MESSAGE = (
    "你正在参加离线皮肤图像研究基准。请根据本次提供的证据完成一道强制二选一题。"
    "字段未知表示没有该项信息。不得把未知当作未见。只输出一个大写字母 A 或 B，不写解释。"
)
QUESTION = "问题：这份样本更符合哪一类数据集标签？"
OPTIONS = {"benign": "良性", "malignant": "恶性"}

# Permutation 0: A = benign, B = malignant.  Permutation 1: swapped.
PERMUTATIONS = (
    {"A": "benign", "B": "malignant"},
    {"A": "malignant", "B": "benign"},
)
PERMUTATION_NAMES = ("A_benign_B_malignant", "A_malignant_B_benign")

# ---------------------------------------------------------------------------
# Eight ISIC proxy attributes (fixed order, task book section 7)
# ---------------------------------------------------------------------------
FIELD_KEYS = (
    "area_ratio",
    "circularity",
    "bbox_aspect",
    "lr_reflection",
    "tb_reflection",
    "mean_luma",
    "std_luma",
    "lab_color_contrast",
)
FIELD_NAMES = (
    "面积占比",
    "轮廓圆度",
    "外接框长宽比",
    "左右反射差",
    "上下反射差",
    "区域平均亮度",
    "亮度标准差",
    "区域与周围背景平均色差",
)
EXPECTED_FIELD_COUNT = 8

# Three-level tertile coding for the public fallback.  `?` is a separate
# category and is never imputed as low/negative.
LEVELS = ("低", "中", "高")
UNKNOWN = "?"
CODING_EXPLANATION = "编码含义：低、中、高 为按训练集三分位点划分的区间，? 为未知或未评估。"
RECORD_ORDER_PREFIX = "记录顺序："
RECORD_VALUES_PREFIX = "按上述顺序给出的记录："
PAIRED_VALUES_PREFIX = "字段与值："
I_EVIDENCE = "请根据所附图片作答。"

# ---------------------------------------------------------------------------
# Seeds and thresholds locked before test inference
# ---------------------------------------------------------------------------
SEED_DEBUG = 20261215
SEED_S = 20261216
SEED_BOOTSTRAP = 20261217
ORDER_SEEDS = (11, 23, 37, 53, 71)
BOOTSTRAP_REPLICATES = 10000
TOLERANCE_PP = 5.0

# ---------------------------------------------------------------------------
# ISIC 2016 public data invariants (verified by the independent audit and by
# this module's own prepare stage).  These are data-integrity assertions, not
# tuning choices.
# ---------------------------------------------------------------------------
ISIC_TRAIN_N = 900
ISIC_TEST_N = 379
ISIC_TRAIN_LABEL_COUNTS = {"benign": 727, "malignant": 173}
ISIC_TEST_LABEL_COUNTS = {"benign": 304, "malignant": 75}
ISIC_QUARANTINE_TEST_IDS = (
    "ISIC_0000279",
    "ISIC_0001484",
    "ISIC_0001685",
    "ISIC_0011374",
)
ISIC_PRIMARY_TEST_N = ISIC_TEST_N - len(ISIC_QUARANTINE_TEST_IDS)
DEBUG_N = 16
DEBUG_STRATA = {"benign": 8, "malignant": 8}

# SHA-256 of the six official ISIC 2016 source files.  Checked in the prepare
# stage so that a transferred or mirrored copy is byte-identical to the files
# audited independently.
ISIC_SOURCE_SHA256 = {
    "ISBI2016_ISIC_Part1_Training_Data.zip": "ad5b48fb7d9073f901d7ea353cc965360c003eabbce1c1f9cdd1c3c42bd90ba2",
    "ISBI2016_ISIC_Part1_Training_GroundTruth.zip": "81cff572b1cc0e6198ddddc1c8e14ea13dc9b10bfa316ee1877a4b183ddd876a",
    "ISBI2016_ISIC_Part1_Test_Data.zip": "5cb5766aecc0c2981b6fae544de790908c9e2465186e94965bfe88b413f63c99",
    "ISBI2016_ISIC_Part1_Test_GroundTruth.zip": "065df24f07424aea8fdfe9f392d70d1ff8fba21a66736e1d51dc8b108492020e",
    "ISBI2016_ISIC_Part3_Training_GroundTruth.csv": "0ffadd63b7cec650cddfbe5df54d1d3167453fe6004c2bbf05824184b0c4d405",
    "ISBI2016_ISIC_Part3_Test_GroundTruth.csv": "8f7718bfe5ed110e0235b0d9afc40fe89e52610c5687cc9cd7dd0c23352b82ce",
}

# Exact source files required by the fallback.  The loader can extract them
# into <data_dir>/extracted on first use.
ISIC_SOURCE_FILES = tuple(ISIC_SOURCE_SHA256)

# ---------------------------------------------------------------------------
# Model revisions.  Lingshu and Qwen were downloaded from the official
# ModelScope mirrors of the Hugging Face repositories.  Both the Hugging Face
# commit and the ModelScope snapshot commit are recorded; the local files were
# fetched at the ModelScope revision.
# ---------------------------------------------------------------------------
MODEL_SPECS = {
    "lingshu": {
        "repo": "lingshu-medical-mllm/Lingshu-7B",
        "hf_revision": "b98aecd41dfd9d7545a6b8e2f4743ae8471bd7a9",
        "modelscope_revision": "ca43209a43c6ea536a67229381c1c67e1674ebc4",
        "source": "ModelScope (official mirror)",
        "license": "MIT",
        "dtype": "bfloat16",
    },
    "qwen": {
        "repo": "Qwen/Qwen2.5-7B-Instruct",
        "hf_revision": "a09a35458c702b33eeacc393d103063234e8bc28",
        "modelscope_revision": "16c174980d8a1492910551634b4969e69cdc2444",
        "source": "ModelScope (official mirror)",
        "license": "Apache-2.0",
        "dtype": "bfloat16",
    },
}

# Conditions.  Cpaired is the field-name/value paired diagnostic version of C.
CONDITIONS = ("Q", "I", "C", "S", "U", "CP")
CONDITION_LABELS = {
    "Q": "Q",
    "I": "I",
    "C": "C (compact)",
    "S": "S (derangement)",
    "U": "U (all unknown)",
    "CP": "Cpaired",
}
QWEN_CONDITIONS = ("Q", "C", "S", "U", "CP")

# Primary comparisons (BA difference in percentage points; first minus second).
MAIN_COMPARISONS = (
    ("C", "I"),
    ("C", "S"),
    ("C", "U"),
    ("I", "Q"),
    ("CP", "C"),
)

# Research decision constants from section 6 (pre-locked before test).
TOLERANCE_PP = 5.0

# ---------------------------------------------------------------------------
# Public/private boundary: everything written under artifacts/ is local and
# must not be committed.  The synthetic example under examples/ is publishable.
# ---------------------------------------------------------------------------
SYNTHETIC_CODES_C = ("高", "低", "中", "?", "低", "中", "高", "低")
SYNTHETIC_CODES_S = ("低", "高", "?", "中", "高", "低", "?", "中")
