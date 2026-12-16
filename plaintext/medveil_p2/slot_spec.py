"""MedVeil P2 input contract. Standard library only, no data or model access.

Run this file to export the public field dictionary and unfilled evidence block.
The equations for the feature codes are in PROTOCOL.md.
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence


@dataclass(frozen=True)
class Field:
    slot: str
    group: str
    name: str
    operator: str


def make_fields() -> tuple[Field, ...]:
    fields: list[Field] = []

    def add(group: str, name: str, op: str) -> None:
        fields.append(Field(f"S{len(fields) + 1:03d}", group, name, op))

    # Same names and raw operators as the eight P1 fields.
    for name, key in (
        ("面积占比", "area_ratio"), ("轮廓圆度", "circularity"),
        ("外接框长宽比", "bbox_aspect"), ("左右反射差", "lr_reflection"),
        ("上下反射差", "tb_reflection"), ("区域平均亮度", "mean_luma"),
        ("亮度标准差", "std_luma"), ("区域与周围背景平均色差", "lab_color_contrast"),
    ):
        add("基础", name, "p1." + key)
    for name, key in (
        ("凸包填充率", "solidity"), ("外接框填充率", "extent"),
        ("主轴长短比", "axis_ratio"), ("质心偏离框心程度", "center_offset"),
        ("边界半径变异系数", "radius_cv"), ("边界相对半径跨度", "radius_spread"),
        ("周长与凸包周长比", "hull_perimeter_ratio"), ("平滑前后周长比", "smooth_perimeter_ratio"),
    ):
        add("形状", name, "shape." + key)
    for axis, key in (("左右", "lr"), ("上下", "tb")):
        for name, op in (
            ("轮廓不重合率", "xor_fraction"), ("镜像平均色差", "mean_de"),
            ("镜像平均彩度差", "mean_abs_C"), ("镜像平均纹理差", "mean_abs_T1"),
        ):
            add("对称性", axis + name, f"mirror.{key}.{op}")
    for name, key in (
        ("内外明度差", "delta_L"), ("内外红绿轴差", "delta_a"),
        ("内外黄蓝轴差", "delta_b"), ("内外彩度差", "delta_C"),
        ("内外平均色差", "delta_E"), ("内外明度标准差之差", "delta_sd_L"),
        ("边界明度梯度中位数", "median_G1"), ("边界明度梯度标准差", "sd_G1"),
    ):
        add("边缘", name, "edge." + key)

    channels = (("明度", "L"), ("红绿轴", "a"), ("黄蓝轴", "b"), ("彩度", "C"))
    for channel, ch in channels:
        for name, op in (
            ("均值", "mean"), ("标准差", "sd"), ("第10百分位", "q10"),
            ("中位数", "q50"), ("第90百分位", "q90"), ("四分位距", "iqr"),
            ("偏度", "skew"), ("分布熵", "entropy"),
        ):
            add("区域颜色", channel + name, f"color.{ch}.{op}")

    for d in (1, 2, 4, 8):
        for name, op in (
            ("对比度", "contrast"), ("相异度", "dissimilarity"), ("同质性", "homogeneity"),
            ("角二阶矩", "asm"), ("联合熵", "entropy"), ("相关性", "correlation"),
            ("同级比例", "same"), ("大灰度差比例", "far"),
        ):
            add("灰度共生", f"步长{d}的{name}", f"glcm.{d}.{op}")
    for sigma in (1, 2, 4, 8):
        for name, op in (
            ("梯度均值", "mean_G"), ("梯度第90百分位", "q90_G"),
            ("局部明度波动均值", "mean_T"), ("局部明度波动标准差", "sd_T"),
            ("暗斑响应均值", "mean_D"), ("暗斑响应第90百分位", "q90_D"),
            ("亮斑响应均值", "mean_B"), ("亮斑响应第90百分位", "q90_B"),
        ):
            add("多尺度纹理", f"尺度{sigma}的{name}", f"scale.{sigma}.{op}")

    for i, direction in enumerate(("上", "右上", "右", "右下", "下", "左下", "左", "左上")):
        for name, op in (
            ("面积份额", "share"), ("相对边界半径", "radius_q90"),
            ("明度均值", "mean_L"), ("红绿轴均值", "mean_a"), ("黄蓝轴均值", "mean_b"),
            ("明度标准差", "sd_L"), ("与全区平均色差", "delta_E"),
            ("边界梯度均值", "mean_edge_G1"),
        ):
            add("方位分布", f"{direction}方{name}", f"sector.{i}.{op}")

    for i, band in enumerate(("外缘层", "次外层", "次内层", "核心层")):
        for channel, ch in channels:
            for name, op in (
                ("均值", "mean"), ("标准差", "sd"),
                ("第10百分位", "q10"), ("第90百分位", "q90"),
            ):
                add("由外向内", band + channel + name, f"band.{i}.{ch}.{op}")

    assert len(fields) == len({f.name for f in fields}) == len({f.operator for f in fields}) == 256
    return tuple(fields)


FIELDS = make_fields()
LEVELS = ("低", "中", "高", "缺")
LEGEND = (
    "各项按训练集三分位分为低、中、高。缺表示无可用记录。"
    "明度越高越亮，红绿轴越高越偏红，黄蓝轴越高越偏黄。"
    "内外差按内侧减外侧计算，色差表示距离。方位按图像方向。"
    "各项只表示该指标的相对大小。"
)


def evidence(values: Sequence[str] | None = None, levels: Sequence[str] = LEVELS) -> str:
    """Render literal values or a public template. Placeholders never go to the model."""
    if len(levels) != 4 or len(set(levels)) != 4 or any(len(v) != 1 for v in levels):
        raise ValueError("expected four distinct single characters")
    if values is not None and (len(values) != len(FIELDS) or any(v not in levels for v in values)):
        raise ValueError("expected one valid level for each of 256 fields")
    legend = LEGEND if tuple(levels) == LEVELS else (
        f"编码 {levels[0]}为低，{levels[1]}为中，{levels[2]}为高，{levels[3]}为缺。\n" + LEGEND
    )
    lines = [legend]
    last_group = None
    for i, field in enumerate(FIELDS):
        if field.group != last_group:
            lines.append(f"【{field.group}】")
            last_group = field.group
        value = "{" + field.slot + "}" if values is None else values[i]
        lines.append(f"{field.name}={value}")
    return "\n".join(lines)


def private_positions(slots: Sequence[int], length: int) -> frozenset[int]:
    """Input indices are token offsets in an unpadded chat, not character offsets."""
    if len(slots) != len(FIELDS) or any(i < 0 or i >= length - 1 for i in slots):
        raise ValueError("expected 256 value positions strictly before the readout")
    if any(a >= b for a, b in zip(slots, slots[1:])):
        raise ValueError("value positions must be strictly increasing")
    return frozenset((*slots, length - 1))


def allowed(q: int, k: int, sensitive: frozenset[int], isolated: bool) -> bool:
    """Scalar reference for a tensor mask. Query is row, key is column."""
    return k <= q and (not isolated or q in sensitive or k not in sensitive)


def export(directory: Path) -> None:
    with (directory / "attributes.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=("slot", "group", "name", "operator"), lineterminator="\n")
        writer.writeheader()
        writer.writerows(asdict(f) for f in FIELDS)
    (directory / "template.txt").write_text(evidence() + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    export(Path(__file__).resolve().parent)
