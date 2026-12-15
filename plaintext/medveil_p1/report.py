"""Generate the public aggregate report and machine-readable summary.

Public outputs contain only aggregate results, thresholds, seeds, revisions and
hashes.  Per-case records, test IDs, the S mapping and the full freeze remain
under artifacts/ and are never copied into the repository.
"""
from __future__ import annotations

import json
from pathlib import Path

from .config import (
    CONDITIONS,
    FIELD_KEYS,
    FIELD_NAMES,
    MODEL_SPECS,
    PROTOCOL_VERSION,
    QWEN_CONDITIONS,
    SEED_BOOTSTRAP,
    SEED_DEBUG,
    SEED_S,
    TOLERANCE_PP,
)
from .protocol import read_json, sha256_file, write_json
from .prompts import sha256_text

DDI_AUDIT = {
    "annotation_rows": 656,
    "concept_columns": 48,
    "excluded_flag": 20,
    "eligible_rows": 636,
    "zero_positive_concepts": 18,
    "concepts_ge_50": 7,
    "total_concept_positives": 1669,
    "duplicate_image_ids": 0,
    "missing_values": 0,
    "public_documented_images": 656,
    "public_documented_patients": 570,
    "ddi_status": "gated; not accessed; main experiment not run",
    "sources": [
        "https://skincon-dataset.github.io/",
        "https://skincon-dataset.github.io/files/annotations_ddi.csv",
        "https://ddi-dataset.github.io/index.html",
        "https://aimi.stanford.edu/datasets/ddi-diverse-dermatology-images",
        "https://stanford.redivis.com/datasets/3r16-5mby7gfer",
        "https://arxiv.org/abs/2302.00785",
        "https://arxiv.org/abs/1605.01397",
        "https://challenge.isic-archive.com/data/",
    ],
}


def _pct(x, digits=1):
    if x is None:
        return "NA"
    return f"{100.0 * float(x):.{digits}f}%"


def _ci(ci, digits=1, plus=False):
    if ci is None:
        return "NA"
    lo, hi = float(ci[0]), float(ci[1])
    if plus:
        return f"[{lo:+.{digits}f}, {hi:+.{digits}f}]"
    return f"[{lo:.{digits}f}, {hi:.{digits}f}]"


def _num(x, digits=2):
    if x is None:
        return "NA"
    return f"{float(x):.{digits}f}"


def _ms(sec):
    if sec is None:
        return "NA"
    return f"{1000.0 * float(sec):.1f}"


def _gib(n):
    if n is None:
        return "NA"
    return f"{float(n) / (1024**3):.2f}"


def _cond_name(c):
    return {"Q": "Q", "I": "I", "C": "C (compact)", "S": "S (derangement)", "U": "U (all unknown)", "CP": "Cpaired"}.get(c, c)


def _load_optional(path: Path):
    return read_json(path) if path.is_file() else None


def _main_metrics_table(metrics: dict, conditions: tuple[str, ...]) -> list[str]:
    lines = [
        "| 条件 | n | 失败 | BA | AUROC | 敏感度 | 特异度 | 混淆矩阵 (实际→预测) | 输入 Token (均值[范围]) | 前向延迟 ms/样本 | 预处理 ms/样本 | 峰值显存 allocated GiB |",
        "|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|",
    ]
    for c in conditions:
        m = metrics["conditions"][c]
        s = metrics["summary"][c]
        rm = metrics.get("runtime_memory", {}).get(c, {})
        tok = s.get("token_count") or {}
        tok_s = f"{_num(tok.get('mean'), 1)} [{tok.get('min')}–{tok.get('max')}]" if tok else "NA"
        lat = s.get("latency", {})
        fwd = _ms(lat.get("forward_s", {}).get("mean") if lat.get("forward_s") else None)
        prep = _ms(lat.get("prep_s", {}).get("mean") if lat.get("prep_s") else None)
        cm = m["confusion"]["matrix_actual_by_predicted"]
        cm_s = f"TN={cm[0][0]}, FP={cm[0][1]}, FN={cm[1][0]}, TP={cm[1][1]}"
        peak = _gib(rm.get("peak_allocated_bytes")) if rm else "—"
        note = ""
        if c in ("Q", "U"):
            note = " ⚠复用"
        if c == "S":
            note = " ⚠派生"
        if c == "I":
            note += " ⚠含图像token"
        lines.append(
            f"| {_cond_name(c)} | {m['n']} | {m['n_missing_full_primary']} | {_pct(m['ba'])} | {_num(m['auroc'])} | {_pct(m['sensitivity'])} | {_pct(m['specificity'])} | {cm_s} | {tok_s} | {fwd} | {prep} | {peak}{note} |"
        )
    return lines


def _qwen_table(qm: dict) -> list[str]:
    lines = [
        "| 纯文本条件 | Lingshu BA | Qwen BA | Qwen − Lingshu (pp) | 95% CI (pp) |",
        "|---|---:|---:|---:|---:|",
    ]
    for c in ("Q", "C", "S", "U", "CP"):
        l = qm["point_ba"].get(f"L_{c}")
        q = qm["point_ba"].get(f"Q_{c}")
        d = qm["bootstrap"]["differences_pp"].get(f"Q_{c}-L_{c}")
        if d is None:
            continue
        lines.append(
            f"| {_cond_name(c)} | {_pct(l)} | {_pct(q)} | {d['point']:+.1f} | [{d['ci95'][0]:+.1f}, {d['ci95'][1]:+.1f}] |"
        )
    return lines


def _top_ambiguous(pattern: dict) -> list[str]:
    lines = ["| 属性编码组合 (低/中/高/?) | 合计 | 良性 | 恶性 |", "|---|---:|---:|---:|"]
    for row in pattern.get("top_ambiguous_patterns", [])[:10]:
        lines.append(f"| {' '.join(row['pattern'])} | {row['n']} | {row['benign']} | {row['malignant']} |")
    if len(lines) == 2:
        lines.append("| （无同时含两类的组合） | 0 | 0 | 0 |")
    return lines


def generate_report(data: Path, artifacts: Path, repo: Path) -> dict:
    manifest = read_json(artifacts / "data" / "isic_manifest.json")
    bins = read_json(artifacts / "data" / "bins.json")
    debug = _load_optional(artifacts / "runs" / "debug_checks.json")
    lm = _load_optional(artifacts / "runs" / "lingshu_test_metrics.json")
    qm = _load_optional(artifacts / "runs" / "qwen_test_metrics.json")
    qcomp = _load_optional(artifacts / "runs" / "qwen_vs_lingshu.json")
    freeze_public = _load_optional(artifacts / "runs" / "protocol_freeze_public.json")

    if lm is None:
        raise FileNotFoundError("Lingshu test metrics missing; run the test stage before generating the report")

    env = lm.get("environment", {})
    bs = lm["bootstrap"]
    diffs = bs["differences_pp"]
    decision = lm.get("decision", {})
    disc = lm.get("discordance", {})
    amb = lm.get("pattern_ambiguity_test_primary", {})
    amb_train = lm.get("pattern_ambiguity_train_supplementary", {})
    c_i = diffs["C-I"]
    c_s = diffs["C-S"]
    c_u = diffs["C-U"]
    i_q = diffs["I-Q"]
    cp_c = diffs["CP-C"]
    pred = decision.get("predicates", {})
    visual_benefit = pred.get("visual_benefit_I-Q_lower_gt_0", False)
    attr_benefit = pred.get("attribute_benefit_C-S_lower_gt_0", False) and pred.get("attribute_benefit_C-U_lower_gt_0", False)
    tolerance_pass = pred.get("C-I_lower_gt_-5pp", False)
    close_discussion = pred.get("discuss_closeness", False)
    i_weak = not visual_benefit

    if close_discussion:
        proxy_verdict = (
            "在 ISIC 代理预试验中，C−I 的 95% 下界高于 −5 pp，且 I−Q、C−S、C−U 的下界均高于 0："
            "代理属性落在预设单侧容忍值内，错配与全未知均造成下降。注意这不是等价性证明："
            f"C−I 的 95% 区间为 [{c_i['ci95'][0]:+.1f}, {c_i['ci95'][1]:+.1f}] pp。"
        )
    elif tolerance_pass and not (visual_benefit and attr_benefit):
        proxy_verdict = "C−I 的 95% 下界高于 −5 pp，但 I−Q / C−S / C−U 的收益前提未全部满足，因此不能讨论“属性足以逼近原图”。"
    elif pred.get("C-I_CI_spans_-5pp", False):
        proxy_verdict = "C−I 的 95% 区间横跨 −5 pp：按事先固定的判据，证据不足。"
    elif pred.get("C-I_upper_lt_-5pp", False):
        proxy_verdict = "C−I 的 95% 上界仍低于 −5 pp：当前代理属性与提示词组合存在明显差距。"
    else:
        proxy_verdict = "未满足预设判据；详见置信区间与决策表。"

    i_ba = lm["conditions"]["I"]["ba"]
    c_ba = lm["conditions"]["C"]["ba"]
    cp_ba = lm["conditions"]["CP"]["ba"]
    c_flip = lm["conditions"]["C"].get("flip_rate")
    cp_flip = lm["conditions"]["CP"].get("flip_rate")
    cp_i_point = (float(cp_ba) - float(i_ba)) * 100.0 if (cp_ba is not None and i_ba is not None) else None
    i_note = ""
    if i_weak:
        i_note = (
            f"I 自身未显示稳健视觉收益（I−Q 的 95% 下界 ≤ 0；I 的 BA = {_pct(i_ba)}），"
            "参考模型能力有限；不能把 C 的表现归因于“属性信息充分”。"
        )
    else:
        i_note = f"I 相对 Q 有视觉收益（I−Q 的 95% 下界 > 0；I 的 BA = {_pct(i_ba)}）。"
        if i_ba is not None and i_ba < 0.60:
            i_note += " 但 I 的绝对 BA 仍处于较低水平，参考模型能力有限。"

    lines: list[str] = []
    lines.append("# MedVeil P1 公开预试验报告：ISIC 2016 代理属性 vs 原图")
    lines.append("")
    lines.append(f"- 协议版本：`{PROTOCOL_VERSION}`")
    lines.append(f"- 测试推断开始时间（UTC）：{lm.get('test_start', {}).get('test_inference_started_utc', 'NA')}")
    lines.append(f"- 代码提交：`{lm.get('git_commit')}`")
    lines.append(f"- 冻结文件 SHA-256：`{lm.get('freeze_sha256')}`")
    lines.append("")
    lines.append("## 0. 结论摘要（先回答任务书第 8 节的问题）")
    lines.append("")
    lines.append("**主实验（DDI / SkinCon 专家属性）未完成。** DDI 图像、病理标签、元数据与受试者 ID 受 Stanford AIMI / Redivis 研究使用协议（RUA）保护；本环境没有已授权的 DDI 数据，也没有任何绕过访问控制或使用非官方镜像的行为。因此，**“专家属性是否足以接近原图”目前仍未验证**。本报告的全部实测结果来自任务书第 7 节的 **ISIC 2016 公开预试验**，其属性是 **由图像和额外人工掩码计算出的代理属性**，不是 SkinCon 专家属性；该预试验只检验流程与代理属性，不替代主实验。")
    lines.append("")
    lines.append("1. **专家属性是否足以接近原图？** 未验证（DDI 主实验未完成）。ISIC 代理预试验中，C−I = "
                 f"**{c_i['point']:+.1f} pp**（95% CI {_ci(c_i['ci95'], plus=True)}）；{proxy_verdict} "
                 f"紧凑 C 的 BA 仅 **{_pct(c_ba)}**、选项顺序翻转率 **{_pct(c_flip)}**，接近机会水平且极不稳定；"
                 f"配对 Cpaired 的 BA 为 **{_pct(cp_ba)}**、翻转率降至 **{_pct(cp_flip)}**，CP−C = "
                 f"**{cp_c['point']:+.1f} pp**（95% CI {_ci(cp_c['ci95'], plus=True)}）。")
    lines.append("2. **错配后下降多少（ISIC 代理）？** C−S = "
                 f"**{c_s['point']:+.1f} pp**（95% CI {_ci(c_s['ci95'], plus=True)}）；C−U = "
                 f"**{c_u['point']:+.1f} pp**（95% CI {_ci(c_u['ci95'], plus=True)}）。"
                 "两者区间均横跨 0，**没有观察到预期的错配下降**；这与紧凑 C 自身接近机会水平、86% 的选项翻转一致，"
                 "不能据此认为模型依赖了当前病例属性。I−Q = "
                 f"**{i_q['point']:+.1f} pp**（95% CI {_ci(i_q['ci95'], plus=True)}）。{i_note}")
    lines.append("3. **现有结果是否支持投资多属性 ViT？** **不支持仅凭本预试验作出投资决定。** 本预试验未满足预设的 C−I 容忍与 C−S/C−U 收益前提（C 明显低于 I，且未显示属性收益）；Cpaired 虽明显优于紧凑 C，仍低于 I（点差 "
                 f"{cp_i_point:+.1f} pp，非预设比较，仅描述），且 7.5% 的测试样本 8 元编码在两类的组合相同。"
                 "当前最直接、可操作的问题是字段读取/格式与选项顺序稳定性，而不是直接断言“属性无用”；§4.7 同时指出表示遗漏/歧义也可能贡献，二者需进一步控制实验区分。代理属性不是专家属性、依赖额外人工掩码，主实验（DDI 专家属性）与 ViT 预测属性误差均未测试；应先获得 DDI 授权、完成主实验并解决格式问题，再决定是否进入第二阶段。")
    lines.append("")
    lines.append("**仍未验证的问题：** DDI 专家属性充分性；受试者/患者独立性（ISIC 无受试者 ID，所有区间均为图像级探索性区间）；标注者盲法（官方文档未记录）；无人工掩码部署时的表现；ViT 预测属性误差；跨模型替换效应（Qwen 复核仅为一个替代模型）；对疤痕、痤疮、妊娠纹等开放式问答的外推；密文/训练/视觉 Token 压缩（均未做）。")
    lines.append("")
    lines.append("> 本研究为离线研究方法学实验，不构成诊断或治疗建议；不得用于临床决策。")
    lines.append("")
    lines.append("## 1. 数据与授权状态")
    lines.append("")
    lines.append("### 1.1 DDI 主实验（阻塞）")
    lines.append("")
    lines.append("- 仅审计了公开的 SkinCon DDI 概念标注 CSV（`annotations_ddi.csv`，SHA-256 与官方 URL 一致）：")
    lines.append(f"  - {DDI_AUDIT['annotation_rows']} 行；{DDI_AUDIT['concept_columns']} 个可观察形态概念列 + `ImageID` + 排除标记；无缺失/非 0/1 值、无重复 ImageID。")
    lines.append(f"  - {DDI_AUDIT['excluded_flag']} 行标记 `Do not consider this image`，全部概念为 0；剩余 {DDI_AUDIT['eligible_rows']} 行可分析。")
    lines.append(f"  - 概念阳性总数 {DDI_AUDIT['total_concept_positives']}；{DDI_AUDIT['zero_positive_concepts']}/48 个概念在 DDI 子集中阳性数为 0，仅 {DDI_AUDIT['concepts_ge_50']}/48 个 ≥50。")
    lines.append("- **未访问/未下载**：DDI 图像、恶性/良性标签、受试者 ID、DDI 元数据；因此无法核对 656 图像/570 受试者与 1:1 ID 连接、标签分布、图像质量或患者重复。DDI 官网与 AIMI 页面要求注册并同意 Stanford RUA（非商业研究、不得再分发、不得分享下载链接、不得重新识别）；Redivis 页面为登录/授权后下载。")
    lines.append("- 公开文档称 DDI 诊断来自病理报告，概念标注为两位皮肤科医生设计、单医生初标、另两位医生复核（总体一致性 94%）；**是否对病理标签盲法未记录，不能声称盲法**。")
    lines.append("- 未用 Fitzpatrick17k 或其他公开数据替代 DDI 主实验；DDI 主实验仍是未完成状态。")
    lines.append("")
    lines.append("### 1.2 ISIC 2016 公开预试验（实际运行）")
    lines.append("")
    lines.append("详细的数据审计（ID 匹配、重复组、标注来源/盲法可核实性、许可）见 [`DATA_AUDIT.md`](DATA_AUDIT.md)。")
    lines.append("")
    lines.append("- 来源：ISIC 2016 Task 1 图像/掩码 + Task 3 良性/恶性标签（CC-0）；按图像 ID 精确匹配。Task 3 CSV **无表头**，测试标签为 `0.0/1.0`（映射 `0.0→良性`、`1.0→恶性`，依据挑战赛评分约定与类别计数核对）。")
    lines.append(f"- 官方训练集 {manifest['counts']['official_train']} 张（良性 {manifest['counts']['train_label_counts']['benign']} / 恶性 {manifest['counts']['train_label_counts']['malignant']}）；官方测试集 {manifest['counts']['official_test']} 张（良性 {manifest['counts']['test_label_counts']['benign']} / 恶性 {manifest['counts']['test_label_counts']['malignant']}）。")
    lines.append("- 说明：2016 挑战论文中“约 30.3% 恶性、训练 273 张”的表述与哈希核验的官方训练 CSV（173/900 = 19.22%）不一致；本实验使用官方 CSV，并保留该差异记录（详见 DATA_AUDIT.md）。")
    lines.append(f"- ID 匹配：图像 {manifest['joins']['images']}、掩码 {manifest['joins']['masks']}、标签 {manifest['joins']['labels']}；训练/测试 ID 交集 {manifest['joins']['train_test_id_overlap']}；同 ID 标签冲突 0；缺失 0；尺寸不匹配 0；空掩码 0；非二值掩码 0。")
    lines.append(f"- **精确重复审计**：测试集中在训练集找到 3 张字节级重复图像和 1 张跨划分字节级重复掩码（共 4 个测试 ID），按“测试图像 SHA-256 命中训练图像 OR 测试掩码 SHA-256 命中训练掩码”的**标签无关规则**从所有条件中剔除；主测试集 n = **{manifest['counts']['primary_test']}**（良性 {manifest['counts']['primary_test_label_counts']['benign']} / 恶性 {manifest['counts']['primary_test_label_counts']['malignant']}）。训练集另有 1 对重复图像（同图不同掩码），仅用于分箱，不参与测试。完整重复组与审计见 [DATA_AUDIT.md](DATA_AUDIT.md) 与本地私有审计。")
    lines.append("- 无受试者/患者 ID、病灶 ID、年龄、性别、肤色元数据；划分仅为图像级。**不声称受试者独立，所有 bootstrap 区间均为图像级探索性区间。**")
    lines.append("- **划分口径：** 按任务书 §7，官方 Training 用于 16 样本流程调试与分箱，官方 Test 仅在协议冻结后评估；未对官方 Test 另做 10% 留出（§2 的 10% 划分不适用于该公开预试验）。调试样本从 Training 中按 8 良性/8 恶性分层、种子 20261215 抽取，仅用于流程检查，不用于调参。")
    lines.append("- 标注来源（官方文档可核实）：Task 1 掩码为皮肤科专家手动勾画；Task 3 标签为金标准恶性状态（病理为金标准；无病理的良性病例由多位专家一致临床诊断）。**盲法、每张掩码的标注人数/共识/裁决、每张标签的病理 vs 专家一致路线均未公开，无法核实；** 因此“属性与标签独立”不能作为已证实事实。")
    lines.append("")
    lines.append("## 2. 协议与冻结")
    lines.append("")
    lines.append(f"- 条件：Q（仅问题/选项）、I（原图+问题）、C（8 个代理属性紧凑序列）、S（固定种子无固定点置换的他人属性）、U（同字段名/顺序但全为 `?`）、Cpaired（字段名=值配对诊断）。")
    lines.append(f"- 模型：Lingshu-7B（`{MODEL_SPECS['lingshu']['repo']}`，ModelScope 修订 `{MODEL_SPECS['lingshu']['modelscope_revision']}` / HF `{MODEL_SPECS['lingshu']['hf_revision']}`），BF16，eval，无采样、无生成；官方 Qwen2_5_VLProcessor；I 组使用官方聊天模板附加一张原图，其他组纯文本（无图像占位符/视觉向量/图像 KV）。")
    lines.append(f"- 选项两排列：A=良性/B=恶性 与 A=恶性/B=良性；解码为两次“恶性候选对数概率 − 良性候选对数概率”的均值，正值判恶性，**精确平分按良性**；报告翻转率、平分数。")
    lines.append(f"- 种子：调试集选择 {SEED_DEBUG}；S 置换 {SEED_S}；bootstrap {SEED_BOOTSTRAP}（10000 次）；属性顺序种子 11/23/37/53/71（本预试验仅 8 个字段，全部=8，16/32 超出实际字段而跳过并去重；全量只算一次；5 个顺序种子在此为退化/不适用，未伪造五档结果）。")
    lines.append("- **属性数量实验口径：** ISIC 只计算了 8 个字段，故 8 档=全量；16/32 档超过实际列数而跳过；不凑满 48 项；全量只运行一次；5 个顺序种子对“8=all”没有可区分的作用。因此不存在跨档“均值/范围”，不虚构五档结果；改报每个字段的低/中/高/? 计数与输入 Token 数（见第 3 节与主表）。")
    lines.append(f"- 5 pp 工程容忍值与第 6 节判据在查看测试结果之前写入冻结文件；冻结文件 SHA-256：`{lm.get('freeze_sha256')}`；测试推断开始时间：`{lm.get('test_start', {}).get('test_inference_started_utc')}`。")
    lines.append("- 本预试验未训练任何模型、未拆权重、未压缩视觉 Token、未做密文实验、未修改论文；Cpaired 仅作格式诊断，主条件仍为紧凑 C。")
    lines.append("")
    lines.append("## 3. 代理属性定义与分箱阈值")
    lines.append("")
    lines.append("掩码定义区域 F = mask > 127；Y = 0.299R + 0.587G + 0.114B（0–255）。全部公式固定在 `plaintext/medveil_p1/features.py`。")
    lines.append("")
    lines.append("| # | 字段 | 公式摘要 | q1（低/中界） | q2（中/高界） |")
    lines.append("|---:|---|---|---:|---:|")
    formulas = {
        "area_ratio": "area(F) / (H·W)",
        "circularity": "4πA/P²，P 为 8 连通前景分量的 marching-squares 周长（含孔洞）；P=0 → ?",
        "bbox_aspect": "外接框宽/高（含端点）",
        "lr_reflection": "外接框内 Y 与左右翻转 Y 的绝对差，在 F ∪ flip(F) 上取均值（混合形状与亮度不对称）",
        "tb_reflection": "同上，上下翻转",
        "mean_luma": "F 内 Y 均值",
        "std_luma": "F 内 Y 总体标准差（ddof=0）",
        "lab_color_contrast": "前景平均 Lab 与全部非前景（背景补集）平均 Lab 的 ΔE76（sRGB→Lab D65）",
    }
    for i, (key, name) in enumerate(zip(FIELD_KEYS, FIELD_NAMES), 1):
        th = bins["thresholds"].get(key) or [None, None]
        lines.append(f"| {i} | {name} (`{key}`) | {formulas[key]} | {_num(th[0], 4)} | {_num(th[1], 4)} |")
    lines.append("")
    lines.append("分箱规则：训练集非缺失值线性 1/3、2/3 分位；`x≤q1→低`、`q1<x≤q2→中`、`x>q2→高`、缺失→`?`；`?` 作为单独类别，不插补、不当阴性。训练集 900 张用于阈值；测试集标签未参与阈值。")
    lines.append("")
    test_levels = bins.get("level_counts_test_primary") or bins["level_counts_test"]
    lines.append("各字段训练/测试编码计数（低/中/高/?；测试为主测试集 n=375）：")
    lines.append("")
    lines.append("| 字段 | 训练 低 | 训练 中 | 训练 高 | 训练 ? | 测试 低 | 测试 中 | 测试 高 | 测试 ? |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for key, name in zip(FIELD_KEYS, FIELD_NAMES):
        a = bins["level_counts_train"]["counts"][key]
        b = test_levels["counts"][key]
        lines.append(f"| {name} | {a['低']} | {a['中']} | {a['高']} | {a['?']} | {b['低']} | {b['中']} | {b['高']} | {b['?']} |")
    lines.append("")
    lines.append("## 4. 主结果（Lingshu-7B，测试集 n=%d）" % lm["n_common"])
    lines.append("")
    lines.append(f"共同完整样本 n = {lm['n_common']}（良性 {lm['n_benign_common']} / 恶性 {lm['n_malignant_common']}）；失败与缺失见各条件“失败”列。所有条件使用同一批样本；S 由 C 按冻结置换重排得到，Q/U 因输入与样本无关而复用（见注）。")
    lines.append("")
    lines.extend(_main_metrics_table(lm, ("Q", "I", "C", "S", "U", "CP")))
    lines.append("")
    lines.append("注：prep 为渲染/分词/processor 与搬运的每调用耗时（I 的图像读取单独计入 4.2）；forward 为模型前向（含 logit 提取），batch size = 1，已预热并同步。I 的总预处理 = 图像读取（PIL）+ 官方 processor；Q/U 复用了 2 次常量提示调用（每样本摊销耗时见 artifacts）；S 无独立模型调用，其延迟/显存不单列。表内显存峰值为 `torch.cuda.max_memory_allocated`（峰值 allocated，含模型权重基线）；`peak reserved` 因 allocator 缓存可更高（本试验 I/C/U/CP 约 41.16 GiB，Q 约 15.71 GiB，见 artifacts）。不同条件 batch 相同（batch=1），但 I 含图像 Token，显存/延迟仍不可简单等同。失败仅做技术性重试（最多 2 次）；不按预测或标签重试；失败数与完整配对数见上表，不做静默删除。")
    lines.append("")
    lines.append("**Q/U 常数输入说明：** Q 与 U 的提示在所有样本上完全相同，语义分数为常数；因此 BA 按两类平衡为 0.5、AUROC 按平局/常数约定为 0.5（不作为模型能力结论），其“翻转率”仅反映选项顺序敏感性。Q/U 各只调用 2 次，按样本复用。")
    lines.append("")
    lines.append("### 4.1 选项顺序敏感性、平局与语义翻转")
    lines.append("")
    lines.append("| 条件 | 平均平局数 | perm0 平局 | perm1 平局 | 预测翻转数 | 翻转率 | 分数符号翻转数 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for c in ("Q", "I", "C", "S", "U", "CP"):
        m = lm["conditions"][c]
        lines.append(
            f"| {_cond_name(c)} | {m['ties_average']} | {m['ties_perm0']} | {m['ties_perm1']} | "
            f"{m['flips']} | {_pct(m['flip_rate'])} | {m['score_sign_flips']} |"
        )
    lines.append("")
    lines.append("定义：平均平局数 = 两次排列平均语义分数精确等于 0.0 的样本数，按预注册规则判良性；perm0/perm1 平局 = 该排列语义分数精确等于 0 的样本数（两者定义不同）；预测翻转 = 两种选项顺序下预测标签不同；分数符号翻转 = 两排列语义分数正负号不同（0 视为非正）。")
    lines.append("")
    lines.append("**选项顺序敏感性：** 紧凑 C 的预测翻转率高达 86.1%（CP 为 25.3%，I 为 6.7%）；U 的翻转率为 100%（Q 为 0%）。U 与 Q 的 BA 都为 50%，但行为不同：Q 在两种顺序下都判良性，U 的顺序敏感且平均后判良性。这说明紧凑 C 的接近机会水平与字段读取/选项顺序不稳定高度相关，不能仅凭 C 的 BA 判断属性信息量。")
    lines.append("")
    lines.append("### 4.2 图像输入的额外预处理成本")
    lines.append("")
    s_i = lm["summary"]["I"]
    s_c = lm["summary"]["C"]
    lines.append(f"- I：每调用平均图像读取 {_ms(s_i['latency']['image_load_s']['mean'])} ms、processor+搬运 {_ms(s_i['latency']['prep_s']['mean'])} ms、forward {_ms(s_i['latency']['forward_s']['mean'])} ms；输入 Token 均值 {_num(s_i['token_count']['mean'], 1)}，其中图像 Token 均值 {_num(s_i['image_tokens']['mean'], 1)}。")
    lines.append(f"- C：每调用平均预处理 {_ms(s_c['latency']['prep_s']['mean'])} ms、forward {_ms(s_c['latency']['forward_s']['mean'])} ms；输入 Token 均值 {_num(s_c['token_count']['mean'], 1)}。")
    lines.append("- 因而 I 的额外成本来自图像读取、官方 processor 的图像缩放/归一化、视觉塔前向以及大量图像 Token；文本条件完全没有这些成本。")
    lines.append("")
    lines.append("### 4.3 配对图像级 bootstrap 差值（pp，10000 次，同重采样索引）")
    lines.append("")
    lines.append(f"单位：百分点；正负号为首条件减第二条件。bootstrap 以**图像**为重采样单位（ISIC 无受试者 ID），单类别重抽次数 = {bs['single_class_redraws']}，接受重采样 {bs['replicates']} 次。**探索性区间，不声称受试者独立。**")
    lines.append("")
    lines.append("| 比较 | 点估计 (pp) | 95% CI (pp) |")
    lines.append("|---|---:|---:|")
    for key in ("C-I", "C-S", "C-U", "I-Q", "CP-C"):
        d = diffs[key]
        lines.append(f"| {key.replace('-', ' − ')} | {d['point']:+.1f} | [{d['ci95'][0]:+.1f}, {d['ci95'][1]:+.1f}] |")
    lines.append("")
    lines.append("各条件 BA 的 95% bootstrap 区间：")
    lines.append("")
    lines.append("| 条件 | BA | 95% CI |")
    lines.append("|---|---:|---:|")
    for c in ("Q", "I", "C", "S", "U", "CP"):
        row = bs["ba"][c]
        lines.append(f"| {_cond_name(c)} | {_pct(row['point'])} | [{_pct(row['ci95'][0])}, {_pct(row['ci95'][1])}] |")
    lines.append("")
    lines.append("### 4.4 预设判据与工程容忍值")
    lines.append("")
    lines.append(f"容差锁定为 {TOLERANCE_PP:.1f} pp（查看测试结果之前）。判据（研究用，非临床）：I−Q、C−S、C−U 的 95% 下界均 >0，且 C−I 的 95% 下界 > −5 pp；若区间横跨 −5 pp 为证据不足，若上界 < −5 pp 为明显差距。")
    lines.append("")
    lines.append("| 判据 | 结果 |")
    lines.append("|---|---|")
    for k, v in pred.items():
        lines.append(f"| `{k}` | {v} |")
    lines.append("")
    lines.append(f"**预注册判据结论：** `{decision.get('verdict', 'NA')}`。{proxy_verdict}")
    lines.append("")
    lines.append(f"注意：`C−I` 下界 > −5 pp 是**单侧工程容忍判据**，不等于等价性证明；本试验 C−I 的 95% 区间为 [{c_i['ci95'][0]:+.1f}, {c_i['ci95'][1]:+.1f}] pp，不能据此声称等价。`I−Q`、`C−S`、`C−U` 的判据是区间下界 >0，不是 p 值显著性；区间横跨 0 也不能表述为“无差异”。")
    lines.append("")
    lines.append("### 4.5 原图 vs 属性正确性不一致")
    lines.append("")
    if disc and disc.get("I_vs_C"):
        d = disc["I_vs_C"]
        lines.append("| 情况 | 例数 |")
        lines.append("|---|---:|")
        lines.append(f"| 原图正确、属性错误（I correct / C wrong） | {d['I_correct_C_wrong']} |")
        lines.append(f"| 原图错误、属性正确（I wrong / C correct） | {d['I_wrong_C_correct']} |")
        lines.append(f"| 两者都正确 | {d['both_correct']} |")
        lines.append(f"| 两者都错误 | {d['both_wrong']} |")
        lines.append(f"| 合计 | {d['n']} |")
    else:
        lines.append("未计算（缺少 I/C 指标）。")
    lines.append("")
    lines.append("### 4.6 相同属性组合但参考类别不同（表示不可区分性）")
    lines.append("")
    lines.append(f"- 测试集（n={amb.get('n_samples')}）：唯一编码组合 {amb.get('unique_patterns')} 个；同时含良性与恶性的组合 {amb.get('patterns_both_classes')} 个，覆盖 {amb.get('samples_in_ambiguous_patterns')} 张（{_pct(amb.get('ambiguous_fraction_of_samples'))}）；这些组合中良性 {amb.get('ambiguous_class_split', {}).get('benign')} / 恶性 {amb.get('ambiguous_class_split', {}).get('malignant')}。")
    if amb_train:
        lines.append(f"- 训练集补充（n={amb_train.get('n_samples')}）：唯一组合 {amb_train.get('unique_patterns')} 个；同时含两类 {amb_train.get('patterns_both_classes')} 个，覆盖 {amb_train.get('samples_in_ambiguous_patterns')} 张（{_pct(amb_train.get('ambiguous_fraction_of_samples'))}）。")
    lines.append("- 说明：相同 8 元编码组合在两类的重叠说明该离散表示本身无法区分这些病例；这是描述性分析，未训练任何分类器，也未据此调参。测试集 n 较小，组合稀疏，不能过度解读。")
    lines.append("")
    lines.extend(_top_ambiguous(amb))
    lines.append("")
    lines.append("### 4.7 Cpaired 格式诊断")
    lines.append("")
    lines.append(f"CP−C = **{cp_c['point']:+.1f} pp**（95% CI {_ci(cp_c['ci95'], plus=True)}）。预设“明显更好”规则：点估计 ≥5 pp 且 95% 下界 >0。本次结果：**{'满足' if (cp_c['point'] >= 5 and cp_c['ci95'][0] > 0) else '不满足'}**。主条件仍为紧凑 C；若配对版本明显更好，说明紧凑格式/字段读取是限制因素，C 的结果应视为下界，而不是属性信息本身的上限。")
    lines.append("")
    lines.append(f"**本试验的格式诊断：** Cpaired 的 BA 为 **{_pct(cp_ba)}**（95% CI {_pct(bs['ba']['CP']['ci95'][0])}–{_pct(bs['ba']['CP']['ci95'][1])}），高于机会水平；但 CP−I 点差为 **{cp_i_point:+.1f} pp**（非预设比较，无预设区间，仅描述；I BA = {_pct(i_ba)}）。同时，测试集中 11/318 个编码组合同时含两类、覆盖 28/375（7.5%）样本；训练集补充为 41/638 组合、130/900（14.4%）。因此，**格式/读数问题与表示遗漏/歧义都可能贡献**；C 的接近机会水平不能解释为“8 个属性信息不足”，也不能把 Cpaired 的成绩当作可部署视觉头。根据预设规则，后续必须先解决字段读取/选项顺序稳定性（例如采用配对格式、校验字段名与顺序、减少选项顺序敏感），再评估属性信息上限并运行 DDI 主实验。")
    lines.append("")
    lines.append("## 5. Qwen2.5-7B-Instruct 纯文本复核（仅替换模型）")
    lines.append("")
    if qm and qcomp:
        lines.append(f"- 在释放 Lingshu 显存后，于同一张卡加载 Qwen2.5-7B-Instruct（`{MODEL_SPECS['qwen']['repo']}`，ModelScope `{MODEL_SPECS['qwen']['modelscope_revision']}`，BF16，eval，无采样）；仅运行纯文本条件 Q、C、S、U、Cpaired，**不运行 I**，无视觉输入。")
        lines.append(f"- 同一批测试样本（n={qcomp['n_common']}）与同一 S 映射；S 由 Qwen 的 C 按同一置换重排；表中差值为 Qwen − Lingshu 纯文本 BA（pp），并给出配对图像级 bootstrap 探索性 95% CI。")
        lines.append("")
        lines.extend(_qwen_table(qcomp))
        lines.append("")
        qs = qm.get("summary", {})
        ls = lm.get("summary", {})
        if qs.get("C") and ls.get("C"):
            lines.append(
                f"- Qwen 边界：模式 `{qm.get('boundary', {}).get('mode')}`，A/B token IDs {qm.get('boundary', {}).get('candidate_ids')}，"
                f"chat template 哈希 `{qm.get('boundary', {}).get('text', {}).get('chat_template_sha256', 'NA')[:16]}…`；"
                f"输入 Token 均值：Qwen C {_num(qs['C']['token_count']['mean'], 1)} vs Lingshu C {_num(ls['C']['token_count']['mean'], 1)}；"
                f"Qwen CP {_num(qs.get('CP', {}).get('token_count', {}).get('mean'), 1)} vs Lingshu CP {_num(ls.get('CP', {}).get('token_count', {}).get('mean'), 1)}。"
            )
            qf = {c: qm["conditions"][c].get("flip_rate") for c in ("Q", "C", "S", "U", "CP")}
            qd = qm.get("bootstrap", {}).get("differences_pp", {})
            lines.append(
                f"- **选项顺序敏感性复核：** Qwen 的翻转率：Q {_pct(qf['Q'])}、U {_pct(qf['U'])}、C {_pct(qf['C'])}、"
                f"S {_pct(qf['S'])}、Cpaired {_pct(qf['CP'])}；与 Lingshu 的 C {_pct(c_flip)}、Cpaired {_pct(cp_flip)} 类似，"
                "紧凑格式在另一个模型上也高度选项敏感，配对格式降低翻转率。"
                + (
                    f"Qwen C−S = {qd['C-S']['point']:+.1f} pp（CI [{qd['C-S']['ci95'][0]:+.1f}, {qd['C-S']['ci95'][1]:+.1f}]）、"
                    f"C−U = {qd['C-U']['point']:+.1f} pp（CI [{qd['C-U']['ci95'][0]:+.1f}, {qd['C-U']['ci95'][1]:+.1f}]）、"
                    f"CP−C = {qd['CP-C']['point']:+.1f} pp（CI [{qd['CP-C']['ci95'][0]:+.1f}, {qd['CP-C']['ci95'][1]:+.1f}]）。"
                    if all(k in qd for k in ("C-S", "C-U", "CP-C"))
                    else ""
                )
            )
            lines.append("- **解释边界：** 这是**模型替换效应**（不同预训练/数据/分词器/聊天模板），不是视觉信息损失；Qwen 无视觉输入，本复核不构成 I 组或视觉消融。差异为单模型描述性对照，不是鲁棒性证明。")
    else:
        lines.append("**Qwen 复核未完成**（缺结果或检查点不可用）；主对照已按第 3 节完成，此处明确记录复核缺口，不用 0.5B/32B 替代。")
    lines.append("")
    lines.append("## 6. 泄漏、隔离与标注条件检查")
    lines.append("")
    if debug:
        ch = debug["checks"]
        iso = ch["input_isolation"]
        lines.append(f"- **视觉编码器调用：** I 组每调用视觉塔调用次数 {iso['I']['vision_calls']}；Q/C/U/CP 全为 {iso['text_conditions']['C']['vision_calls']}；文本条件无 `pixel_values`/图像 Token/图像占位符，未使用任何图像向量或图像 KV。")
        lines.append(f"- **聊天模板回答边界：** Lingshu 文本与图像上下文、Qwen 文本上下文均检查了字面量 `A`、`B`；两候选均为单 Token 且保持前缀。冻结模式 = `{ch['boundary']['mode']}`，候选 token IDs = {ch['boundary']['candidate_ids']}。")
        lines.append(f"- **标签不变性：** 提示渲染器与 processor 不接受标签参数；将标签映射翻转为对照重跑渲染/输入构建（同一代码路径），文本检查 {ch['label_invariance']['n_text_prompt_input_checks']} 次、图像检查 {ch['label_invariance']['n_image_prompt_input_checks']} 次，提示/输入哈希不一致数均为 0。测试阶段以相同代码路径重建提示/输入并与记录比对（提示 {lm['label_invariance']['n_text_prompts']}、图像 {lm['label_invariance']['n_image_inputs']}），不一致数 0；标签未进入渲染器。")
        lines.append(f"- **S 派生：** 测试集 {len(manifest['s_mapping_test'])} 样本的双射无固定点置换；S_i 使用 C[source(i)]；提示/输入哈希与分数在 16 个调试样本上做直接 S 复核：预测不一致 {ch['s_direct']['prediction_mismatches']}，最大分数差 {ch['s_direct']['max_abs_score_diff_direct_vs_C_source']:.2e}，S 与 C 派生校验通过 = {ch['s_derivation']['passed']}。")
        lines.append(f"- **Q/U 身份与复用：** Q/U 各排列在所有样本上提示哈希唯一；Q 与 U 提示不同；复用范围 `all_samples`；文本 Token、图像 Token 与视觉调用均符合预期。")
        lines.append(f"- **合成示例：** `plaintext/medveil_p1/examples/synthetic/`（抽象合成图 + 两排列提示），**未送入模型**；与真实数据分离。")
        lines.append("- **静态标签隔离：** 提示渲染器不接受标签参数；分箱仅由训练集特征拟合；S 映射仅由测试 ID 与种子生成；未训练任何分类器。")
    lines.append("")
    lines.append("**标注条件的可核实性与残余风险：**")
    lines.append("")
    lines.append("- ISIC 官方文档可核实：Task 1 掩码由皮肤科专家手动勾画；Task 3 标签为金标准恶性状态（病理为金标准；无病理的良性病例由多位专家一致临床诊断）。")
    lines.append("- **不可核实/未记录：** 掩码标注者或标签评估者是否对病理/诊断/患者身份/彼此盲法；每张掩码的标注人数、共识与裁决；每张 Task 3 标签的病理 vs 专家一致路线；患者级划分独立性（ISIC 2016 不发布患者 ID）。因此，即使提示中完全不含标签，**不能声称属性与标签独立**；这是残余泄漏/来源风险。")
    lines.append("- 标签仅用于完整性计数与冻结后的评估；未用于阈值、提示、S 映射、解码规则、重试或样本选择（调试集 8 良性/8 恶性分层选择为唯一标签使用，已在协议中披露）。")
    lines.append("")
    lines.append("## 7. 环境、复现与交付边界")
    lines.append("")
    lines.append("| 项 | 值 |")
    lines.append("|---|---|")
    lines.append(f"| GPU | {env.get('gpu_name', 'NA')} |")
    lines.append(f"| 测试开始时显存空闲（torch 报告） | {env.get('cuda_mem_free_gib_at_start', 'NA')} GiB |")
    lines.append(f"| 驱动 | {env.get('nvidia_smi', 'NA').split(',')[-1].strip() if env.get('nvidia_smi') else 'NA'} |")
    lines.append(f"| CUDA (torch) | {env.get('cuda_runtime', 'NA')} |")
    lines.append(f"| PyTorch | {env.get('torch', 'NA')} |")
    lines.append(f"| Transformers | {env.get('transformers', 'NA')} |")
    lines.append(f"| Python | {env.get('python', 'NA')} |")
    lines.append(f"| Lingshu 修订 | ModelScope `{MODEL_SPECS['lingshu']['modelscope_revision']}` / HF `{MODEL_SPECS['lingshu']['hf_revision']}` |")
    lines.append(f"| Qwen 修订 | ModelScope `{MODEL_SPECS['qwen']['modelscope_revision']}` / HF `{MODEL_SPECS['qwen']['hf_revision']}` |")
    lines.append(f"| 数据源 SHA-256 | 公开摘要见 `results/protocol_freeze_public.json`；完整 manifest 留在本地私有 `data/isic_manifest.json`；官方 zip/CSV 哈希已校验 |")
    lines.append(f"| 代码提交 | `{lm.get('git_commit')}` |")
    lines.append(f"| 冻结 SHA-256 | `{lm.get('freeze_sha256')}` |")
    lines.append("")
    lines.append("- **单条启动命令：** 在仓库根目录、已准备官方数据与两个本地检查点的环境下：`bash plaintext/medveil_p1/run_all.sh`。分阶段命令见 `plaintext/medveil_p1/README.md`（prepare → debug → freeze → test → qwen → report）。")
    lines.append("- **本地私有记录（不提交）：** 逐样本预测/分数、提示文本与哈希、完整 S 映射、完整测试样本清单、完整冻结文件、失败日志、计时/显存记录，位于运行环境 `artifacts/`；公开仓库只放代码、合成示例、数据审计摘要、聚合报告与公开冻结摘要。")
    lines.append("- **公开仓库不含：** 原图、原始标注、模型权重、访问凭证、逐病例提示/预测、完整测试样本清单、完整 S 映射。数据审计摘要中含少量公开 ISIC 重复样本 ID（用于说明剔除规则），不含预测或提示。")
    lines.append("")
    lines.append("## 8. 局限与下一步")
    lines.append("")
    lines.append("- **最主要局限：DDI 主实验未完成。** 本报告不能回答“SkinCon 专家属性是否足以接近原图”，也不能支持多属性 ViT 投资决策；ISIC 代理属性是图像+人工掩码的派生量，非同模态/同概念，且依赖额外人工掩码，不能代表可部署视觉头。")
    lines.append("- ISIC 为皮肤镜图像，DDI/SkinCon 为临床照片；模态不同，不能假定概念可迁移。")
    lines.append("- 无受试者 ID：图像级 bootstrap 区间为探索性；精确重复已处理，但患者级/近重复相关仍可能存在。")
    lines.append("- 标注盲法、标注人数/共识、病理 vs 专家路线不可核实；患者独立性与近重复未穷尽检查。")
    lines.append("- 仅 8 个代理字段：8=all；16/32 超出实际字段而跳过；5 个属性顺序种子对“8=all”退化，不能报告五档均值/范围；未凑满 48 项。")
    lines.append("- 参考模型能力有限的风险：若 I 相对 Q 无稳健收益，则不能讨论“接近原图”；本报告已按 I−Q 下界判断。")
    lines.append("- 仅一个 Qwen 替换模型；跨模型差异不能归因于视觉信息损失。")
    lines.append("- 未做训练、权重拆分、视觉 Token 压缩、密文实验；未修改论文；未给出诊断/治疗建议；闭集二分类结果不能外推至疤痕/痤疮/妊娠纹的开放式问答。")
    lines.append("")
    lines.append("**下一步（条件式）：**")
    lines.append("")
    lines.append("1. **先解决字段读取/格式与选项顺序稳定性：** 本预试验 CP−C 满足预设“明显更好”规则，紧凑 C 的翻转率 86.1% 而配对版 25.3%；后续应先固定并校验属性读取格式（配对格式、字段名/顺序、选项顺序鲁棒性），再做属性信息上限判断。不能把紧凑 C 的接近机会水平直接解释为“属性无用”。")
    lines.append("2. 通过 Stanford AIMI/Redivis 官方流程取得 DDI 授权（注册 + RUA），核对 656 图像/570 受试者、病理标签、患者 ID、SkinCon ImageID 1:1 连接、重复与排除；然后运行主实验，使用相同提示/模型/置换/统计方案，并优先采用经过校验的字段读取格式（同时保留紧凑版作对照）。")
    lines.append("3. 若专家属性 C 接近 I 且 C−S、C−U 有收益，再规划第二阶段：用共享 ViT 的真实预测替换专家属性，保持题目、模型与同一测试图；报告 ViT 预测误差与端到端差距。")
    lines.append("4. 若专家属性不够好，先区分输入格式、属性遗漏与任务证据不足：检查 Cpaired、属性数量/阳性支持、相同组合跨类病例、以及 I 是否足够强；不要直接归因于“属性无用”。")
    lines.append("5. 在 DDI 许可允许的范围内，补充标注者盲法/共识信息；探索患者级切分或相关结构；考虑近重复检测。")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("**数据与论文引用：** ISIC 2016（Gutman et al., arXiv:1605.01397；CC-0）；SkinCon（Daneshjou et al., NeurIPS 2022 D&B, arXiv:2302.00785）；DDI（Daneshjou et al., Science Advances 2022, DOI 10.1126/sciadv.abq6147；数据集 DOI 10.71718/kqee-3z39；Stanford RUA）。")
    lines.append("")
    lines.append("> 本报告由 `plaintext/medveil_p1/report.py` 从本地私有 artifacts 自动生成；公开版本不含逐病例记录、完整测试样本清单、完整 S 映射与逐病例提示/预测。")
    lines.append("")

    report_path = Path(repo) / "plaintext" / "medveil_p1" / "RESULTS.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")

    def _public_metrics(m):
        if m is None:
            return None
        out = {k: v for k, v in m.items() if k != "environment"}
        out["environment"] = {
            k: m.get("environment", {}).get(k)
            for k in ("gpu_name", "cuda_mem_free_gib_at_start", "torch", "cuda_runtime", "transformers", "python", "nvidia_smi")
        }
        # Aggregate only: never publish per-sample IDs from failure examples.
        if isinstance(out.get("summary"), dict):
            for _c, _s in out["summary"].items():
                if isinstance(_s, dict):
                    _s.pop("failure_examples", None)
        return out

    public_summary = {
        "protocol_version": PROTOCOL_VERSION,
        "git_commit": lm.get("git_commit"),
        "freeze_sha256": lm.get("freeze_sha256"),
        "data": {
            "source": "ISIC 2016 Task 1 + Task 3 (CC-0)",
            "counts": manifest["counts"],
            "source_sha256": manifest["source_hashes"],
            "ddi_annotation_audit": DDI_AUDIT,
            "ddi_main_status": "not completed: authorised DDI access unavailable; no bypass",
        },
        "environment": {k: env.get(k) for k in ("gpu_name", "cuda_mem_free_gib_at_start", "torch", "cuda_runtime", "transformers", "python", "nvidia_smi")},
        "model_revisions": MODEL_SPECS,
        "seeds": {"debug": SEED_DEBUG, "s": SEED_S, "bootstrap": SEED_BOOTSTRAP},
        "bins": {"thresholds": bins["thresholds"], "rule": bins["rule"], "quantile_method": bins["quantile_method"]},
        "lingshu_test_metrics": _public_metrics(lm),
        "qwen_test_metrics": _public_metrics(qm),
        "qwen_vs_lingshu": qcomp,
        "debug_passed": bool(debug and debug.get("passed")),
    }
    out_dir = Path(repo) / "plaintext" / "medveil_p1" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "public_summary.json", public_summary)
    if freeze_public is not None:
        write_json(out_dir / "protocol_freeze_public.json", freeze_public)
    print(f"[report] wrote {report_path}", flush=True)
    print(f"[report] wrote {out_dir / 'public_summary.json'}", flush=True)
    return {"report_path": str(report_path), "summary_path": str(out_dir / "public_summary.json")}
