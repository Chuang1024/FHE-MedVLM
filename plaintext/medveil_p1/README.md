# MedVeil P1 — 单卡明文对照实验（ISIC 2016 公开预试验）

**状态：DDI 主实验未完成。** 本模块实现并运行了任务书第 7 节的公开预试验：在 ISIC 2016 Task 1 图像/掩码与 Task 3 良性/恶性标签上，比较同一冻结 Lingshu-7B 在 Q、I、C、S、U 与 Cpaired 条件下的表现，并在释放 Lingshu 后用 Qwen2.5-7B-Instruct 做一次纯文本模型替换复核。

- 主实验（DDI / SkinCon 专家属性）需要 Stanford AIMI / Redivis 授权；本环境没有 DDI 图像、病理标签、元数据或受试者 ID，**未访问、未绕过、未用镜像替代**。因此“专家属性是否足以接近原图”仍未验证；本模块结果只检验流程与**掩码派生代理属性**，不替代主实验。
- 本模块不训练模型、不拆权重、不压缩视觉 Token、不做密文实验、不改论文。
- 这是离线方法学研究，不构成诊断/治疗建议；闭集二分类结果不能外推到疤痕、痤疮、妊娠纹等开放式问答。

完整结果与结论见 [`RESULTS.md`](RESULTS.md)（由 `report.py` 自动生成；聚合结果，无逐病例数据）。数据审计摘要（DDI 标注/访问、ISIC 匹配/重复/标注来源）见 [`DATA_AUDIT.md`](DATA_AUDIT.md)。

## 目录

| 文件 | 作用 |
|---|---|
| `config.py` | 提示词、字段顺序、种子、模型修订、数据不变量 |
| `isic.py` | 官方数据校验/解压、无表头标签解析、ID 匹配、审计、重复隔离、冻结样本选择 |
| `features.py` | 8 个代理属性的冻结公式、空掩码/缺失处理、训练集三分位分箱 |
| `prompts.py` | Q/I/C/S/U/Cpaired 提示渲染；合成示例生成；静态泄漏检查 |
| `scoring.py` | BF16 模型加载、官方 chat template、A/B 边界核验、视觉塔计数、logit 评分、输入哈希 |
| `evaluate.py` | 逐调用条件运行（batch size 1）、失败重试、Q/U 复用、S 重排派生 |
| `stats.py` | BA/AUROC/敏感度/特异度/混淆矩阵、配对图像级 bootstrap、模式歧义、预设判据 |
| `protocol.py` | 固定种子无固定点置换、JSONL/哈希工具 |
| `run.py` | 分阶段/一键编排（prepare → debug → freeze → test → qwen → report） |
| `selfcheck.py` | 离线单元/契约测试（无需 GPU 或权重） |
| `report.py` | 生成公开 `RESULTS.md` 与 `results/public_summary.json` |
| `run_all.sh` | 单条启动命令 |
| `examples/synthetic/` | 不含真实病例的合成渲染示例（**不送入模型**） |
| `requirements.txt` | 独立推理环境依赖（勿与 OpenFHE 环境混用） |

## 环境

实测服务器：单卡 NVIDIA RTX PRO 6000 Blackwell Workstation Edition（97,887 MiB 总显存；启动时空闲约 97,249 MiB），驱动 595.104.02，128 CPU，944 GiB RAM。

- Python 3.12.3
- PyTorch 2.8.0+cu128（CUDA 12.8）
- Transformers 4.51.3、Accelerate 1.9.0、huggingface_hub 0.34.4、safetensors 0.8.0
- scikit-image 0.25.2、NumPy 2.3.2、Pillow 11.3.0

```bash
python -m venv --system-site-packages /root/autodl-tmp/medveil_p1/venv
/root/autodl-tmp/medveil_p1/venv/bin/pip install -r plaintext/medveil_p1/requirements.txt
```

`requirements.txt` 中 `torch` 版本需与服务器 CUDA 匹配；若环境已装同版本可跳过。Lingshu 的官方 processor 会提示 slow image processor（`use_fast` 未设置），按官方默认使用。

## 数据

在仓库外准备一个目录（下称 `$ISIC_DIR`），放入官方 2016 文件（保持原文件名）：

```text
ISBI2016_ISIC_Part1_Training_Data.zip
ISBI2016_ISIC_Part1_Training_GroundTruth.zip
ISBI2016_ISIC_Part1_Test_Data.zip
ISBI2016_ISIC_Part1_Test_GroundTruth.zip
ISBI2016_ISIC_Part3_Training_GroundTruth.csv
ISBI2016_ISIC_Part3_Test_GroundTruth.csv
```

来源：[ISIC Challenge 2016 data](https://challenge.isic-archive.com/data/)（CC-0）。`prepare` 会校验六个文件的 SHA-256（见 `config.ISIC_SOURCE_SHA256`），并自动解压到 `$ISIC_DIR/extracted/`。ISIC 数据不提交到仓库。

- Task 3 CSV **无表头**；测试标签为 `0.0/1.0`，映射 `0.0→良性`、`1.0→恶性`。`isic.parse_labels` 会断言 900/379 与 727/173、304/75，避免把首行当表头。
- 重复审计：3 张测试图像字节级重复训练图像、1 张测试掩码字节级重复训练掩码；按标签无关的 SHA-256 规则从所有条件中剔除，主测试集 n = 375（302 良性 / 73 恶性）。训练集内 1 对重复图像（同图不同掩码）仅用于分箱。
- ISIC 2016 不发布受试者/患者 ID；所有区间均为**图像级探索性区间**，不声称受试者独立。
- 按任务书 §7：官方 Training 用于 16 样本流程调试与分箱，官方 Test 仅在冻结后评估；未对官方 Test 另做 10% 留出。调试样本为 Training 中 8 良性/8 恶性分层（种子 20261215）。

## 模型

- **Lingshu-7B**：`lingshu-medical-mllm/Lingshu-7B`。ModelScope 修订 `ca43209a43c6ea536a67229381c1c67e1674ebc4`（对应 HF `b98aecd41dfd9d7545a6b8e2f4743ae8471bd7a9`），MIT，BF16。
- **Qwen2.5-7B-Instruct**：`Qwen/Qwen2.5-7B-Instruct`。ModelScope 修订 `16c174980d8a1492910551634b4969e69cdc2444`（对应 HF `a09a35458c702b33eeacc393d103063234e8bc28`），Apache-2.0，BF16。

权重不提交；用官方 ModelScope/Hugging Face 镜像下载到 `$LINGSHU_DIR`、`$QWEN_DIR`。本实验实际使用 ModelScope 镜像（固定 revision）逐文件下载；核心权重文件清单：

```bash
# Lingshu-7B: config.json generation_config.json preprocessor_config.json
#   model.safetensors.index.json tokenizer.json tokenizer_config.json vocab.json
#   merges.txt added_tokens.json special_tokens_map.json chat_template.json
#   model-0000{1..4}-of-00004.safetensors
# Qwen2.5-7B-Instruct: config.json generation_config.json
#   model.safetensors.index.json tokenizer.json tokenizer_config.json vocab.json
#   merges.txt LICENSE model-0000{1..4}-of-00004.safetensors
BASE=https://www.modelscope.cn/models
LINGSHU_REV=ca43209a43c6ea536a67229381c1c67e1674ebc4
QWEN_REV=16c174980d8a1492910551634b4969e69cdc2444
# For each listed file f:
# curl -L --fail -C - -o "$DEST/$f" "$BASE/<owner>/<repo>/resolve/$REV/$f"
```

下载后建议用 `sha256sum` 记录逐文件哈希；`run` 的冻结/汇总会记录 tokenizer 与 chat template 哈希、模型 revision、dtype 和运行环境。

本模块加载时使用 `local_files_only=True`；不会访问外部推理服务。记录模型修订、tokenizer/chat template 哈希、dtype、eval 模式、无采样。

## 一键运行

```bash
cd /path/to/FHE-MedVLM
P1_ROOT=/root/autodl-tmp/medveil_p1 \
ISIC_DIR=$P1_ROOT/data/isic16 \
LINGSHU_DIR=$P1_ROOT/models/Lingshu-7B \
QWEN_DIR=$P1_ROOT/models/Qwen2.5-7B-Instruct \
ARTIFACTS_DIR=$P1_ROOT/artifacts \
PYTHON=$P1_ROOT/venv/bin/python \
bash plaintext/medveil_p1/run_all.sh
```

脚本先跑 `selfcheck`，再以**独立进程**依次执行 prepare → 16 样本 debug → freeze → 冻结后的测试集 → Qwen 复核 → 报告（这样 test 进程退出后 Lingshu 的显存/CUDA 上下文完全释放，再加载 Qwen）。**不要在冻结后、测试/复核前手工改协议代码或调参**；`test` 与 `qwen` 阶段会校验冻结文件与代码哈希，代码/HEAD 变化会拒绝运行。

分阶段（开发/审计用）：

```bash
PY=$P1_ROOT/venv/bin/python
$PY -m plaintext.medveil_p1.selfcheck --data $ISIC_DIR
$PY -m plaintext.medveil_p1.run prepare --data $ISIC_DIR --artifacts $ARTIFACTS_DIR
$PY -m plaintext.medveil_p1.run debug   --data $ISIC_DIR --lingshu $LINGSHU_DIR --artifacts $ARTIFACTS_DIR
$PY -m plaintext.medveil_p1.run freeze  --data $ISIC_DIR --artifacts $ARTIFACTS_DIR
$PY -m plaintext.medveil_p1.run test    --data $ISIC_DIR --lingshu $LINGSHU_DIR --artifacts $ARTIFACTS_DIR
$PY -m plaintext.medveil_p1.run qwen    --data $ISIC_DIR --qwen $QWEN_DIR --artifacts $ARTIFACTS_DIR
$PY -m plaintext.medveil_p1.run report  --data $ISIC_DIR --artifacts $ARTIFACTS_DIR
```

## 冻结协议（摘要）

- 条件：Q（仅问题/选项）、I（原图+问题）、C（8 字段紧凑序列）、S（无固定点置换的他人属性行）、U（同字段名/顺序，全 `?`）、Cpaired（`字段名=值`）。
- 两排列：A=良性/B=恶性，以及交换；读取 A/B 边界 next-token logits；每排列算“恶性候选 − 良性候选”，两次平均；正值判恶性，**精确平分判良性**；报告翻转率/平分数。未用参考标签决定解码。
- 种子：debug 选择 20261215；S 置换 20261216；bootstrap 20261217（10000 次）；属性顺序 11/23/37/53/71（本预试验仅 8 字段，8=all，16/32 跳过，顺序种子退化，不伪造五档）。
- 5 pp 工程容忍值与第 6 节判据在测试前冻结。
- S 由 C 按冻结置换重排（`S_i = C[source(i)]`），调试集上用直接 S 验证；Q/U 因提示与样本无关而复用。
- 失败仅做技术性重试（最多 2 次）；不按预测结果重试；失败/缺失与完整配对数如实报告。

## 检查与测试

- `selfcheck`：标签无表头解析、提示黄金串、U 全未知、Cpaired、特征公式/空掩码/全掩码、三分位边界、指标/AUROC/平局、配对 bootstrap 与单类别重抽、S 方向、Q/U 常量、决策规则、标签不变性（静态）。
- `debug`（真实模型，16 个训练样本）：I>0 与 Q/C/S/U/CP 视觉塔 0 次；文本无图像 Token/pixel values；官方模板 A/B 边界（文本与图像上下文）；S 派生与直接 S 一致性；Q/U 身份/复用；标签翻转提示/输入哈希不变；合成示例不进入模型；输出 `artifacts/runs/debug_checks.json`。
- `test`：再次校验冻结/代码/模板/边界；断言统一样本、S 校验、Q/U 身份、标签不变性；输出逐样本记录与聚合指标。
- `qwen`：释放 Lingshu 后加载 Qwen；仅 Q/C/S/U/Cpaired；S 映射一致；输出模型替换差值（不归因于视觉损失）。

## 输出与公开/私有边界

私有（运行环境 `artifacts/`，不提交）：

- `data/`：数据审计、逐样本特征/编码、分箱、测试 ID、S 映射
- `runs/`：逐调用/逐样本记录、提示/输入哈希、失败日志、计时/显存、完整冻结文件、逐条件指标
- `logs/`：运行日志

公开（仓库）：

- 代码、`examples/synthetic/`（合成，不含真实病例）、`RESULTS.md`、`DATA_AUDIT.md`、`results/public_summary.json`、`results/protocol_freeze_public.json`
- 不含：原图、原始标注、逐病例提示/预测、完整测试样本清单/S 映射、权重、访问凭证。数据审计摘要为说明重复/隔离规则保留了少量公开 ISIC 重复样本 ID（及 2 个用于说明表头解析的公开单 ID 示例），不含标签、预测或提示。

## 已知限制

- DDI 主实验未完成；ISIC 代理属性是图像+人工掩码的派生量，不是 SkinCon 专家属性，也不能代表可部署视觉头。
- ISIC 为皮肤镜，DDI/SkinCon 为临床照片；模态不同。
- 无受试者 ID；区间为图像级探索性；精确重复已处理，但患者级/近重复相关未穷尽。
- 标注盲法、标注人数/共识、病理 vs 专家一致路线不可核实；患者独立性未验证。
- 仅 8 个代理字段；16/32 档不适用；不凑满 48 项。
- 参考模型若自身很弱，不能据此讨论“属性接近原图”；报告按 I−Q 下界判断。
- 仅一个 Qwen 替换模型；跨模型差异不是视觉信息损失。
- 未训练、未拆权重、未压缩视觉 Token、未做密文实验；无临床建议；不外推到开放式疤痕/痤疮/妊娠纹问答。

## 引用

- Gutman et al., *Skin Lesion Analysis toward Melanoma Detection: A Challenge at ISBI 2016*, arXiv:1605.01397. ISIC 2016 data: CC-0.
- Daneshjou et al., *SkinCon: A skin disease dataset densely annotated by domain experts for fine-grained model debugging and analysis*, NeurIPS 2022 Datasets & Benchmarks, arXiv:2302.00785.
- Daneshjou et al., *Disparities in Dermatology AI Performance on a Diverse, Curated Clinical Image Set*, Science Advances 2022, DOI 10.1126/sciadv.abq6147. DDI dataset DOI 10.71718/kqee-3z39; Stanford RUA.
