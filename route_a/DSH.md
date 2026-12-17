# 给 dsh 的任务书 · 单卡 Lingshu-32B 路线 A

你在一台 RTX PRO 6000 Blackwell 96 GB 服务器上负责实现和实测。请直接动手，先交付可复现的密文算子结果，继续推进到图像输入、密文自回归、客户端得到文本。每次遇到阻塞，保留最小复现，完成其他可以独立推进的步骤。

## 目标和边界

- 代码库为 [Chuang1024/FHE-MedVLM](https://github.com/Chuang1024/FHE-MedVLM)。从含本文件的提交创建 `route-a/pro6000` 分支，记录基线 SHA，沿用 `route_a/`。保留其他目录和已有工作。只提交可公开的代码、测试、环境说明和汇总结果。推送该分支，不强推，不改论文。
- 唯一目标模型为 [Lingshu-32B](https://huggingface.co/lingshu-medical-mllm/Lingshu-32B)。直接走视觉塔、merger、原生 64 层语言解码器。保留全部视觉 token，不做属性瓶颈或提示词填空。
- 单云、单卡、客户端持有私钥。权重、固定问题、模板、尺寸和最大输出长度公开。图像、衍生激活、注意力、KV、输出 token 和 logits 保持加密。可把公开权重和评估材料放在 CPU 或 NVMe。若换出私有状态，只换出密文。禁止服务器持有私钥、解密后重加密、TEE、MPC、按秘密内容分支或由客户端逐词回传。
- 使用合成图和固定公开问题。禁止使用病人数据。明文参考、逐层诊断和最终在线链路分开运行。诊断程序可由客户端单独解密被测算子的终点。正式链路只在客户端解密最终结果。禁用调试密钥和明文刷新。记录实际 CKKS 参数及安全评估依据，不凭预设名声称安全位数。
- 当前仓库实现两个相互独立的密文线性算子，已在 CPU 上通过。Perseus GPU 接口、完整原生参考和端到端 FHE 均待实测。任何阶段都要标注真实密文、明文近似、参考输入回放或纯估算。

## 1 · 先拿到真机结果

记录 `nvidia-smi`、`nvcc --version`、驱动、CPU、主机内存、PCIe、NVMe 可用空间和当前任务占用。确认 Linux、计算能力 12.0、CUDA Toolkit 13.2、rustup、uv。先选择空闲卡。使用独立环境，不改系统驱动，不中断其他任务。空间预算先按 256 GB 主存、1 TB NVMe 规划，以实测为准。若资源不足，先做分片试验。

在仓库根目录按 [README](README.md) 的 GPU 段设置 `WORK`、`STORE_DIR`、`PERSEUS_DIR` 并编译指定提交。上游 [Perseus](https://github.com/gladia-research-group/perseus/tree/fdf599841c78d27ac921aef655f67bef02f6ff79) 提供 GPU CKKS 运行时。`n32_gpt2_decode` 仅作为算子测试的参数预设。用单独的终端记录 GPU 利用率和显存时间序列。以下命令在同一 shell 执行。

```bash
set -euo pipefail
umask 077
export CUDA_VISIBLE_DEVICES=0
export RUN="$WORK/runs/$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$RUN"
P="$PERSEUS_DIR/.venv/bin/python"
"$P" -m unittest -v route_a.test_route_a
bash route_a/run.sh 2>"$RUN/smoke.stderr" | tee "$RUN/smoke.log"
FULL=1 bash route_a/run.sh 2>"$RUN/full.stderr" | tee "$RUN/full.log"
```

记录两次各六条成功输出。检查 `backend=perseus`、`stage`、`mode`、`evaluated`、`full_projection`、误差、密文大小和 key bundle 大小。先定位失败的 API、旋转、level、scale 或精度问题，保留失败日志。不得放宽断言掩盖错误，禁止静默回退。若 GPU 编译受阻，可独立用 Ubuntu 22.04、Python 3.10 和 OpenFHE 交叉验证。

## 2 · 生成原生参考，复用真实视觉位置的 K 输入

查找完整官方检查点，缺失时按官方许可下载到仓库外。记录来源、不可变 revision、配置和分片校验值。分片总张量数据约 66.91 GB。另建原生参考环境，使用服务器支持的 PyTorch GPU 版本、匹配的 torchvision、Transformers 4.51.3、accelerate、Pillow 和 NumPy。先结束 GPU 密文进程，再加载原生模型。

```bash
# CKPT 为官方模型目录，REF_PY 为独立参考环境的 Python 绝对路径。
"$REF_PY" -m route_a.check --store "$STORE_DIR"
"$REF_PY" -m route_a.native --checkpoint "$CKPT" --out "$RUN/oracle"
"$P" -m route_a.demo --backend perseus --store "$STORE_DIR" \
  --stage patch --side 224 --patches 4 --channels 1280 --mode coeff16
for mode in bf16 coeff16 int8; do
  "$P" -m route_a.demo --backend perseus --store "$STORE_DIR" \
    --stage k0 --native "$RUN/oracle/k0.npz" --channels 1024 --mode "$mode"
done
```

`native.py` 对同一种子生成的 224×224 图做原生贪心生成，保存原图、输入 ID、首步全词表 logits、最多 4 个生成 ID、首个视觉位置经过输入归一化后的 K 输入及投影输出。`--native` 在客户端加密这条保存的向量，属于独立算子回放。对照 `native_bf16_error` 和 `reference_bf16_error`，分开处理 BF16 舍入、流式量化和 CKKS 误差。使用完整模型的真实处理器校验图像顺序、模板、位置 ID。再增加几张固定种子的颜色块和几何图，冻结输入、长度及明文预期。公开报告仅保留汇总值。

## 3 · 优先解决显存和搬运

1. 复现上游 `scripts/repro/vit_base.sh` 和可运行的解码基准，单独标明模型和是否使用真实前一步输出。上游 teacher forcing 时延不能当作自由生成时延。
2. 保留目前的逐行 BF16、INT8 和多项式系数 INT16 对照。现有 `coeff16` 在主机上展开为 float64 再交给 `mult_coeff_sum`。参照 [CKKStream](https://arxiv.org/abs/2612.19702)，把紧凑的带符号系数分块传入 GPU，按当前 level 生成所需 RNS、NTT 数据，用完释放。若修改 Rust/CUDA，提供对应上游提交的补丁和复现命令。
3. 给公开矩阵实现有上限的磁盘映射、主机页锁定双缓冲和 GPU 预取。先串行验证，再重叠 I/O 和计算。缓存标识应包含权重摘要、层、布局、量化尺度、环参数和 level。保留密钥、工作区、激活、KV 和引导所需空间。比较常驻、主机流式、NVMe 流式。常驻 OOM 时只报告实际可运行的同规模子矩阵对照。
4. 当前算子为对照方便而逐批返回密文。先做密文重排，把有效槽紧凑地交给下一层。正式运行不回传中间结果。优先复用 Perseus 的分块线性层和旋转复用，避免把低利用率点积照搬到整网。打开磁盘换出前，先查明常驻内存究竟来自权重、评估密钥、引导工作区还是 KV。

## 4 · 逐步打通单云密文链路

按 [模型配置](https://huggingface.co/lingshu-medical-mllm/Lingshu-32B/blob/main/config.json) 核查实际维度。每一步同时保留原生明文、与电路相同的近似明文、真实 CKKS 三套输出。先在独立的合成校准集按层和注意力头拟合非线性区间，再在留出输入上检查越界、数值误差和层级预算。

| 里程碑 | 验收 |
|---|---|
| 视觉块 | 在 224×224 下取得 256 个 1280 维 patch。分别跑一个 112 像素窗口块和一个全注意力块，验证窗口置换、二维旋转位置编码、归一化、Softmax、SiLU 和残差。 |
| 视觉塔 | 串联 32 块，全注意力索引 7/15/23/31。按官方顺序执行 2×2 merger 和恢复排列，输出 64 个 5120 维密文视觉 token。 |
| 解码块 | 在原模板的图像位置接入上述 token。跑通第 0 层 prefill 和一次带 KV 的 decode。核对 40 Q 头、8 KV 头、头维 128、QKV 偏置、mRoPE [16,24,24]、RMSNorm、27648 维门控 MLP。填充通道不计入归一化。 |
| 首词 | 接完 64 层、最终归一化和独立 LM head，得到全部 152064 个密文分数。客户端单次解密验算首词，报告 top-1、top-5、logits 误差和前两名间距。只算部分候选时单列为子实验。 |
| 生成 | 对全词表执行密文选择和公开 embedding 的密文查表，复用加密 KV。先连续 4 步，再 8 步。固定轮数，EOS 后在客户端截断。比对完整序列、首次分歧及固定前缀下的逐步一致率。只有前一步加密输出真正驱动下一步才算闭环。 |

可用更小图像或更短序列定位问题，保留 224×224 标准组。不能把一层耗时乘层数当成实测，也不能把 CPU/NVMe 换出视为整网可运行的保证。

## 5 · 交付

- 每个可行配置做预热和至少 3 次重复，报告每次及中位数，单次超长实验单列。记录冷启动、密钥生成与传输、离线编码、在线视觉、prefill、首词、逐词、总时延、GPU 峰值、主机 RSS、磁盘和 PCIe 字节、引导次数、通信字节及各项误差。注明测量范围，未测项写明原因。
- 仓库提交一条可复现命令、自动化测试、环境锁定信息和 `route_a/RESULTS.md`。开头先回答单卡走到了哪一层、最大瓶颈、流式策略节省了多少实际显存和付出了多少时间。按证据区分准确性、算力可行性和医学效果。
- 所有密钥、权重、逐样本文件、私有路径、凭据及日志留在仓库外。提交前逐项审阅暂存区。最后给出分支、提交 SHA、通过和失败的命令、最早失败的算子及下一条可执行命令。不要把未完成的阶段写成已完成。
