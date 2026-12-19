# MedVeil-I2T 最终实验报告（ViT-GPT-2 on Perseus）

冻结权重：`nlpconnect/vit-gpt2-image-captioning` @ `dc68f91c06a1ba6f15268e5b9c13ae7a7c514084`；
Perseus `fdf599841c78d27ac921aef655f67bef02f6ff79`（未改上游）；单卡 RTX PRO 6000 Blackwell 96 GB。
配置/哈希、逐阶段数字和复现命令见 `RESULTS.md`、`docs/CALIBRATION.md`、`docs/SERVING.md`、
`results/*.json`。本报告开头按任务书要求直接回答 20 个问题。

## 一、20 个问题的回答

1. **是否实现了从加密图片到密文文字的完整 FHE 推理？**
   **是。** 客户端只加密图片行与 BOS；evaluator（无图、无私钥、无中间解密）完成 12 层 ViT、
   12 层 cross-attention GPT-2、Final LN、全部 50257 logits、密文 CutMax 与密文 embedding
   feedback，固定 16 步自回归；客户端仅在收到最终帧后解密。真实 CKKS 双进程运行在测试狗
   （16/16 token 与 FP64 一致）、测试猫（16/16）、校准飞机（1/1，1-token 独立运行）和
   零视觉消融（16/16）上均 PASS。

2. **是否使用了真实 ViT-GPT-2 预训练权重？** **是。** 权重 sha256 `2605a69b…a91553e6`，
   safetensors `def53b3b…b6ea8`，302,959,128 参数，tied LM head；未微调、未重训；无硬编码描述。
3. **是否实现了完整 12 层 ViT？** **是。** 12 个 block + patch embed + 12 层位置/CLS + final LN；
   真实 CKKS 13 个 stage（12 blocks + xkv），1,806 bootstraps；块输出 rel_l2 5.89e-4–1.19e-3。
4. **是否实现了 197 个视觉 Token 的密文传递？** **是。** 197 个真实 key，行补齐到 256（两个
   128-token page），4 个 chunk pair；final LN 后 24 个 K/V 投影输出块写入 12 个
   `ComplexKVCache`：每层 4 K + 32 V = 36 个密文状态，共 **432** 个；真实 xkv K rel_l2
   1.222e-3、V 9.723e-4（2,420,736 个真实 key slot）。
5. **是否实现了密文 Cross Attention？** **是。** K/V 投影、cache 填充、decoder 每层
   cross-attention 与输出投影全部在密文上完成；432 个密文 cache 经 handoff 以 limbs 形式交给
   decoder。
6. **是否实现了完整 12 层 GPT-2？** **是。** 每层 self-attention + cross-attention + MLP
   （gelu_new）+ 2 个 LayerNorm + final LN + tied LM head；真实 CKKS 16 步。
7. **是否计算了全部 50257 个词表 Logits？** **是。** 每一步都解密到 50257 维；客户端逐 step
   校验 `all_logits_50257=True`，无截断、无候选集。
8. **是否实现了连续 16 步密文自回归生成？** **是。** 16 步均在真实 CKKS 上运行；EOS（pos 13）
   保留在密文输出中，14–15 步继续执行，无服务端 EOS 提前停止；客户端最后按 EOS 截断文本。
   密文 CutMax 输出 z 与密文反馈 embedding 自动驱动下一步。
9. **服务端是否持有私钥？** **否。** evaluator 进程全程 `has_secret=False`、
   `fhe_has_secret_key=False`；对 ciphertext 的解密探针返回 “refused: session holds no
   secret”。唯一私钥在 client 进程（缓存于 0600 私有文件）。**注意**：client/evaluator 在
   同一台机器、同一 OS 用户下运行，仅为**功能隔离**，不等同于生产级进程/权限/侧信道隔离。
10. **中途是否发生解密？** **否。** 两次正式 E2E 的 evaluator 没有任何解密；客户端仅在收到
    全部输出帧后解密。单进程 encoder `--check`、fake 校验和近似明文参考是单独标记的调试/
    参考运行，不属于正式生成路径。生成过程中的 feedback 是密文 CutMax 嵌入，无明文刷新。
11. **密文输出和原生明文输出的一致程度如何？**
    - 测试狗 16 步：tokens **16/16 与 FP64/HF 完全一致**，文本一致；两次独立 16 步加密运行
      token/文本完全一致（逐 step KL 略有差异，接近并列处 z_mass 0.502–0.942，argmax 均正确）；
      同图另有两次 1-token 独立加密，均给出 token 64（KL 1.83e-5 / 1.77e-5，rel_l2
      6.99e-4 / 7.77e-4）。
    - 测试猫 16 步：**16/16 一致**，文本一致；EOS pos 9 后继续生成，仍全部正确。
    - 校准飞机 1-token：**1/1 一致**（token 64，KL 4.68e-5，rel_l2 1.32e-3）；同图共执行
      3 次独立加密（其中 1 次客户端 harness 早停，2 次完整输出均为 token 64）。
    - 零视觉消融（真实 CKKS）16 步：与零行 FP64 参考 **16/16 一致**。
    - Logits：16 步狗 KL 1.6e-10–0.037、rel_l2 2.2e-4–0.123；猫 KL 1.3e-11–9.5e-3、
      rel_l2 5.7e-4–0.410；飞机 1-token KL 4.68e-5、rel_l2 1.32e-3；全部 50257 维逐步对比。
      接近并列的步骤（z_mass 下探到 0.50）出现较大 rel_l2，但 CutMax 与 logits argmax 始终
      等于 FP64，最终 token 不变。
    - 参考路径：HF vs FP64 48/48 一致；多项式近似路径 8 val + 8 test 全部 16/16 一致。
12. **单张 GPU 是否足够？** **是。** 全程单卡 96 GB，无多卡/offload；峰值约 **79.4 GB**，
    decoder setup 后剩余 17.46 GB。编码器阶段约 60.95 GB。
13. **实际峰值显存是多少？** 约 **79.4 GB**（16-token decoder 阶段；nvidia-smi 观测/会话报告
    78,803 MB + context）；编码器 60.95 GB。无 OOM。
14. **实际峰值 CPU 内存是多少？** 采样峰值：evaluator RSS **27.6 GB**、client RSS **5.1 GB**、
    cgroup 内存峰值 **51.8 GiB**（含 tmpfs/页缓存）；主机 used 约 59 GiB（总量 1 TB，cgroup
    限额 120 GiB）。无 OOM。xkv limbs 在 host 中 4.85 GiB。
15. **实际峰值磁盘占用是多少？** 工作盘 50 GB 使用 **27 GB**、根盘 30 GB 使用 12 GB、
    `/dev/shm` 峰值 **8.1 GiB**（客户端 key bundle 暂存）；合计高水位约 **47 GB**（含根盘/
    tmpfs；工作盘本身 27/50 GB）。权重 2.0 GB、Perseus 1.7 GB、graphs/plans 438 MB、runs 17 GB。
16. **一张图片生成首 Token 需要多长时间？**
    - 纯计算（keys/plans 已加载后）：图片加密 0.08 s + 编码器 **28.5 s** + limbs 导出 12.3 s +
      decoder 导入 13.7 s + 首步 server **6.45 s** ≈ **61 s**。
    - 1-token 完整双进程 E2E（含两次 keygen、两次 compile、bundle 上传、session 加载）：
      **395 s**（evaluator 389 s）。
    - 首步 server 时间分解：fwd 6.27 s + argmax 0.18 s（解码器 setup 后）。
17. **后续每个 Token 需要多长时间？** server 中位 **2.51 s/token**（fwd 2.33 + argmax 0.14 +
    feedback 0.05）；16 步里 15 个后续 token 的 fwd 中位 2.33 s。第 2–16 步 server 累计
    44.39 − 6.45 = 37.94 s。
18. **完整生成 16 个 Token 需要多长时间？**
    - 解码 server 计算：**44.39 s**（累计，导入后；fwd 合计 41.43 s）；
    - client 往返 44.45 s；完整 16-token 双进程 E2E wall **449 s**（evaluator 437 s，含两次
      keygen/compile/setup + encoder + 16 步）。
    - 4 token 累计 server 14.17 s；8 token 24.22 s。
19. **当前最大的性能瓶颈是什么？**
    - 一次性开销占主导：两次 keygen + 8.0/8.4 GiB bundle 传输/加载（enc 112 s、dec 66 s）、
      encoder/decoder 编译（65 s + 17 s）、capture/planner/compile 离线约 20 分钟。E2E 449 s
      中约 300 s 是 setup，真正 16 步解码只有 44 s。
    - 稳态瓶颈：每 token 12 层 GPT-2 + 432 个 cross cache + 每 token 约 229 次 bootstrap 的
      fwd 2.33 s；编码器 28.5 s/图；GPU 峰值 79 GB 受 432 个 cache 状态与 replay slab 限制；
      encoder plan 1,806 bootstraps。
    - 可优化：缓存 key bundle/编译产物、合并多图 encoder batch、减少 planner safety/rd、
      用更紧凑的 cross cache 布局、把 client keygen 与 GPU setup 并行。
20. **哪些工作可以迁移到未来的 Lingshu-32B 实验？**
    - 双进程 client/evaluator 协议与“服务端无私钥/无图/无中间解密”的接口边界；
    - Perseus 的 fake capture → magnitude fill → plan → compile → real CKKS 的工程流水线，
      以及 per-site 校准（norm/softmax/GELU/CutMax）与越界审计方法；
    - CutMax + 密文 embedding feedback 的 16 步自回归方案、EOS 保留/客户端截断策略；
    - 阶段数值对照、OOM/资源采样、sanitized result 流程。
    - **不能直接迁移**：Lingshu-32B 的 RMSNorm/SwiGLU/2D RoPE/32B 规模需要新的规划与内存
      方案；本实验的 ViT-GPT-2 权重映射、跨注意力 cache 布局与 79 GB 峰值不可照搬。

## 二、阶段表（真实 CKKS）

“计入”表示该阶段在真实 CKKS 中执行但未单独解密/计时（服务端按设计不暴露中间明文）。
峰值显存：encoder 60.95 GB，decoder 79.4 GB。详见 `RESULTS.md §5`。

| 阶段 | 是否完成 | 真实CKKS | 耗时 | 峰值显存 | 数值误差 |
|---|---|---|---|---|---|
| Patch Embedding | 是 | 是（编码器内） | 计入 28.45 s | 60.95 GB | FP64-vs-HF rel_l2 7.05e-7；真实 CKKS 未单独解密 |
| ViT Block 0 | 是 | 是 | 计入 28.45 s | 60.95 GB | rel_l2 5.89e-4, max_abs 4.38e-3 |
| 完整 ViT | 是 | 是 | 28.45 s | 60.95 GB | blocks 5.89e-4–1.19e-3；xkv K 1.22e-3 / V 9.72e-4 |
| Cross KV Projection | 是 | 是 (xkv stage) | 计入 28.45 s | 60.95 GB | K rel_l2 1.222e-3；V 9.723e-4；432 states |
| Encoder-Decoder Handoff | 是 | 是 | export 12.3 s + import 13.7 s | 60.95→79.4 GB | 4.85 GiB limbs，xkv_metas 一致 |
| Decoder Block 0 | 是 | 是（整步内） | 计入每 token | 79.4 GB | 未单独解密；整步 logits/token 覆盖 |
| 完整 GPT-2 | 是 | 是 | fwd 中位 2.33 s/token（首步 6.27 s） | 79.4 GB | 每步 50257 logits 对比 |
| LM Head | 是 | 是 | 计入 fwd | 79.4 GB | 全部 50257 logits；KL 1.6e-10–0.037 |
| 密文 Argmax | 是 | 是 | argmax 中位 0.14 s | 79.4 GB | CutMax==logits argmax 16/16；z_mass 0.506–1.001 |
| 4 Token 生成 | 是 | 是 | server 累计 14.17 s | 79.4 GB | 前 4 token 一致 |
| 8 Token 生成 | 是 | 是 | server 累计 24.22 s | 79.4 GB | 前 8 token 一致 |
| 16 Token 生成 | 是 | 是 | server 累计 44.39 s；E2E 449 s | 79.4 GB | 16/16 token 一致，文本一致，无分歧 |

## 三、实际生成文本对照

| 测试图片编号 | 原生明文输出 | CKKS 输出 | Token 一致率 | 首次分歧位置 |
|---|---|---|---|---|
| calibration `coco_airplane_000000005477` | “a large jetliner sitting on top of an airport tarmac” (16 tokens) | “a” (1-token run) | 1/1 | 无（仅首 token） |
| test `coco_dog_000000052891` | “a dog is playing with a frisbee on the beach ” | **完全相同**（两次独立加密） | **16/16** | 无 |
| test `coco_cat_000000051008` | “a cat is sitting on a laptop computer ” | **完全相同** | **16/16** | 无 |
| test dog 零视觉消融 | 零行 FP64：“a small white bird is flying through the air ” | **完全相同**（真实 CKKS） | **16/16** | 无 |

消融（`results/ablations.md`，明文近似）：正常狗/猫输出如上；零视觉变为 “a small white bird…”；
把狗的 cross cache 换成猫的（第 6–11 层或全部层）输出变为猫的描述；重复运行完全一致。真实
CKKS 侧完成了多图、零视觉、同图多重加密；**真实 CKKS 的 cross-cache 错配替换未执行**（evaluator
在阶段结束即丢弃 cache；错配实验在明文近似路径完成并明确标注）。

## 四、四路径验证摘要

- A（HF 原生）：48/48 图参考；16 步固定贪心；与 FP64 48/48 一致。
- B（FP64 数学参考）：encoder LN rel_l2 3.5e-6/最差 6.1e-5；cross K/V 6.4e-5；logits mean
  5.4e-7；48/48 greedy 一致。
- C（同近似多项式明文）：8 val + 8 test 共 16 图，16/16 token 序列一致；logits mean 0.0182%、
  最差单步 0.315%；CutMax 256/256；OOB 0/366,617,680。
- D（真实 CKKS）：见上；测试狗/猫/零视觉 16 步与飞机 1 步均 PASS；全部 evaluator/client
  contract 检查通过。

## 五、限制与尚未解决的问题

1. 真实 CKKS 只跑了 2 张 test 图（狗、猫）+ 1 张校准图（飞机，1-token）+ 狗零视觉；未跑完
   test 集 8 张（每轮约 7.5 分钟独占 GPU），也未跑 16-token 的飞机图。
2. 真实 CKKS 的**图片错配**（视觉 cache 换成另一张图）未做端到端替换；只有明文近似消融。
3. 真实 CKKS 的 decoder block 0/5/11、final LN、LM head 中间激活未单独解密；只按设计验证了
   每步 50257 logits、CutMax 和最终 token；各层数值由 fake/approx 路径与整体 logits 覆盖。
4. 真实每 block 耗时未单独打点；阶段表对 encoder 用总耗时，对 decoder 用每 token 总耗时。
5. 校准范围裁剪：encoder GELU h.6（9.0e-4）与 decoder GELU h.3（9.3e-5）为 cap 内最佳努力；
   xattn 有 1 个验证行落在种子带外（误差 ≤4.7e-4）；验证集 0 越界，但测试图若超出 clip 范围会
   外推。softmax/GELU 的 clip 由 32 张校准图决定。
6. 规划器为提速跳过了 `rd` 重规划并关闭 `PLAN_RAISE_SEARCH`；计划可用但非最优 bootstrap 数。
7. E2E 的隔离仅为同机同用户的功能隔离；未做进程沙箱/侧信道/生产级密钥管理。
8. key bundle 未缓存、编译产物每次重编；E2E 449 s 中大部分是 setup（见 Q19）。
9. 单卡 79.4 GB 峰值距离 96 GB 仅约 17 GB 余量；换更长序列/更大 batch 需重新规划。

## 六、最终交付信息

- GitHub 分支：`experiment/perseus-vit-gpt2`
- 最终代码/结果提交 SHA：`4d60c6d49e9c24303449700660e27288ce8498c6`（已推送到
  `origin/experiment/perseus-vit-gpt2`；本报告元数据更新提交紧随其后，最终 HEAD 以
  `git rev-parse HEAD` 为准）
- 实际通过测试：**62 passed, 2 skipped**（CPU suites：reference 10 + calibration 17 + encoder 6
  + decoder 18 = 51；serving 非 e2e 11 通过，2 个真实 e2e 测试按设计 gated；6 subtests 通过）。
  另有 7 次真实 CKKS 双进程 E2E 全部 PASS（见下）。
- 实际运行图片：参考路径 48 张（32 calib/8 val/8 test，另 32 张校准统计）；**真实 CKKS E2E**：
  3 张不同图片（校准飞机、test 狗、test 猫）+ 狗零视觉 + 狗同图重复，共 **7 次真实双进程运行**
  （含 `run.sh` 入口验证 1 次）。
- 复现命令（真实执行通过；测试狗 16 token）：
  ```bash
  cd $WORK/FHE-MedVLM
  RUN_DIR=$WORK/runs/serving/repro_16tok TOKENS=16 \
    IMAGE=$WORK/datasets/vitgpt2/test/coco_dog_000000052891.jpg THREADS=32 \
    CLIENT_WORK_DIR=/dev/shm/vitgpt2_client_repro_16tok \
    bash experiments/perseus_vit_gpt2/scripts/run_e2e.sh
  ```
  入口 `run.sh` 的加密路径也已真实验证（1-token 狗，RUN_DIR
  `$WORK/runs/serving/20261219_064853_t1`，evaluator/client 全 PASS）：
  ```bash
  bash experiments/perseus_vit_gpt2/run.sh \
      --image $WORK/datasets/vitgpt2/test/coco_dog_000000052891.jpg \
      --max-new-tokens 16 --backend perseus --encrypted
  ```
- 结果保存路径：`$WORK/runs/serving/{e2e_1tok_055848,e2e_16tok_060711,e2e_16tok_cat_061636,e2e_16tok_zerovision_062509,e2e_16tok_dog_repeat_063253,e2e_1tok_dog_064138,20261219_064853_t1}`；
  脱敏结果在 `experiments/perseus_vit_gpt2/results/serving_e2e.*`、`ablations.*`、`approx_reference.*`、
  `calibration_stats.json`、`encoder_results.*`、`native_ref_summary.*`；报告在 `REPORT.md`、`RESULTS.md`。
- 下一条可直接继续执行的命令（16 步狗复现，GPU 空闲时）：
  ```bash
  cd $WORK/FHE-MedVLM
  bash experiments/perseus_vit_gpt2/run.sh --image $WORK/datasets/vitgpt2/test/coco_dog_000000052891.jpg \
      --max-new-tokens 16 --backend perseus --encrypted
  ```
