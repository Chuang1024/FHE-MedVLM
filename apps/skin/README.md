# MedVeil 疤痕随访

用浏览器直接打开 [index.html](index.html)。无需安装、登录或连接服务器。可以导入相册中的 JPEG、PNG，也可在支持的手机浏览器中拍照。分别调整两张照片的裁剪框，尽量对齐周围皮肤的参照点，再选择「滑动对比」。日期可留空。

页面仅供人工记录。导出会生成新的 224 × 224 PNG，不带原照片 EXIF。文件是明文，仍可能含有可见的识别信息，请检查裁剪范围及设备的相册同步设置。清除页面不会删除用户持有的文件。两张图可独立缩放，不能据此测量真实尺寸或判断病情变化。页面没有 AI 诊断、自动上传或 FHE 服务。

## 模型选择

目标是具备授权的手机局部照片对应一条经复核的短描述。两次记录分别生成，先在端侧对照。现有 [Perseus 图生文实验](../../experiments/perseus_vit_gpt2/README.md) 使用 12 层 ViT-B/16、197 个视觉 Token 和 12 层带交叉注意力的 GPT-2。能处理普通照片、使用相同计算图、能够可靠描述疤痕是三个独立条件。

| 候选 | 适合的研究用途 | 接入限制 |
| --- | --- | --- |
| [Sunny PAD 500M](https://huggingface.co/adipras1407/sunny-pad-smolvlm-500m-gguf) | 手机皮损照片的结构化外观记录 | 需同意访问条款。SmolVLM 与语法约束解码需要新实现。格式合规率不能说明疤痕描述准确率 |
| [DermLIP–GPT2](https://huggingface.co/moxeeeem/dermlip-gpt2-captioner) 和 [BiomedCLIP–GPT2](https://huggingface.co/maksim-i/biomedclip-gpt2-captioner) | 皮损外观描述的参考模型 | 视觉前缀加 GPT-2 Medium。上游视觉模型需另取，使用范围受限。训练提示包含诊断要求，不能直接用作本应用的描述 |
| [HIKARI Vega 8B](https://huggingface.co/E27085921/HIKARI-Vega-8B-SkinCaption-Fused) | 皮肤图生文的大模型对照 | Qwen3-VL 和当前计算图不同。尚无本项目的手机瘢痕评测 |

本次未找到能直接替换权重并已验证手机自摄疤痕的同构模型。以上候选均未接入本页面。上线前需复核权重与数据使用条件。

## 训练数据

对 [Google SCIN](https://github.com/google-research-datasets/scin) 的 [公开标签 CSV](https://storage.googleapis.com/dx-scin-public-data/dataset/scin_labels.csv) 按病例统计。5,033 个不同病例的加权候选中，Scar Condition 有 23 例，Acne 有 98 例，Skin striae 有 1 例。相应的唯一标签病例分别为 6、15、1。使用 [SCIN 数据许可](https://github.com/google-research-datasets/scin/blob/main/LICENSE)。这些计数没有区分疤痕类型，不能推断病理确诊、随访配对或图文可训练性。

在仓库根目录执行 `python -m apps.skin.count_labels /path/to/scin_labels.csv` 可复核。统计所用 CSV 的 SHA-256 为 `616ad03c24c304f5f7ef01b4116e4d3274f1c71c9b19a0e3d5620698b081a9fe`。

## 同构微调工具

[adapt.py](adapt.py) 在独立的受信任训练环境中使用明文训练对。该工具不会读取页面数据。仅可使用已获相应授权、经人工审核的训练样本。按受试者划分数据，同一人不同日期的图片必须放在同一个集合。训练文件、图片和产物放在仓库外。

准备仓库原实验转换后的本地 `nlpconnect/vit-gpt2-image-captioning` 目录，包含旧版键名的 `model.safetensors`、原配置和分词器。准备 UTF-8 CSV，列名为 `png,caption`。第一列为 CSV 所在目录下的相对文件名，第二列为经复核的可见特征短句，可以写相对颜色、轮廓和表面纹理。不要包含身份、诊断、治疗或不可见特征。最多 15 个 GPT-2 Token，另留一步生成结束符。长度超限会报错。

安装 Python 3.11+、torch、transformers、numpy、Pillow 和 safetensors。从仓库根目录执行以下命令。第一条使用合成输入，第二条仅检查，第三条才会训练。

```sh
python -m unittest apps.skin.test_adapt
python -m apps.skin.adapt --base "$BASE" --pairs "$PRIVATE/train.csv"
python -m apps.skin.adapt --base "$BASE" --pairs "$PRIVATE/train.csv" --output "$PRIVATE/skin-v1"
```

工具默认冻结视觉塔和其余语言层，更新 12 层交叉注意力及对应 LayerNorm。导出时保留原权重键名，并写入新权重指纹。此设置只是初始实验。训练结果须与同权重贪心解码的明文参考核对。原始实验的权重指纹、激活统计、多项式拟合、执行计划和准确率结果均不可直接沿用。新权重需要独立校准、生成计划、检查越界并运行真实 CKKS 路径，验证后才可接入独立客户端。
