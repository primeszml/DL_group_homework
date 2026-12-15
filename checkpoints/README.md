# `checkpoints/` 目录说明（轻量 n-gram 已入库，深度权重双通道公开托管）

本目录用于存放项目全部三套已训练模型权重：`n-gram + 逻辑回归`、`DistilBERT`（含温度缩放校准）以及 `Qwen2.5-VL-3B` LoRA 适配器。

---

## 一、 权重清单与托管方式

为保持 Git 仓库轻量整洁同时支持免登录一键复现，轻量级端侧模型直接入库，大体积神经网络权重通过 **GitHub Releases** 与 **Hugging Face Model Hub** 双通道公开托管：

| 目录 | 是否入 Git | 体积 | 对应测试集核心表现 (n = 884) | 获取通道 |
| :--- | :---: | :---: | :--- | :--- |
| `checkpoints/ngram/` | **是（已入库）** | ~1.1 MB | 原始文本 F1 **95.01%** · 召回 95.97% · 误报 2.36% | 随仓库克隆即得（`ngram_model.pt` + `ngram_meta.json`） |
| `checkpoints/distilbert/` | 否（外置托管） | ~236 MB | 原始文本 F1 **94.87%** · 校准误差 0.0160 · 误报 1.26%（`T=1.4072`, `thr=0.8436`） | Release `distilbert_checkpoint.zip` / HF Hub |
| `checkpoints/vlm_lora/` | 否（外置托管） | ~135 MB | **V2 精简短语最优第 2 轮**（线上同款）：截图 F1 **94.09%** · 召回 93.15% · 误报 **1.89%** | Release `vlm_lora_best_epoch2.zip` / HF Hub |

> **关于 V1 vs V2 两个 LoRA 版本的说明**：
> - 当前公开托管并部署至 Hugging Face Space 的默认权重为 **V2 精简短语 3 轮微调最优第 2 轮**（原生输出 2～4 条原图高危短语、误报率降低 33% 至 1.89%、验证推理提速约 3×）。
> - 前期 **V1 整句引用 5 轮消融对照版**（最优第 2 轮，测试集 F1 95.28%、召回 97.58%、误报 2.83%）的完整验证集曲线保存在 [`results/metrics/epoch_ablation.json`](../results/metrics/epoch_ablation.json)，对应权重归档于项目组 Google Drive 备份目录 `checkpoints/vlm_lora_v1_fullquote_backup`。

---

## 二、 两种一键免登录下载方式

### 方式一：通过 GitHub Release `v1.0-artifacts` 自动拉取并解压（推荐）
在仓库根目录直接运行（同步拉取 `distilbert/`、`vlm_lora/` 以及 884 张统一测试截图）：
```bash
python -m src.utils.download_release_artifacts
```
对应公开 Release 页面：[primeszml/DL_group_homework/releases/tag/v1.0-artifacts](https://github.com/primeszml/DL_group_homework/releases/tag/v1.0-artifacts)

### 方式二：通过 Hugging Face Model Hub 拉取
全部三套权重同时镜像托管于公开模型仓 **[brightml/checkwithus-checkpoints](https://huggingface.co/brightml/checkwithus-checkpoints)**：
```bash
hf download brightml/checkwithus-checkpoints --local-dir checkpoints
```

---

## 三、 完整目录结构与从零重训

下载完成后（或在 Colab Drive 存储路径 `/content/drive/MyDrive/DL_group_homework_storage/checkpoints/` 下），目录结构如下：
```text
checkpoints/
├── ngram/
│   ├── ngram_model.pt          # FNV-1a 特征哈希 + 逻辑回归权重
│   └── ngram_meta.json         # bits=18, char_ns=[3,4,5], threshold=0.649732
├── distilbert/
│   ├── config.json
│   ├── model.safetensors       # 微调后的 DistilBERT 二分类权重
│   ├── tokenizer.json / vocab.txt
│   └── guard_meta.json         # temperature=1.4072, threshold=0.8436
└── vlm_lora/
    ├── adapter_config.json     # Qwen2.5-VL-3B LoRA 配置 (r=16, alpha=32)
    └── adapter_model.safetensors
```

如需从零复现训练或查看模型结构、微调策略与损失设计详解：
- `ngram/` 与 `distilbert/`：详见 [`src/baselines/README.md`](../src/baselines/README.md)，运行 [`notebooks/02_baselines_and_ocr.ipynb`](../notebooks/02_baselines_and_ocr.ipynb)（或命令行 `python -m src.baselines.train_ngram` / `python -m src.baselines.train_distilbert`）。
- `vlm_lora/`：详见 [`src/vlm/README.md`](../src/vlm/README.md)，运行 [`notebooks/04_vlm_lora_finetune.ipynb`](../notebooks/04_vlm_lora_finetune.ipynb)（或命令行 `python -m src.vlm.train_vlm_lora`）。
