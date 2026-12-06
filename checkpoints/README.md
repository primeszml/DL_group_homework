# `checkpoints/` 目录说明（轻量 n-gram 已入库，深度权重双通道公开托管）

本目录用于存放项目全部三套已训练模型权重：`n-gram + 逻辑回归`、`DistilBERT`（含温度缩放校准）以及 `Qwen2.5-VL-3B` LoRA 适配器。

---

## 一、 权重清单与托管方式

为保持 Git 仓库轻量整洁同时保障完全免鉴权复现，轻量级端侧模型直接入库，大体积神经网络权重通过 **GitHub Releases** 与 **Hugging Face Model Hub** 双通道公开托管：

| 目录 | 是否入 Git | 体积 | 对应测试集核心表现 (n=884) | 获取通道 |
| :--- | :---: | :---: | :--- | :--- |
| `checkpoints/ngram/` | **是（已入库）** | ~1.1 MB | Raw Text F1 **95.01%** · Recall 95.97% · FPR 2.36% | 随仓库克隆即得（`ngram_model.pt` + `ngram_meta.json`） |
| `checkpoints/distilbert/` | 否（外置托管） | ~236 MB | Raw Text F1 **94.87%** · ECE 0.0160 · FPR 1.26%（`T=1.4072`, `thr=0.8436`） | Release `distilbert_checkpoint.zip` / HF Hub |
| `checkpoints/vlm_lora/` | 否（外置托管） | ~135 MB | **v2 精简短语最优 Epoch 2**（线上同款）：Screenshot F1 **94.09%** · Recall 93.15% · FPR **1.89%** · JSON **100.00%** | Release `vlm_lora_best_epoch2.zip` / HF Hub |

> **关于 v1 vs v2 两个 LoRA 版本的说明**：
> - 当前公开托管并部署至 Hugging Face Space 的默认权重为 **v2 精简短语 3-Epoch 最优 Epoch 2**（原生直接输出 2～4 条高危关键词短语、FPR 降低 33% 至 1.89%、推理提速 3×、JSON 100% 合规）。
> - 前期 **v1 全文引用 5-Epoch 消融对照版**（Best Epoch 2，Test F1 95.28%、Recall 97.58%、FPR 2.83%）的完整验证集饱和曲线保存在 [`results/metrics/epoch_ablation.json`](../results/metrics/epoch_ablation.json)，对应权重归档于项目组 Google Drive 备份目录 `checkpoints/vlm_lora_v1_fullquote_backup`。

---

## 二、 两种一键免鉴权下载方式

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
│   ├── ngram_model.pt          # FNV-1a 哈希特征 + 逻辑回归权重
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

如需从零复现训练或查看模型结构、微调策略与监督方式详解：
- `ngram/` 与 `distilbert/`：详见 [`src/baselines/README.md`](../src/baselines/README.md)，运行 [`notebooks/02_baselines_and_ocr.ipynb`](../notebooks/02_baselines_and_ocr.ipynb)（或命令行 `python -m src.baselines.train_ngram` / `python -m src.baselines.train_distilbert`）。
- `vlm_lora/`：详见 [`src/vlm/README.md`](../src/vlm/README.md)，运行 [`notebooks/04_vlm_lora_finetune.ipynb`](../notebooks/04_vlm_lora_finetune.ipynb)（或命令行 `python -m src.vlm.train_vlm_lora`）。
