# Check With Us（诈骗信息识别）— 深度学习基础课程大作业

本仓库对应课程大作业选题一 **Check With Us（诈骗信息识别）**，面向老年人及协助判断信息的家属，严格按照题库参考方案完成：
- **原始文本基线**：`n-gram + 逻辑回归`（传统对照）、`DistilBERT` 二分类微调（专用模型）
- **同一批短信截图对比**：`OCR + DistilBERT` vs `零样本 VLM` vs `LoRA 微调 VLM`
- **误差解耦与指标**：对比原始文本与截图结果，区分 **OCR 错误** 与 **分类错误**，统一评测 **诈骗召回率（Scam Recall）**、**正常信息误报率（FPR）**、**F1**，并输出 **图中支持判断的文字**
- **应用交付**：适老化大字号防诈识别网页（Gradio）

> **存储与同步约定**：本仓库通过 **Google Colab + Google Drive + GitHub** 协同完成。
> - **GitHub 仓库（本目录）**：保存全部代码、Colab Notebook、配置文件、技术报告文档、网页代码、轻量级指标 JSON 与对比图表。
> - **Google Drive（不入 Git）**：保存原始 CSV 数据、批量渲染的 9,346 张短信截图、VLM 微调 JSONL 以及所有模型 Checkpoint 权重（已由 `.gitignore` 严格拦截）。

---

## 一、 仓库目录结构

```text
DL_group_homework/
├── README.md                          # 本说明文档（目录导航 + Colab 运行与同步指南）
├── .gitignore                         # 严格屏蔽 data/ 数据集与 checkpoints/ 模型权重
├── requirements.txt                   # Colab 依赖清单
├── configs/
│   └── project_config.yaml            # 统一超参数与默认模型配置
├── docs/                              # 项目文档、纯任务清单与报告模板
│   ├── project_plan.md                # 参考方案与五人分工
│   ├── task_checklist.md              # 无分工纯任务清单（可直接勾选）
│   └── report_template.md             # 技术报告 6 大必填章节骨架
├── notebooks/                         # 按编号顺序在 Google Colab 中运行的 Notebook
│   ├── 01_data_and_screenshots.ipynb  # 步骤 1：下载数据、渲染短信截图、构建 VLM 指令集
│   ├── 02_baselines_and_ocr.ipynb     # 步骤 2：复现 n-gram+LR、DistilBERT、OCR 流水线与误差归因
│   ├── 03_vlm_zeroshot.ipynb          # 步骤 3：零样本 VLM（Qwen2.5-VL-3B）截图推理
│   ├── 04_vlm_lora_finetune.ipynb     # 步骤 4：LoRA 微调 VLM（截图 + 标签 + 支持文字）与测试
│   ├── 05_eval_and_visualize.ipynb    # 步骤 5：汇总 5 组方案指标总表与报告/PPT 图表
│   └── 06_web_demo.ipynb              # 步骤 6：在 Colab 一键启动适老化防诈网页（公网体验链接）
├── src/                               # 模块化核心 Python 源码
│   ├── utils/
│   │   ├── paths.py                   # 统一管理代码目录与 Google Drive 存储目录
│   │   └── metrics.py                 # 统一指标计算（Scam Recall / FPR / Precision / F1）
│   ├── data/
│   │   ├── download_data.py           # 拉取官方 train/val/test/probe.csv 并写入 sample_id
│   │   ├── render_screenshots.py      # 批量将短信文本渲染为统一风格的手机聊天截图
│   │   └── build_vlm_dataset.py       # 构造含“图中支持判断文字”的 VLM 微调 JSONL
│   ├── baselines/
│   │   ├── train_ngram.py             # 复现官方 char/word n-gram + 逻辑回归
│   │   ├── train_distilbert.py        # 复现官方 DistilBERT 微调 + 温度校准（支持 CUDA）
│   │   └── run_ocr_distilbert.py      # EasyOCR/Tesseract + DistilBERT 两阶段截图流水线
│   ├── vlm/
│   │   ├── prompts.py                 # 统一 Prompt 模板与稳健 JSON 解析器
│   │   ├── infer_vlm.py               # Qwen2.5-VL 零样本 / LoRA 推理（支持断点续跑）
│   │   └── train_vlm_lora.py          # Qwen2.5-VL QLoRA/LoRA 微调（适配 Colab T4/L4/A100）
│   └── eval/
│       ├── error_attribution.py       # 原始文本 vs OCR 截图错误归因（区分 OCR 与分类错误）
│       └── summarize_all.py           # 汇总 5 组方案总表并生成高清对比图表
├── web/
│   ├── app.py                         # 适老化防诈识别 Gradio 网页（支持文本 & 截图上传）
│   └── README.md                      # Colab / Hugging Face Spaces 部署说明
├── results/                           # 轻量级实验结果（同步至 GitHub）
│   ├── metrics/                       # 各模型指标 JSON 与汇总表
│   └── figures/                       # 报告与 PPT 对比图表
├── data/                              # 【不入 Git】数据目录占位与说明
└── checkpoints/                       # 【不入 Git】权重目录占位与说明
```

---

## 二、 Google Colab 协作标准流程

### 1. 目录映射说明（代码与大文件自动分离）
在 Colab 中运行时，每个 Notebook 顶部都会自动挂载 Google Drive 并设置环境变量 `DL_STORAGE_DIR`：
- **GitHub 代码工作区（Colab 本地高速盘）**：`/content/DL_group_homework`
- **Google Drive 持久化存储区（存数据与权重）**：`/content/drive/MyDrive/DL_group_homework_storage`
  - `.../data/raw/`：官方 CSV（`train.csv` 7,608 / `val.csv` 854 / `test.csv` 884）
  - `.../data/images/`：渲染好的短信截图（`train/`、`val/`、`test/`）
  - `.../data/processed/`：VLM 指令微调 JSONL 与 OCR 中间文本
  - `.../checkpoints/`：`ngram/`、`distilbert/`、`vlm_lora/` 权重文件
  - `.../predictions/`：各模型逐条预测 CSV（供误差归因和汇总）

> **多人共享数据小技巧**：只需**一人**运行 `01_data_and_screenshots.ipynb` 生成好 `DL_group_homework_storage/data/` 后，将该 Google Drive 文件夹共享给其他组员并「添加到云端硬盘快捷方式」，其余成员即可直接读取完全一致的同一批 884 张测试截图！

### 2. 推荐运行顺序
1. **`01_data_and_screenshots.ipynb`**（CPU 即可，约 2~3 分钟）：拉取官方数据 + 渲染 9,346 张短信截图 + 构造 VLM JSONL。
2. **`02_baselines_and_ocr.ipynb`**（T4 GPU，约 5~8 分钟）：复现 `n-gram+LR`、`DistilBERT`，运行 `OCR+DistilBERT` 并生成 OCR 误差归因统计。
3. **`03_vlm_zeroshot.ipynb`**（T4 / L4 / A100 GPU）：运行 `Qwen2.5-VL-3B-Instruct` 零样本截图推理（支持断点续跑）。
4. **`04_vlm_lora_finetune.ipynb`**（T4 / L4 / A100 GPU）：对 `Qwen2.5-VL-3B-Instruct` 进行 LoRA 微调，并在同一批 884 张测试截图上推理评测。
5. **`05_eval_and_visualize.ipynb`**（CPU 即可，约 10 秒）：汇总 5 组方案主表与误差拆分统计，输出高清图表到 `results/figures/`。
6. **`06_web_demo.ipynb`**（T4 GPU）：启动适老化防诈网页并生成公网临时体验链接（也可直接将 `web/app.py` 托管至 Hugging Face Spaces）。

### 3. 在 Colab 中一键同步代码与结果到 GitHub
每个 Notebook 的最后一个单元格均内置了**安全同步脚本**：
1. 在 GitHub 生成一个 **Personal Access Token (classic)**（勾选 `repo` 权限），并在 Colab 左侧钥匙图标 **Secrets** 中新增名为 `GITHUB_TOKEN` 的密钥（切勿将 Token 硬编码写入代码！）。
2. 运行末尾同步单元格，脚本会先打印 `git status`（`.gitignore` 自动过滤 `data/` 与 `checkpoints/`），确认无大文件后自动 `commit` 并 `push` 到 `https://github.com/primeszml/DL_group_homework.git`。

---

## 三、 参考开源项目
- 官方选题参考仓库：[builtbyd3v/checkwithus](https://github.com/builtbyd3v/checkwithus)
- 开源视觉语言基座：[Qwen/Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct)
