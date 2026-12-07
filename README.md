# Check With Us（诈骗信息识别）— 深度学习基础课程大作业

[![Live Demo](https://img.shields.io/badge/🤗_Live_Demo-Hugging_Face_Space-blue)](https://huggingface.co/spaces/brightml/check-with-us)
[![Checkpoints](https://img.shields.io/badge/🤗_Checkpoints-brightml%2Fcheckwithus-yellow)](https://huggingface.co/brightml/checkwithus-checkpoints)
[![Release](https://img.shields.io/badge/GitHub_Release-v1.0--artifacts-green)](https://github.com/primeszml/DL_group_homework/releases/tag/v1.0-artifacts)

面向老年人及协助核实短信的家属，本项目完整实现课程大作业选题一 **Check With Us（诈骗信息识别）**：在统一防泄漏数据集（`7,608` 训练 / `854` 真实校验 / `884` 真实盲测）上，系统对比**纯文本传统基线**、**两阶段 OCR 截图流水线**与**端到端开源视觉语言模型（Qwen2.5-VL-3B）零样本及 LoRA 微调**五组方案，定量解耦 **OCR 错误 vs 分类器自身错误**，并交付永久在线的**适老化多模态防诈识别网页系统**与完整论文级汇报材料。

### 快速导航（最终交付物一览）

| 交付类别 | 链接 / 路径 | 说明 |
| :--- | :--- | :--- |
| 🌐 **永久在线网页 Demo** | [huggingface.co/spaces/brightml/check-with-us](https://huggingface.co/spaces/brightml/check-with-us) | Hugging Face ZeroGPU 免费 GPU 加速，支持截图检测、三模型同图对比、文本检测 |
| 📦 **GitHub Release 资产包** | [releases/tag/v1.0-artifacts](https://github.com/primeszml/DL_group_homework/releases/tag/v1.0-artifacts) | 一键拉取最优 LoRA 权重、DistilBERT 权重与 884 张统一测试截图（免登录） |
| 🤗 **HF 权重备份仓库** | [brightml/checkwithus-checkpoints](https://huggingface.co/brightml/checkwithus-checkpoints) | 托管 `ngram/`、`distilbert/` 与 `vlm_lora/`（v2 最优 Epoch 2）完整权重 |
| 📄 **最终技术报告** | [PDF](deliverables/CheckWithUs_技术报告.pdf) · [DOCX](deliverables/CheckWithUs_技术报告.docx) · [Markdown 源码](docs/CheckWithUs_技术报告.md) | 覆盖全部 6 大必填章节，含 DistilBERT / VLM 网络结构图与 5 张实证图表（15 页精排版） |
| 🎞️ **课堂汇报幻灯片** | [PPTX（可编辑）](deliverables/CheckWithUs_课堂汇报.pptx) · [PDF 预览](deliverables/CheckWithUs_课堂汇报.pdf) | 14 页 16:9 宽屏演示文稿（需求调研、数据、n-gram、DistilBERT+结构图、VLM LoRA+结构图与网页展示） |
| 🎤 **汇报讲稿与问答库** | [CheckWithUs_10分钟汇报讲稿与QA.md](docs/CheckWithUs_10分钟汇报讲稿与QA.md) | 9 分 30 秒逐页讲稿节奏表 + 9 道高频评审答辩 Q&A |
| ✅ **项目验收清单** | [task_checklist.md](docs/task_checklist.md) | 对齐课程题库要求的逐项完成度与产物索引 |
| 🧩 **源码原理与微调文档** | [src/](src/README.md) · [数据构造](src/data/README.md) · [基线模型](src/baselines/README.md) · [VLM 微调](src/vlm/README.md) · [误差归因](src/eval/README.md) | 详述各方法原理、模型结构、LoRA 策略、工程改动与 `-100` 监督方式 |
| 🏗️ **模型结构与微调详解** | [模型网络结构与微调详解.md](docs/模型网络结构与微调详解.md) | 收录 Qwen2.5-VL 论文官方原图 + DistilBERT / Qwen2.5-VL+LoRA 极简网络结构图与微调参数总表 |
| 📘 **项目全流程技术文档** | [CheckWithUs_项目全流程技术文档.md](docs/CheckWithUs_项目全流程技术文档.md) | 按任务顺序完整串联：需求调研 → 数据划分/生成/监督 → Baseline/DistilBERT → VLM V1/V2 微调与概率释疑 → 网页交付（含 4 张原论文官方结构图） |

---

## 一、 核心研究内容与工程亮点

1. **双纯文本基线 100% 严谨复现**：完整复现上游 [builtbyd3v/checkwithus](https://github.com/builtbyd3v/checkwithus) 的 `Char/Word n-gram + 逻辑回归`（1 MB 轻量端侧基线，F1 **95.01%**）与 `DistilBERT` 微调 + 温度校准（`T = 1.4072`, ECE **0.0160**, F1 **94.87%**）。
2. **确定性多风格手机短信截图基准**：基于 `SHA-256(seed:sample_id)` 将全部 `9,346` 条样本渲染为 **iOS 浅色 / iOS 深色 / Android 浅色**手机聊天截图，顶部状态栏、虚拟号码与主题样式严格独立于标签采样，杜绝视觉元数据捷径泄漏。
3. **两阶段 OCR 误差定量解耦与端到端挽回**：在同一批 884 张真实测试截图上，`EasyOCR + DistilBERT` 的错误数由纯文本的 `29` 条增至 `42` 条，其中 **52.38%（22/42）为纯 OCR 字符畸变引入（且 22/22 全部表现为高危诈骗漏报，0 误报）**；端到端 `LoRA VLM v2` 直接读取原始截图，成功挽回 **21/22（95.45%）** 的 OCR 漏报。
4. **双版视觉证据监督消融（v1 全文引用 vs v2 精简短语）**：针对初版 v1 将短短信整段复述的产品痛点，设计五级优先级原文短语抽取器重构 7,608 条微调集并完成 3-Epoch 全量重训，使线上部署版 **v2 最优 Epoch 2** 将**正常信息误报率直降 33%（2.83% → 1.89%）**、**JSON 合规率达 100.00%（884/884）**、验证集推理提速 **3×**，且原生直接输出 2～4 条高危关键词短语供前端胶囊标红高亮。
5. **适老化交互应用落地**：配套基于 Gradio 的多模态防诈网页系统，支持截图检测、三模型同图对比与文本检测，提供在线访问与本地一键复现。

---

## 二、 核心实验结果速览（Test Set，n = 884）

所有模型均严格遵循单次盲测原则（阈值、温度系数与最优 Epoch 仅在 `val.csv` 854 条真实样本上确定，`test.csv` 884 条全程未参与调参）：

| 模型方法 | 输入模态 | 样本数 | 诈骗召回率 (Recall ↑) | 正常误报率 (FPR ↓) | Precision ↑ | F1 ↑ | Accuracy ↑ | 输出支持文字 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `n-gram + LR` | 原始文本 | 884 | 95.97% | 2.36% | 94.07% | 95.01% | 97.17% | 否 |
| `DistilBERT`（温度校准） | 原始文本 | 884 | 93.15% | 1.26% | 96.65% | 94.87% | 97.17% | 否 |
| `EasyOCR + DistilBERT` | 884 张截图 | 884 | 85.89% | **0.16%** | **99.53%** | 92.21% | 95.93% | 否 |
| `Zero-shot Qwen2.5-VL-3B` | 884 张截图 | 884 | 75.81% | 25.63% | 53.56% | 62.77% | 74.77% | 是（100% JSON） |
| **`LoRA VLM v2`（精简短语 Ep2 · 线上部署）** | **884 张截图** | **884** | **93.15%** | **1.89%** | **95.06%** | **94.09%** | **96.72%** | **是（100% JSON · 高危短语）** |
| *`LoRA VLM v1`（全文引用 Ep2 · 消融对照）* | *884 张截图* | *884* | *97.58%* | *2.83%* | *93.08%* | *95.28%* | *97.29%* | *是（99.89% 整句引用）* |

> **关键发现摘要**：
> - **OCR 级联掉点与 VLM 挽回**：`EasyOCR` 将 `$6000` 误识为 `S6000`、短链斜杠 `//` 误识为 `Il`，导致 `DistilBERT` 诈骗召回率骤降 **−7.26 个百分点**；端到端 `LoRA VLM v2` 在 22 条纯 OCR 引入错误上挽回 **21 条（95.45%）**，在 `bank_alert`、`prize`、`investment`、`gift_card` 4 类诈骗上实现 **100% 零漏报**。
> - **v2 原生精简高危短语实测样例**（摘自 [`results/metrics/vlm_lora_examples.json`](results/metrics/vlm_lora_examples.json)）：
>   - `test_00005`（冒充威胁）：`fine; arrest; Call 0800345 9999`
>   - `test_00008`（虚假中奖）：`Final Chance; £150; Text YES to 85023`
>   - `test_00010`（仿冒银行）：`ANZ; please access; https://cancelrequest-anz.com/`

![五组方案指标对比](results/figures/metrics_comparison.png)

![适老化网页三模型同图横向对比](results/figures/web_demo_compare.png)

---

## 三、 快速体验与复现指南

### 方式一：直接体验永久在线网页（无需部署）

点击打开 **[Check With Us — Hugging Face Space](https://huggingface.co/spaces/brightml/check-with-us)**，内置 4 张测试集真实截图（含 `test_00105` 深色截图 OCR 漏报被 LoRA VLM 挽回案例）与 5 条一键体验短信：
- **📸 短信/聊天截图检测**：支持切换 `LoRA VLM v2`、`Zero-shot VLM` 与 `EasyOCR + DistilBERT`，大字号红/绿风险卡片并列展示原生高危短语胶囊与标红依据。
- **⚖️ 三模型同图横向对比**：一次上传，同屏并排对比三套视觉方案的判决差异。
- **💬 粘贴短信文本检测**：支持 `DistilBERT` 与 `n-gram + LR` 实时评估。

> **💡 Hugging Face ZeroGPU 免费额度提示**：
> 未登录匿名 IP 共享免费 ZeroGPU 配额（约 3～5 次 GPU 截图推理 / 24h）；如需多次体验截图检测，**点击页面右上角登录免费 Hugging Face 账号即可立即获得 300 秒/天 ZeroGPU 额度**。第 3 个标签页「粘贴短信文本检测」全程运行于 CPU，**无需登录即可无限次免费使用**。

### 方式二：本地 3 步拉取权重并启动网页端

仓库采用轻量代码入库 + GitHub Release 大文件自动分发架构，无需任何 Token 即可在本地复现评测或启动网页端：

```bash
# 1. 克隆仓库并安装依赖
git clone https://github.com/primeszml/DL_group_homework.git
cd DL_group_homework
pip install -r requirements.txt

# 2. 从公开 Release v1.0-artifacts 一键拉取最优 LoRA 权重、DistilBERT 权重与 884 张测试截图
python -m src.utils.download_release_artifacts

# 3. 启动适老化 Gradio 防诈网页（默认 http://127.0.0.1:7860，推荐具备 CUDA GPU）
python web/app.py --port 7860
```

> 若网络访问 Hugging Face 更顺畅，也可通过 HF CLI 从镜像权重仓拉取：`hf download brightml/checkwithus-checkpoints --local-dir checkpoints`。详细说明见 [`checkpoints/README.md`](checkpoints/README.md) 与 [`web/README.md`](web/README.md)。

### 方式三：Google Colab 端到端完整实验复现

全部实验均可通过 `notebooks/` 下按序号排列的 6 本 Notebook 在 Google Colab 中一键运行。每本 Notebook 顶部会自动挂载 Google Drive 并设置环境变量 `DL_STORAGE_DIR=/content/drive/MyDrive/DL_group_homework_storage` 实现代码与大文件分离：

| 序号 | Notebook | 推荐算力 | 核心任务与产出 |
| :---: | :--- | :---: | :--- |
| 01 | [`01_data_and_screenshots.ipynb`](notebooks/01_data_and_screenshots.ipynb) | CPU（约 2～3 min） | 拉取/校验官方 CSV，渲染全部 9,346 张确定性短信截图，生成 v2 精简短语 VLM 微调 JSONL |
| 02 | [`02_baselines_and_ocr.ipynb`](notebooks/02_baselines_and_ocr.ipynb) | T4 GPU（约 5～8 min） | 复现 `n-gram + LR`、`DistilBERT`（+温度校准）、`EasyOCR + DistilBERT` 与 OCR 误差归因 |
| 03 | [`03_vlm_zeroshot.ipynb`](notebooks/03_vlm_zeroshot.ipynb) | T4 / L4 GPU | `Qwen2.5-VL-3B-Instruct` 在 884 张测试截图上执行零样本推理（支持断点续跑） |
| 04 | [`04_vlm_lora_finetune.ipynb`](notebooks/04_vlm_lora_finetune.ipynb) | T4 / L4 GPU | 在 7,608 张截图上执行单通 `-100` 掩码 LoRA 微调（每轮 `val` 早停选优）并在 884 测试集评测 |
| 05 | [`05_eval_and_visualize.ipynb`](notebooks/05_eval_and_visualize.ipynb) | CPU（约 10 s） | 汇总 5 组方案主表、OCR 误差拆分表与全部高清分析图表至 `results/` |
| 06 | [`06_web_demo.ipynb`](notebooks/06_web_demo.ipynb) | T4 GPU | 一键启动适老化 Gradio 网页并生成 72 小时公网体验链接（课堂演示备用） |

**一键重生成技术报告与汇报 PPT**：
```bash
python scripts/build_report.py   # 由 docs/CheckWithUs_技术报告.md 与图表生成 PDF & DOCX
python scripts/build_pptx.py     # 由 results/metrics/*.json 与图表生成 14 页可编辑 PPTX
```

---

## 四、 仓库目录结构

```text
DL_group_homework/
├── README.md                              # 项目总览、核心实验结论与复现导航（本文件）
├── .gitignore                             # 放行 data/raw/*.csv 与 checkpoints/ngram/，严格屏蔽大体积截图与权重
├── requirements.txt                       # 本地与 Colab 运行依赖清单
├── configs/
│   └── project_config.yaml                # 全项目统一超参数、截图渲染参数与模型配置
├── deliverables/                          # 【最终提交物】可直接上传课程平台
│   ├── CheckWithUs_技术报告.pdf           # 15 页精排版技术报告（含 2 张网络结构图 + 5 张实证图）
│   ├── CheckWithUs_技术报告.docx          # 自包含嵌入图像的 Word 版技术报告
│   ├── CheckWithUs_课堂汇报.pptx          # 14 页 16:9 可编辑汇报幻灯片
│   └── CheckWithUs_课堂汇报.pdf           # 汇报幻灯片 PDF 预览版
├── docs/                                  # 报告源码、汇报讲稿、模型结构详解与项目管理文档
│   ├── CheckWithUs_技术报告.md            # 技术报告完整 Markdown 源码
│   ├── CheckWithUs_项目全流程技术文档.md  # 按任务先后顺序串联的完整技术文档（含原论文结构图）
│   ├── CheckWithUs_10分钟汇报讲稿与QA.md  # 9 分 30 秒逐页讲稿与 9 道高频答辩 Q&A
│   ├── 模型网络结构与微调详解.md          # DistilBERT & Qwen2.5-VL 极简网络结构图与微调详解
│   ├── figures/                           # 原论文官方图 (official/) 与 DistilBERT / VLM 网络结构图
│   ├── task_checklist.md                  # 项目验收清单（已同步各项最终状态）
│   ├── project_plan.md                    # [归档] 前期实施方案与 5 人分工参考
│   └── report_template.md                 # [归档] 课程大作业报告 6 章节原始骨架
├── notebooks/                             # 按 01~06 顺序运行的 Google Colab Notebook
│   ├── 01_data_and_screenshots.ipynb
│   ├── 02_baselines_and_ocr.ipynb
│   ├── 03_vlm_zeroshot.ipynb
│   ├── 04_vlm_lora_finetune.ipynb
│   ├── 05_eval_and_visualize.ipynb
│   └── 06_web_demo.ipynb
├── scripts/                               # 自动化文档、架构图与幻灯片构建脚本
│   ├── build_report.py                    # Markdown -> 带内嵌图 HTML -> PDF / DOCX
│   ├── build_pptx.py                      # OpenXML 编程生成 14 页高对比度汇报 PPTX
│   └── build_arch_diagrams.py             # 自动生成 DistilBERT 与 Qwen2.5-VL + LoRA 纯网络结构图
├── src/                                   # 模块化核心 Python 源码（含各子目录详细原理与微调 README）
│   ├── README.md                          # 核心源码总览与端到端技术链路导航
│   ├── data/
│   │   ├── README.md                      # 确定性防泄漏截图原理与 v1→v2 五级短语监督构造详解
│   │   ├── download_data.py               # 拉取官方 train/val/test/probe.csv 并写入 sample_id
│   │   ├── render_screenshots.py          # SHA-256 确定性多主题手机短信截图批量渲染
│   │   └── build_vlm_dataset.py           # 五级优先级精简短语抽取器与 VLM JSONL 构建
│   ├── baselines/
│   │   ├── README.md                      # 哈希 n-gram、DistilBERT 全参微调/温度校准与 OCR 流水线原理
│   │   ├── train_ngram.py                 # 复现 Char/Word n-gram + 逻辑回归
│   │   ├── train_distilbert.py            # 复现 DistilBERT 二分类微调 + 温度缩放校准
│   │   └── run_ocr_distilbert.py          # EasyOCR + DistilBERT 两阶段截图流水线
│   ├── vlm/
│   │   ├── README.md                      # Qwen2.5-VL 架构、LoRA 策略、单通 -100 监督与 5 项工程改动详解
│   │   ├── prompts.py                     # 统一精简证据 Prompt 模板与稳健 JSON 解析器
│   │   ├── infer_vlm.py                   # Qwen2.5-VL 零样本 / LoRA 推理（支持断点续跑）
│   │   ├── train_vlm_lora.py              # 单通 -100 掩码 LoRA 微调（T4 fp16 / L4 bf16 自适应 + 断点续训）
│   │   ├── eval_epoch_val.py              # 跨 Epoch 验证集统一盲测早停评估脚本
│   │   └── train_epoch5_t4.py             # 5-Epoch 饱和消融续训脚本（v1 Epoch 4~5）
│   ├── eval/
│   │   ├── README.md                      # 统一评测口径、四象限 OCR 误差归因与 VLM 挽回率原理
│   │   ├── error_attribution.py           # 原始文本 vs OCR 截图误差解耦与 VLM 挽回率统计
│   │   └── summarize_all.py               # 汇总 5 组方案主表并绘制 6 张论文级对比图表
│   └── utils/
│       ├── download_release_artifacts.py  # 免鉴权一键拉取 GitHub Release v1.0-artifacts 资产
│       ├── github_sync.py                 # Colab 到 GitHub 安全同步工具
│       ├── metrics.py                     # 统一指标计算（Scam Recall / FPR / F1 / 分类型召回）
│       └── paths.py                       # 统一管理代码目录与 Google Drive 存储路径
├── web/                                   # 适老化多模态防诈 Web 应用
│   ├── app.py                             # 本地 / Colab Gradio 主程序
│   ├── README.md                          # 网页端使用与运行说明
│   ├── examples/                          # 4 张来自测试集的真实一键体验截图
│   └── hf_space/                          # Hugging Face Space 线上代码目录
├── results/                               # 全部轻量化实验数据与高清图表（已入 Git）
│   ├── summary_table.md / .csv            # 5 组方案总对比表
│   ├── metrics/                           # 10 份完整评测、训练日志、消融与误差归因 JSON
│   └── figures/                           # 6 张高清 PNG 图表（指标/混淆矩阵/分类型/归因/曲线/网页）
├── data/                                  # 原始 CSV 已入 Git；截图与中间 JSONL 外置管理
│   ├── README.md                          # 数据划分、Release 下载与全量重渲染指南
│   └── raw/{train,val,test,probe}.csv     # 官方防泄漏文本数据集（约 2.2 MB，已跟踪）
└── checkpoints/                           # 轻量 n-gram 已入 Git；大权重双通道公开托管
    ├── README.md                          # 权重说明、GitHub Release / HF Hub 下载与重训指南
    └── ngram/{ngram_model.pt,ngram_meta.json} # 1.1 MB 轻量端侧权重（已跟踪）
```

---

## 五、 GitHub Release (`v1.0-artifacts`) 资产清单

为避免大体积二进制权重塞爆 Git 历史，同时确保任意读者**零门槛免 Token 一键复现**，本项目在 [Release `v1.0-artifacts`](https://github.com/primeszml/DL_group_homework/releases/tag/v1.0-artifacts) 与 [Hugging Face Hub](https://huggingface.co/brightml/checkwithus-checkpoints) 同步托管以下资产：

| 资产包名称 | 体积 | 解压目标路径 | 内容说明 |
| :--- | :---: | :--- | :--- |
| `vlm_lora_best_epoch2.zip` | ~135 MB | `checkpoints/vlm_lora/` | `Qwen2.5-VL-3B` LoRA **v2 精简短语最优 Epoch 2**（线上同款） |
| `distilbert_checkpoint.zip` | ~236 MB | `checkpoints/distilbert/` | 微调 `DistilBERT` 权重、分词器及温度校准元数据 |
| `test_screenshots_884.zip` | ~13 MB | `data/images/test/` | 全组统一评测的 884 张真实短信多风格截图 |

---

## 六、 参考开源项目与基础模型

- 官方选题参考仓库：[builtbyd3v/checkwithus](https://github.com/builtbyd3v/checkwithus)
- 开源多模态基座：[Qwen/Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct)
- 专用文本分类基座：[distilbert/distilbert-base-uncased](https://huggingface.co/distilbert/distilbert-base-uncased)
- 开源 OCR 引擎：[JaidedAI/EasyOCR](https://github.com/JaidedAI/EasyOCR)
