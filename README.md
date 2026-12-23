# Check With Us（诈骗信息识别）— 深度学习基础课程大作业

[![Live Demo](https://img.shields.io/badge/🤗_Live_Demo-Hugging_Face_Space-blue)](https://huggingface.co/spaces/brightml/check-with-us)
[![Checkpoints](https://img.shields.io/badge/🤗_Checkpoints-brightml%2Fcheckwithus-yellow)](https://huggingface.co/brightml/checkwithus-checkpoints)
[![Release](https://img.shields.io/badge/GitHub_Release-v1.0--artifacts-green)](https://github.com/primeszml/DL_group_homework/releases/tag/v1.0-artifacts)

面向老年人及协助核实短信的家属，本项目完整实现课程大作业选题一 **Check With Us（诈骗信息识别）**：在统一防泄漏数据集（`7,608` 训练 / `854` 真实验证 / `884` 真实测试）上，系统对比**纯文本传统基线**、**两阶段 OCR 截图方案**与**端到端开源视觉语言模型（Qwen2.5-VL-3B）零样本及 LoRA 微调**五组方案，定量拆分 **OCR 识别错误 vs 分类器自身错误**，并上线永久可访问的**适老化多模态防诈网页系统**与全套课程汇报交付物。

### 快速导航（最终交付物一览）

| 交付类别 | 链接 / 路径 | 说明 |
| :--- | :--- | :--- |
| 🌐 **永久在线网页 Demo** | [huggingface.co/spaces/brightml/check-with-us](https://huggingface.co/spaces/brightml/check-with-us) | Hugging Face ZeroGPU 免费 GPU 加速，支持图片截图单测、四模型同图对比、纯文本短信文字判断，内置 9 组代表性样例标答核验与原始输出展示 |
| 📦 **GitHub Release 资产包** | [releases/tag/v1.0-artifacts](https://github.com/primeszml/DL_group_homework/releases/tag/v1.0-artifacts) | 一键拉取最优 LoRA 权重、DistilBERT 权重与 884 张统一测试截图（免登录） |
| 🤗 **HF 权重备份仓库** | [brightml/checkwithus-checkpoints](https://huggingface.co/brightml/checkwithus-checkpoints) | 托管 `ngram/`、`distilbert/` 与 `vlm_lora/`（v2 最优第 2 轮）完整权重 |
| 📄 **最终技术报告** | [Markdown](deliverables/CheckWithUs_技术报告.md) · [PDF](deliverables/CheckWithUs_技术报告.pdf) · [DOCX](deliverables/CheckWithUs_技术报告.docx) · [源码](docs/CheckWithUs_技术报告.md) | 6 人均衡分工、6 大规范章节，含 n-gram / DistilBERT / VLM 三张网络结构图与 5 张实验图表（15 页精排版） |
| 🎞️ **课堂汇报幻灯片** | [PPTX（可编辑）](deliverables/CheckWithUs_课堂汇报.pptx) · [PDF 预览](deliverables/CheckWithUs_课堂汇报.pdf) | 14 页 16:9 经典学术蓝白风格宽屏演示文稿（含 Qwen2.5-VL-3B 选型依据专页与图片+短信文字双模态网页展示） |
| 🎤 **汇报讲稿与问答库** | [CheckWithUs_10分钟汇报讲稿与QA.md](docs/CheckWithUs_10分钟汇报讲稿与QA.md) | 严格对齐 14 页 PPT 与 6 人分工的 9 分 30 秒逐页讲稿 + 9 道高频答辩 Q&A |
| ✅ **项目验收清单** | [task_checklist.md](docs/task_checklist.md) | 对齐课程题库要求的逐项完成度与最终交付件索引 |
| 🧩 **源码原理与微调文档** | [src/](src/README.md) · [数据构造](src/data/README.md) · [基线模型](src/baselines/README.md) · [VLM 微调](src/vlm/README.md) · [误差归因](src/eval/README.md) | 详述各方法原理、模型结构、LoRA 微调策略、训练配置与损失掩码设计 |
| 🏗️ **模型结构与微调详解** | [模型网络结构与微调详解.md](docs/模型网络结构与微调详解.md) | 收录 Qwen2.5-VL 论文官方原图 + n-gram / DistilBERT / Qwen2.5-VL+LoRA 三张网络结构图与参数对照表 |
| 📘 **项目全流程技术文档** | [CheckWithUs_项目全流程技术文档.md](docs/CheckWithUs_项目全流程技术文档.md) | 按推进顺序完整串联：需求调研 → 数据划分与截图生成 → n-gram 与 DistilBERT 基线 → VLM V1/V2 微调与概率释疑 → 网页交付 |

---

## 一、 核心研究内容与工程亮点

1. **双纯文本基线完整复现**：完整复现上游 [builtbyd3v/checkwithus](https://github.com/builtbyd3v/checkwithus) 的 `Char/Word n-gram + 逻辑回归`（约 1.1 MB 超轻量端侧基线，测试集 F1 **95.01%**）与 `DistilBERT` 全量微调 + 温度缩放校准（`T = 1.4072`，期望校准误差 **0.0160**，测试集误报率 **1.26%**、F1 **94.87%**）。
2. **确定性多风格手机短信截图基准**：基于 `SHA-256(seed:sample_id)` 将全部 `9,346` 条样本渲染为 **iOS 浅色 / iOS 深色 / Android 浅色**手机聊天截图，顶部状态栏、虚拟号码与界面主题严格独立于标签采样，杜绝视觉标签泄漏。
3. **两阶段 OCR 误差定量拆分与端到端挽回**：在同一批 884 张真实测试截图上，`EasyOCR + DistilBERT` 的错误数由纯文本的 `25` 条（17 漏报 + 8 误报）增至 `36` 条（35 漏报 + 1 误报），其中 **52.78%（19/36）为纯 OCR 字符畸变引入（全部表现为高危诈骗漏报，0 误报；另有 8 条偶发翻对含 1 条漏报，故 17 − 1 + 19 = 35）**；端到端 LoRA VLM 成功挽回 **18/19（94.74%）** 的 OCR 漏报。
4. **双版视觉依据监督消融（V1 整句引用 vs V2 精简短语）**：针对 V1 将短短信整段复制的问题，按链接、金额、威胁、诱导动作与冒充机构提取 2～4 条原图短语重构 7,608 条微调集并完成 3 轮微调，使线上部署版 **V2 最优第 2 轮** 将**正常信息误报率降低 33%（2.83% → 1.89%）**、验证集推理提速约 **3×**，且原生直接摘出原图可疑短语辅助老人核实。
5. **适老化多模态防诈网页落地**：基于 Gradio 上线高对比度适老化防诈网页，支持截图单测、**四模型同图对比**（`OCR + n-gram` / `OCR + DistilBERT` / `零样本 VLM` / `LoRA VLM v2`）与**纯文本双模型并行检测**；内置样例均附带真实标答，推理后自动核验是否一致，并在每张卡片透明呈现未经修饰的模型原始输出。

---

## 二、 核心实验结果速览（测试集，n = 884）

所有模型均严格遵循单次盲测原则（温度参数、分类阈值与早停轮次仅在 854 条真实 `val.csv` 上确定，884 条 `test.csv` 全程不参与调参）：

| 模型方法 | 输入模态 | 样本数 | 诈骗召回率 ↑ | 正常误报率 ↓ | 精确率 ↑ | F1 ↑ | 准确率 ↑ | 原图依据 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `n-gram + 逻辑回归` | 原始文本 | 884 | 95.97% | 2.36% | 94.07% | 95.01% | 97.17% | 否 |
| `DistilBERT`（温度校准） | 原始文本 | 884 | 93.15% | 1.26% | 96.65% | 94.87% | 97.17% | 否 |
| `EasyOCR + DistilBERT` | 884 张截图 | 884 | 85.89% | **0.16%** | **99.53%** | 92.21% | 95.93% | 否 |
| `Zero-shot Qwen2.5-VL-3B` | 884 张截图 | 884 | 75.81% | 25.63% | 53.56% | 62.77% | 74.77% | 是 |
| **`LoRA VLM v2`（精简短语第 2 轮 · 线上部署）** | **884 张截图** | **884** | **93.15%** | **1.89%** | **95.06%** | **94.09%** | **96.72%** | **是（精简短语）** |
| *`LoRA VLM v1`（整句引用第 2 轮 · 消融对照）* | *884 张截图* | *884* | *97.58%* | *2.83%* | *93.08%* | *95.28%* | *97.29%* | *是（整句引用）* |

> **关键实验结论**：
> - **OCR 畸变导致召回骤降与 VLM 挽回**：`EasyOCR` 在深色/细体截图中将 `$6000` 错识为 `S6000`、短链斜杠 `//` 错识为 `Il`，导致 `DistilBERT` 诈骗召回率骤降 **−7.26 个百分点**（`test_00105` 上 `n-gram` 概率也由 `72.65%` 跌至 `28.12%`）；端到端 LoRA VLM 在 19 条纯 OCR 引入漏报上挽回 **18 条（94.74%）**，`LoRA VLM v2` 在银行、中奖、投资与礼品卡四类诈骗上实现 **100% 召回**。
> - **V2 精简短语实测样例**（摘自 [`results/metrics/vlm_lora_examples.json`](results/metrics/vlm_lora_examples.json)）：
>   - `test_00005`（冒充政府威胁）：`fine; arrest; Call 0800345 9999`
>   - `test_00008`（虚假中奖）：`Final Chance; £150; Text YES to 85023`
>   - `test_00010`（仿冒银行）：`ANZ; please access; https://cancelrequest-anz.com/`

![五组方案指标对比](results/figures/metrics_comparison.png)

![适老化网页四模型同图横向对比](results/figures/web_demo_compare.png)

---

## 三、 小组成员与均衡分工（6 人 · 每人 1 章报告 + 2 页 PPT）

| 成员姓名 | 负责报告章节 | 负责 PPT 页码 | 核心职责与交付贡献 | 贡献占比 |
| :--- | :--- | :---: | :--- | :---: |
| **章力文** | 第 1 章 选题背景与意义（需求调研） | P02–P03 | 老年防诈场景调研、数据集划分核验、9,346 张三主题确定性手机截图渲染管线 | 1/6 |
| **刘沛岩** | 第 2 章 现有产品调研 | P04–P05 | 国内外主流防诈工具横评、原开源项目 Check With Us 技术剖析与四维度改进设计 | 1/6 |
| **李欣怡** | 第 3 章 n-gram 方法 | P06–P07 | FNV-1a 特征哈希与线性逻辑回归复现、阈值标定、网络结构图绘制与截图局限实测 | 1/6 |
| **鞠牧言** | 第 4 章 DistilBERT 方法 | P08–P09 | DistilBERT 蒸馏微调与温度缩放校准、EasyOCR 两阶段流水线与四象限误差拆分 | 1/6 |
| **吴泽全** | 第 5 章 VLM 方法 | P10–P12 | Qwen2.5-VL-3B 选型对比与零样本基线、V1/V2 监督数据构造、LoRA 参数高效微调与多轮消融 | 1/6 |
| **朱明亮** | 第 6 章 效果评测 | P01、P13–P14 | 五组方案全量测试汇总与可视化、图片与短信文字双模态防诈网页上线、报告与 PPT 统稿 | 1/6 |

---

## 四、 快速体验与复现指南

### 方式一：直接体验永久在线网页（无需部署）

点击打开 **[Check With Us — Hugging Face Space](https://huggingface.co/spaces/brightml/check-with-us)**，内置 **9 张代表性截图** 与 **9 条代表性短信文字**（均覆盖仿冒银行、冒充快递 OCR 漏报、冒充政府、深色 OCR 漏报挽回、虚假中奖、仿冒投资提现 6 类诈骗 + 银行防诈提醒、深色账单、日常聊天/验证码 3 类正常样本，全部附带真实标答）：
- **截图防诈检测（图片）**：支持切换 `LoRA VLM v2`、`Zero-shot VLM`、`EasyOCR + DistilBERT` 与 `EasyOCR + n-gram`，自动与标答核验并展示原图高亮依据与模型原始输出。
- **四模型同图对比（图片）**：一次上传，以 2×2 布局同屏对比两套 OCR 基线与两套端到端 VLM 的判决差异及原始输出。
- **短信文字判断（纯文本）**：默认提供「双模型并行对比（n-gram + DistilBERT）」，同时支持单模型运行、原始 logit/特征权重查看与标答自动核验。

> **💡 Hugging Face ZeroGPU 免费额度提示**：
> 未登录匿名 IP 共享每日免费 ZeroGPU 配额；如需多次体验截图检测，**点击页面右上角登录免费 Hugging Face 账号即可获得 300 秒/天 ZeroGPU 额度**。第 3 个标签页「纯文本检测」全程运行于 CPU，**无需登录即可无限次免费使用**。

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
| 01 | [`01_data_and_screenshots.ipynb`](notebooks/01_data_and_screenshots.ipynb) | CPU（约 2～3 min） | 拉取/校验官方 CSV，渲染全部 9,346 张确定性短信截图，生成 V2 精简短语 VLM 微调 JSONL |
| 02 | [`02_baselines_and_ocr.ipynb`](notebooks/02_baselines_and_ocr.ipynb) | T4 GPU（约 5～8 min） | 复现 `n-gram + 逻辑回归`、`DistilBERT`（含温度校准）、`EasyOCR + DistilBERT` 与 OCR 误差拆分 |
| 03 | [`03_vlm_zeroshot.ipynb`](notebooks/03_vlm_zeroshot.ipynb) | T4 / L4 GPU | `Qwen2.5-VL-3B-Instruct` 在 884 张测试截图上执行零样本推理（支持断点续跑） |
| 04 | [`04_vlm_lora_finetune.ipynb`](notebooks/04_vlm_lora_finetune.ipynb) | T4 / L4 GPU | 在 7,608 张截图上执行目标回复区 `-100` 掩码 LoRA 微调（每轮 `val` 早停选优）并在 884 测试集评测 |
| 05 | [`05_eval_and_visualize.ipynb`](notebooks/05_eval_and_visualize.ipynb) | CPU（约 10 s） | 汇总五组方案主表、OCR 误差拆分表与全部高清分析图表至 `results/` |
| 06 | [`06_web_demo.ipynb`](notebooks/06_web_demo.ipynb) | T4 GPU | 一键启动适老化 Gradio 网页并生成 72 小时公网体验链接（课堂演示备用） |

**一键重生成网络结构图、技术报告与汇报 PPT**：
```bash
python scripts/build_arch_diagrams.py   # 绘制 n-gram / DistilBERT / Qwen2.5-VL+LoRA 三张网络结构图
python scripts/build_report.py          # 由 docs/CheckWithUs_技术报告.md 与图表生成 15 页 PDF & DOCX
python scripts/build_pptx.py            # 生成 13 页经典学术蓝白风可编辑 PPTX
```

---

## 五、 仓库目录结构

```text
DL_group_homework/
├── README.md                              # 项目总览、核心实验结论、6 人分工与复现导航（本文件）
├── .gitignore                             # 放行 data/raw/*.csv 与 checkpoints/ngram/，屏蔽大体积截图与权重
├── requirements.txt                       # 本地与 Colab 运行依赖清单
├── configs/
│   └── project_config.yaml                # 全项目统一超参数、截图渲染参数与模型配置
├── deliverables/                          # 【最终提交物】可直接上传课程平台
│   ├── CheckWithUs_技术报告.md            # Markdown 版技术报告（与 PDF/DOCX 完全同步，含全部 8 张插图链接）
│   ├── CheckWithUs_技术报告.pdf           # 15 页精排版技术报告（6 章均衡排版，含 8 张图表）
│   ├── CheckWithUs_技术报告.docx          # 自包含嵌入全部 8 张高清插图的 Word 版技术报告
│   ├── CheckWithUs_课堂汇报.pptx          # 14 页 16:9 经典学术蓝白风可编辑汇报幻灯片
│   └── CheckWithUs_课堂汇报.pdf           # 汇报幻灯片 PDF 预览版
├── docs/                                  # 报告源码、汇报讲稿、模型结构详解与项目管理文档
│   ├── CheckWithUs_技术报告.md            # 技术报告完整 Markdown 源码（6 章 + 成员分工）
│   ├── CheckWithUs_项目全流程技术文档.md  # 按推进顺序串联的完整技术文档（含原论文结构图）
│   ├── CheckWithUs_10分钟汇报讲稿与QA.md  # 严格对齐 13 页 PPT 与 6 人分工的 9 分 30 秒讲稿与 9 道答辩 Q&A
│   ├── 模型网络结构与微调详解.md          # n-gram / DistilBERT / Qwen2.5-VL 网络结构图与微调参数详解
│   ├── figures/                           # 原论文官方图 (official/) 与 n-gram / DistilBERT / VLM 三张网络结构图
│   ├── task_checklist.md                  # 项目验收清单（已同步全部完成状态与 6 人分工）
│   ├── project_plan.md                    # 项目实施方案与 6 人均衡分工说明
│   └── report_template.md                 # 课程大作业技术报告 6 章节标准大纲
├── notebooks/                             # 按 01~06 顺序运行的 Google Colab Notebook
│   ├── 01_data_and_screenshots.ipynb
│   ├── 02_baselines_and_ocr.ipynb
│   ├── 03_vlm_zeroshot.ipynb
│   ├── 04_vlm_lora_finetune.ipynb
│   ├── 05_eval_and_visualize.ipynb
│   └── 06_web_demo.ipynb
├── scripts/                               # 自动化文档、架构图与幻灯片构建脚本
│   ├── build_arch_diagrams.py             # 自动生成 n-gram / DistilBERT / Qwen2.5-VL+LoRA 网络结构图
│   ├── build_report.py                    # Markdown -> 带内嵌图 HTML -> PDF / DOCX
│   └── build_pptx.py                      # OpenXML 编程生成 13 页学术蓝白风可编辑 PPTX
├── src/                                   # 模块化核心 Python 源码（含各子目录详细原理 README）
│   ├── README.md                          # 核心源码总览与端到端技术链路导航
│   ├── data/
│   │   ├── README.md                      # 确定性防泄漏截图原理与 V1→V2 精简短语监督构造详解
│   │   ├── download_data.py               # 拉取官方 train/val/test/probe.csv 并写入 sample_id
│   │   ├── render_screenshots.py          # SHA-256 确定性多主题手机短信截图批量渲染
│   │   └── build_vlm_dataset.py           # 原文精简短语抽取器与 VLM 微调 JSONL 构建
│   ├── baselines/
│   │   ├── README.md                      # 特征哈希 n-gram、DistilBERT 微调/温度校准与 OCR 流水线原理
│   │   ├── train_ngram.py                 # 复现 Char/Word n-gram + 逻辑回归
│   │   ├── train_distilbert.py            # 复现 DistilBERT 二分类微调 + 温度缩放校准
│   │   └── run_ocr_distilbert.py          # EasyOCR + DistilBERT 两阶段截图流水线
│   ├── vlm/
│   │   ├── README.md                      # Qwen2.5-VL 架构、LoRA 策略、回复区 -100 监督与工程细节详解
│   │   ├── prompts.py                     # 统一精简证据 Prompt 模板与稳健 JSON 解析器
│   │   ├── infer_vlm.py                   # Qwen2.5-VL 零样本 / LoRA 推理（支持断点续跑）
│   │   ├── train_vlm_lora.py              # 目标回复区 -100 掩码 LoRA 微调（支持断点续训与每轮早停）
│   │   ├── eval_epoch_val.py              # 跨轮次验证集统一盲测早停评估脚本
│   │   └── train_epoch5_t4.py             # V1 5 轮过拟合拐点验证续训脚本
│   ├── eval/
│   │   ├── README.md                      # 统一评测口径、四象限 OCR 误差拆分与 VLM 挽回率原理
│   │   ├── error_attribution.py           # 原始文本 vs OCR 截图误差拆分与 VLM 挽回率统计
│   │   └── summarize_all.py               # 汇总五组方案主表并绘制全部高清对比图表
│   └── utils/
│       ├── download_release_artifacts.py  # 免鉴权一键拉取 GitHub Release v1.0-artifacts 资产
│       ├── github_sync.py                 # Colab 到 GitHub 安全同步工具
│       ├── metrics.py                     # 统一指标计算（诈骗召回率 / 正常误报率 / F1 / 分类型召回）
│       └── paths.py                       # 统一管理代码目录与 Google Drive 存储路径
├── web/                                   # 适老化多模态防诈 Web 应用
│   ├── app.py                             # 本地 / Colab Gradio 主程序
│   ├── README.md                          # 网页端功能、标答核验、原始输出与运行说明
│   ├── examples/                          # 9 张来自测试集的代表性截图样例（6 诈骗 + 3 正常）
│   └── hf_space/                          # Hugging Face Space 线上代码目录
├── results/                               # 全部轻量化实验数据与高清图表（已入 Git）
│   ├── summary_table.md / .csv            # 五组方案总对比表
│   ├── metrics/                           # 10 份完整评测、训练日志、消融与误差拆分 JSON
│   └── figures/                           # 6 张高清 PNG 图表（指标/混淆矩阵/分类型/误差归因/训练曲线/网页）
├── data/                                  # 原始 CSV 已入 Git；截图与中间 JSONL 外置管理
│   ├── README.md                          # 数据划分、Release 下载与全量重渲染指南
│   └── raw/{train,val,test,probe}.csv     # 官方防泄漏文本数据集（约 2.2 MB，已跟踪）
└── checkpoints/                           # 轻量 n-gram 已入 Git；深度权重双通道公开托管
    ├── README.md                          # 权重说明、GitHub Release / HF Hub 下载与重训指南
    └── ngram/{ngram_model.pt,ngram_meta.json} # 约 1.1 MB 轻量端侧权重（已跟踪）
```

---

## 六、 GitHub Release (`v1.0-artifacts`) 资产清单

为避免大体积二进制权重塞爆 Git 历史，同时确保任意读者**零门槛免 Token 一键复现**，本项目在 [Release `v1.0-artifacts`](https://github.com/primeszml/DL_group_homework/releases/tag/v1.0-artifacts) 与 [Hugging Face Hub](https://huggingface.co/brightml/checkwithus-checkpoints) 同步托管以下资产：

| 资产包名称 | 体积 | 解压目标路径 | 内容说明 |
| :--- | :---: | :--- | :--- |
| `vlm_lora_best_epoch2.zip` | ~135 MB | `checkpoints/vlm_lora/` | `Qwen2.5-VL-3B` LoRA **V2 精简短语最优第 2 轮**（线上同款） |
| `distilbert_checkpoint.zip` | ~236 MB | `checkpoints/distilbert/` | 微调 `DistilBERT` 权重、分词器及温度校准元数据 |
| `test_screenshots_884.zip` | ~13 MB | `data/images/test/` | 全组统一评测的 884 张真实短信多风格截图 |

---

## 七、 参考开源项目与基础模型

- 官方选题参考仓库：[builtbyd3v/checkwithus](https://github.com/builtbyd3v/checkwithus)
- 开源多模态基座：[Qwen/Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct)
- 专用文本分类基座：[distilbert/distilbert-base-uncased](https://huggingface.co/distilbert/distilbert-base-uncased)
- 开源 OCR 引擎：[JaidedAI/EasyOCR](https://github.com/JaidedAI/EasyOCR)
