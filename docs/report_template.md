# 深度学习基础课程大作业技术报告模板

> **题目**：Check With Us — 面向老年人与家属的诈骗信息识别  
> **组员（5人）**：（填写姓名与学号）  
> **代码仓库**：https://github.com/primeszml/DL_group_homework  
> **APP / 网页体验链接**：（填写 Colab Gradio 演示链接 / Hugging Face Spaces 链接或本地运行方式）

---

## 1. 选题背景与意义
- 老年人面临的高频短信诈骗场景（冒充银行、冒充快递、冒充亲友/熟人）。
- 核心需求矛盾：既要高**诈骗召回率**（避免漏报导致财产损失），又要极低的**正常信息误报率**（避免拦截正常验证码、快递通知导致老人弃用）。
- 进阶真实场景：老年人更习惯直接截取短信或聊天截图发给子女协助判断，需要支持端到端识图并给出**图中支持判断的关键文字**。

## 2. 现有产品调研
| 产品 / 项目 | 目标人群 | 核心技术/机制 | 优点 | 局限性 |
| :--- | :--- | :--- | :--- | :--- |
| 国家反诈中心 App | 广大民众 | 号码库匹配 + 风险网址拦截 | 权威性强、预警全面 | 偏重黑名单与来电拦截，对新型截图话术缺少解释 |
| 手机系统自带短信过滤 | 普通用户 | 本地规则 / 轻量统计模型 | 延迟低、隐私保护好 | 难以处理复杂聊天截图，误报正常通知时缺乏理由 |
| Truecaller 等海外工具 | 海外用户 | 众包标记 + 号码声誉库 | 陌生号码识别覆盖广 | 依赖号码库，换号/新号诈骗易漏报 |
| 原项目 Check With Us | 老年人及家属 | `n-gram + LR` / `DistilBERT` + 家属协同 | 贴合老人-家属场景，注重低误报 | 原仓库仅处理纯英文文本，暂不支持端到端截图识图与证据提取 |

## 3. 传统深度学习方法技术路线
### 3.1 数据集与短信截图构建
- 官方数据集统计：训练 7,608 条（含合成样本）、验证 854 条（100% 真实文本）、测试 884 条（100% 真实文本），来源包括 Mendeley、NCSU、UCI 等。
- 短信截图渲染管线：按 `sample_id` 确定性生成与原始文本一一对应的手机短信截图（`src/data/render_screenshots.py`），确保后续 `OCR+DistilBERT`、零样本 VLM、微调 VLM 在**完全同一批 884 张截图**上公平对比。

### 3.2 传统对照与专用模型复现
- **传统对照（`n-gram + 逻辑回归`）**：字符 3/4/5-gram 与词 1/2-gram FNV-1a 哈希特征 + 逻辑回归（`src/baselines/train_ngram.py`），验证集按 97% 召回率标定阈值。说明原手机端因扩展内存受限最终部署该轻量模型的原因。
- **专用深度学习模型（`DistilBERT`）**：`distilbert-base-uncased` 二分类微调 + 验证集温度缩放（Temperature Scaling）与阈值标定（`src/baselines/train_distilbert.py`）。
- **截图两阶段流水线（`OCR + DistilBERT`）**：使用 EasyOCR 提取测试截图文字后送入同一微调 `DistilBERT` 模型（`src/baselines/run_ocr_distilbert.py`）。

## 4. 基于 VLM 的技术路线
### 4.1 开源 VLM 选型与零样本推理
- 基座模型：`Qwen2.5-VL-3B-Instruct`（直接读取短信/聊天截图）。
- 结构化 Prompt 设计（`src/vlm/prompts.py`）：同时输出 `label`（诈骗判断）与 `evidence`（图中支持判断的原文字句）。

### 4.2 截图 + 标签 LoRA 微调
- 指令数据构建（`src/data/build_vlm_dataset.py`）：利用训练截图（7,608 张）、分类标签与图中支持判断原文构建 `vlm_train.jsonl`。
- LoRA / QLoRA 微调配置（`src/vlm/train_vlm_lora.py`）：超参数（rank、alpha、learning rate、epochs、masking prompt tokens 为 `-100`）、Colab GPU 训练耗时与 Loss 收敛曲线分析。

## 5. 效果评测
### 5.1 核心对比结果总表
> （直接粘贴 `results/summary_table.md` 生成的表格，并插入 `results/figures/metrics_comparison.png` 与 `confusion_matrices.png`）

| 模型方法 | 输入模态 | 样本数 | 诈骗召回率 (Recall ↑) | 正常信息误报率 (FPR ↓) | Precision ↑ | F1 ↑ | 输出支持文字 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| n-gram + LR | 原始文本 | 884 | - | - | - | - | 否 |
| DistilBERT | 原始文本 | 884 | - | - | - | - | 否 |
| OCR + DistilBERT | 短信截图 | 884 | - | - | - | - | 否 |
| 零样本 VLM | 短信截图 | 884 | - | - | - | - | 是 |
| LoRA 微调 VLM | 短信截图 | 884 | - | - | - | - | 是 |

### 5.2 原始文本 vs 截图 OCR 错误归因分析
> （引用 `results/metrics/error_attribution.json` 与 `results/figures/error_attribution.png`）
- 区分 **分类模型本身错误**（原始文本已判错）与 **OCR 引入的识别错误**（原始文本判对、OCR 后判错）。
- 展示典型 OCR 错字导致误判的样本对比，并说明端到端微调 VLM 对这类样本的挽回效果。

### 5.3 典型案例可视化（含图中支持判断文字）
- 展示 3～4 组典型短信截图（冒充银行、冒充快递、冒充亲友、正常通知），对比不同模型的判断结果与 VLM 输出的支撑文字。

## 6. APP/网页展示与成员分工
### 6.1 适老化防诈网页介绍与访问方式
- 网页访问链接 / 运行方式说明（`web/app.py` / `notebooks/06_web_demo.ipynb`）。
- 附网页核心功能截图（文本输入检测界面、截图上传高亮证据文字界面）。

### 6.2 成员分工明细
| 成员姓名 | 学号 | 负责模块与具体贡献 | 贡献占比 |
| :--- | :--- | :--- | :---: |
| 成员 1 | | | 20% |
| 成员 2 | | | 20% |
| 成员 3 | | | 20% |
| 成员 4 | | | 20% |
| 成员 5 | | | 20% |
