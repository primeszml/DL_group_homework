# Check With Us（诈骗信息识别）大作业验收任务清单

> 说明：本清单严格对齐课程题库参考方案与交付要求。截至最终定稿，**全部核心研发、评测、部署与文档排版任务均已完成**，仅余提交前最后 2 项人工环节（补填 5 位成员真实姓名/学号、掐表演练并上传课程平台）。

---

## 一、 需求与产品调研
- [x] **选题背景与痛点梳理**：梳理老年群体面临的冒充银行、快递滞留、冒充亲友/中奖三大诈骗场景，明确「高召回 × 低误报 × 截图直读可解释」三重矛盾（见 [`docs/CheckWithUs_技术报告.md`](CheckWithUs_技术报告.md) 第 1 章）。
- [x] **现有产品调研**：系统对比国家反诈中心 App、iOS/Android 系统短信过滤、Truecaller 与原开源项目 `Check With Us` 四类代表方案的能力边界，整理成结构化对比表（见报告第 2 章 & PPT P3）。

## 二、 数据集准备与短信截图构造
- [x] **获取并核验官方文本数据**：拉取 `builtbyd3v/checkwithus` 的 `ml/data/` 并写入唯一 `sample_id`，核验防泄漏划分（`train` 7,608 / `val` 854 真实 / `test` 884 真实 / `probe`），原始 CSV 已入库 [`data/raw/`](../data/README.md)（脚本：[`src/data/download_data.py`](../src/data/download_data.py)）。
- [x] **批量生成短信/聊天截图数据集**：基于 `SHA-256(seed:sample_id)` 确定性渲染全部 9,346 张 iOS 浅色/深色与 Android 浅色手机截图（视觉样式与标签严格统计独立），884 张统一测试截图已打包发布至 GitHub Release `v1.0-artifacts`（脚本：[`src/data/render_screenshots.py`](../src/data/render_screenshots.py)）。
- [x] **构造 VLM 微调标签数据**：构建 v2 五级优先级原文短语抽取器，将 `train / val / test` 构造为 100% 原文零幻觉的精简高危短语指令微调 JSONL（脚本：[`src/data/build_vlm_dataset.py`](../src/data/build_vlm_dataset.py)）。
- [x] **编写统一评测脚本**：固化统一指标计算模块，自动输出 **Scam Recall**、**Legit FPR**、**Precision**、**F1**、**Accuracy**、分诈骗类型召回率与混淆矩阵（脚本：[`src/utils/metrics.py`](../src/utils/metrics.py)）。

## 三、 传统方法与专用深度学习基线复现
- [x] **搭建基线运行环境**：配置 PyTorch / Transformers / PEFT / EasyOCR / Gradio 完整依赖清单（见 [`requirements.txt`](../requirements.txt) 与 [`configs/project_config.yaml`](../configs/project_config.yaml)）。
- [x] **复现传统对照（原始文本）**：复现 `Char/Word n-gram + 逻辑回归`（1 MB 权重已入库 [`checkpoints/ngram/`](../checkpoints/README.md)），Test **Recall 95.97% / FPR 2.36% / F1 95.01%**（[`results/metrics/ngram_text_eval.json`](../results/metrics/ngram_text_eval.json)）。
- [x] **复现专用模型（原始文本）**：复现 `DistilBERT` 微调 + 温度校准（`T = 1.4072`, `ECE = 0.0160`, `thr = 0.8436`），Test **Recall 93.15% / FPR 1.26% / F1 94.87%**（[`results/metrics/distilbert_text_eval.json`](../results/metrics/distilbert_text_eval.json)）。
- [x] **搭建 `OCR + DistilBERT` 截图流水线**：使用 `EasyOCR` 提取 884 张测试截图文字并沿用同一阈值送入 `DistilBERT`，Test **Recall 85.89% / FPR 0.16% / F1 92.21%**（[`results/metrics/ocr_distilbert_eval.json`](../results/metrics/ocr_distilbert_eval.json)）。
- [x] **原始文本 vs OCR 误差归因分析**：逐条解耦 29 条纯文本错误与 42 条 OCR 流水线错误——**20 条（47.62%）为分类器自身错误，22 条（52.38%）为纯 OCR 字符畸变引入（全部为高危漏报，0 误报）**，并摘录 `$6000 → S6000` 等典型错例（[`results/metrics/error_attribution.json`](../results/metrics/error_attribution.json)、[`ocr_error_examples.json`](../results/metrics/ocr_error_examples.json)）。

## 四、 VLM 零样本推理与 LoRA 微调实验
- [x] **选定并部署开源 VLM 环境**：选定统一基座 `Qwen/Qwen2.5-VL-3B-Instruct`，零样本与微调严格控制同一底座与同一 884 测试集。
- [x] **零样本 VLM 截图推理**：
  - [x] 设计统一 Prompt 与稳健 JSON 解析器，固定输出 `label` 与 `evidence`（[`src/vlm/prompts.py`](../src/vlm/prompts.py)）。
  - [x] 验证集调试通过并完成 884 张测试截图全量零样本推理（支持断点续跑）：Test **Recall 75.81% / FPR 25.63% / F1 62.77% / ValidJSON 100.00%**（[`results/metrics/vlm_zeroshot_eval.json`](../results/metrics/vlm_zeroshot_eval.json)）。
- [x] **LoRA 微调 VLM 实验**：
  - [x] 实现单通 `-100` 掩码多模态 LoRA 微调脚本，支持 T4 硬件 `fp16` / L4 `bf16` 自适应与每 100 步 Drive 断点续训（[`src/vlm/train_vlm_lora.py`](../src/vlm/train_vlm_lora.py)）。
  - [x] 完成 **v1 全文引用 5-Epoch 饱和消融**（Best Ep2，Val F1 96.00%，Test **F1 95.28% / Recall 97.58% / FPR 2.83%**，[`results/metrics/epoch_ablation.json`](../results/metrics/epoch_ablation.json)）与 **v2 精简短语 3-Epoch 重训**（Best Ep2，Val F1 95.91%，[`results/metrics/vlm_lora_train_log.json`](../results/metrics/vlm_lora_train_log.json)）。
  - [x] 在 884 张测试截图完成 v2 最优权重推理评测：Test **Recall 93.15% / FPR 1.89% / Precision 95.06% / F1 94.09% / ValidJSON 100.00%**，成功挽回 **21/22（95.45%）** OCR 漏报，推理提速 **3×**（[`results/metrics/vlm_lora_eval.json`](../results/metrics/vlm_lora_eval.json)、[`vlm_lora_examples.json`](../results/metrics/vlm_lora_examples.json)）。

## 五、 效果评测与结果可视化
- [x] **汇总全组核心对比主表**：在同一口径下输出 5 组方案（外加 v1 消融对照）的完整指标总表（[`results/summary_table.md`](../results/summary_table.md)、[`results/summary_table.csv`](../results/summary_table.csv)）。
- [x] **绘制分析图表与案例对比**：自动生成 6 张高清论文级图表存至 [`results/figures/`](../results/figures/)（`metrics_comparison.png`、`confusion_matrices.png`、`per_type_recall.png`、`error_attribution.png`、`lora_training_curve.png`、`web_demo_compare.png`）。

## 六、 APP / 网页系统开发与部署
- [x] **搭建适老化交互界面**：完成高对比度大字号 Gradio 网页端（[`web/app.py`](../web/app.py)），支持截图检测、三模型同图横向对比、粘贴文本检测，前端以醒目胶囊 + 原文标红高亮展示 VLM 原生高危短语。
- [x] **接入模型后端并完成显存优化**：接入 `n-gram`、`DistilBERT`、`EasyOCR + DistilBERT`、`Zero-shot VLM` 与 `LoRA VLM v2`，采用单底座共享 `PeftModel` + `disable_adapter()` 显存复用技术，内置 4 张测试集真实样例截图与 5 条一键体验短信。
- [x] **永久上线与多通道分发**：
  - 永久在线体验（Hugging Face ZeroGPU Space）：https://huggingface.co/spaces/brightml/check-with-us
  - 双通道公开权重托管：GitHub Release [`v1.0-artifacts`](https://github.com/primeszml/DL_group_homework/releases/tag/v1.0-artifacts) + Hugging Face [`brightml/checkwithus-checkpoints`](https://huggingface.co/brightml/checkwithus-checkpoints)
  - 课堂现场演示兜底 Notebook：[`notebooks/06_web_demo.ipynb`](../notebooks/06_web_demo.ipynb)

## 七、 最终交付物撰写与课堂汇报
- [x] **撰写并排版技术报告（6 大必填章节）**：完成完整 Markdown 源码（[`docs/CheckWithUs_技术报告.md`](CheckWithUs_技术报告.md)）及自动化生成的 12 页精排版 PDF（[`deliverables/CheckWithUs_技术报告.pdf`](../deliverables/CheckWithUs_技术报告.pdf)）与自包含嵌入图像的 DOCX（[`deliverables/CheckWithUs_技术报告.docx`](../deliverables/CheckWithUs_技术报告.docx)）。
- [x] **制作 14 页课堂汇报 PPT 与逐字讲稿**：完成可编辑 OpenXML 幻灯片（[`deliverables/CheckWithUs_课堂汇报.pptx`](../deliverables/CheckWithUs_课堂汇报.pptx)）、PDF 预览版（[`deliverables/CheckWithUs_课堂汇报.pdf`](../deliverables/CheckWithUs_课堂汇报.pdf)）以及 9 分 30 秒讲稿与 9 道高频 Q&A（[`docs/CheckWithUs_10分钟汇报讲稿与QA.md`](CheckWithUs_10分钟汇报讲稿与QA.md)）。
- [ ] **填写 5 位组员真实姓名与学号**：将报告与 PPT P1/P14 中的「成员 1～5（待填）」替换为真实成员信息后重新运行 `python scripts/build_report.py && python scripts/build_pptx.py` 导出终版。
- [ ] **10 分钟课堂汇报演练与平台提交终检**：掐表试讲控制在 9 分 30 秒内；提交前核验课程平台已上传技术报告 PDF/DOCX 与 PPTX，且在线网页链接可正常打开。
