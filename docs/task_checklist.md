# Check With Us（诈骗信息识别）大作业验收任务清单

> 说明：本清单严格对齐课程题库要求与最终交付物。截至当前版本，**全部研发实验、误差归因、在线系统部署、6 人均衡报告与 13 页学术蓝白 PPT 均已完成并定稿**，仅余提交前最后一项人工环节（课堂汇报演练与课程平台上传终检）。

---

## 一、 选题背景与产品调研（章力文、刘沛岩）
- [x] **选题背景与核心需求梳理**：梳理老年人面临的冒充银行、冒充快递、冒充亲友/官方与中奖三类高发诈骗，明确「较高召回率、较低误报率、截图直接识别、原图短语依据」四项核心目标（见 [`docs/CheckWithUs_技术报告.md`](CheckWithUs_技术报告.md) 第 1 章与 PPT P02）。
- [x] **现有防诈产品横向调研**：对比国家反诈中心 App、iOS/Android 系统自带短信过滤、Truecaller 与原开源项目 `Check With Us` 四类代表方案，并提出四维度改进设计（见报告第 2 章与 PPT P04–P05）。

## 二、 数据集准备与手机截图基准（章力文）
- [x] **获取并核验公开短信数据**：拉取 `builtbyd3v/checkwithus` 的 `ml/data/` 并写入全局唯一主键 `sample_id`，核验严格划分（`train` 7,608 / `val` 854 真实 / `test` 884 真实 / `probe` 85），原始 CSV 已入库 [`data/raw/`](../data/README.md)（脚本：[`src/data/download_data.py`](../src/data/download_data.py)）。
- [x] **确定性渲染多风格手机截图**：基于 `SHA-256(seed:sample_id)` 批量渲染全部 9,346 张 iOS 浅色/深色与 Android 浅色手机截图（界面主题、发件号与时间独立于真实标签采样，严防视觉泄漏），884 张统一测试截图已发布至 GitHub Release `v1.0-artifacts`（脚本：[`src/data/render_screenshots.py`](../src/data/render_screenshots.py)）。
- [x] **构造 VLM 监督微调数据**：完成 V1（整句引用）与 V2（按链接/金额/威胁/诱导/机构提取 2～4 条原图短语）两版 JSONL 监督集构造（脚本：[`src/data/build_vlm_dataset.py`](../src/data/build_vlm_dataset.py)）。
- [x] **编写统一评测脚本**：固化统一指标计算模块，自动输出诈骗召回率、正常误报率、精确率、F1、准确率、分诈骗类型召回率与混淆矩阵（脚本：[`src/utils/metrics.py`](../src/utils/metrics.py)）。

## 三、 纯文本基线与两阶段 OCR 误差归因（李欣怡、鞠牧言）
- [x] **搭建运行环境与配置**：固化 PyTorch / Transformers / PEFT / EasyOCR / Gradio 完整依赖与超参数配置（[`requirements.txt`](../requirements.txt)、[`configs/project_config.yaml`](../configs/project_config.yaml)）。
- [x] **复现 `n-gram + 逻辑回归`（原始文本）**：复现字符 3/4/5-gram 与词 1/2-gram FNV-1a 特征哈希 + 线性分类器（约 1.1 MB 权重已入库 [`checkpoints/ngram/`](../checkpoints/README.md)），测试集召回 **95.97% / 误报 2.36% / F1 95.01%**，并完成 `test_00105` OCR 失效实测与网络结构图绘制（[`results/metrics/ngram_text_eval.json`](../results/metrics/ngram_text_eval.json)）。
- [x] **复现 `DistilBERT` 微调与温度缩放校准（原始文本）**：完成 2 轮全量微调与验证集温度缩放（`T = 1.4072`、期望校准误差 `0.0160`、阈值 `0.8436`），测试集召回 **93.15% / 误报 1.26% / 精确率 96.65% / F1 94.87%**（[`results/metrics/distilbert_text_eval.json`](../results/metrics/distilbert_text_eval.json)）。
- [x] **搭建 `EasyOCR + DistilBERT` 两阶段截图方案**：使用 EasyOCR 提取 884 张测试截图文字并沿用完全相同的分类器与阈值，测试集召回 **85.89% / 误报 0.16% / F1 92.21%**（[`results/metrics/ocr_distilbert_eval.json`](../results/metrics/ocr_distilbert_eval.json)）。
- [x] **原始文本 vs OCR 误差拆分**：逐条比对纯文本 25 错（17 漏报 + 8 误报）与 OCR 截图 36 错（35 漏报 + 1 误报）——**17 条（47.22%）为分类器自身固有错误，19 条（52.78%）为纯 OCR 字符畸变引入（全部为高危诈骗漏报，0 误报；另有 8 条偶发翻对含 1 条漏报，故 17 − 1 + 19 = 35）**（[`results/metrics/error_attribution.json`](../results/metrics/error_attribution.json)、[`ocr_error_examples.json`](../results/metrics/ocr_error_examples.json)）。

## 四、 VLM 零样本推理与 LoRA 微调实验（吴泽全）
- [x] **选定开源视觉语言基座**：统一选用 `Qwen/Qwen2.5-VL-3B-Instruct`，零样本与微调严格控制同一底座与同一批 884 张测试截图。
- [x] **零样本 VLM 截图推理**：完成统一提示词与三级稳健 JSON 解析器（[`src/vlm/prompts.py`](../src/vlm/prompts.py)），在 884 张测试截图上实测召回 **75.81% / 误报 25.63% / F1 62.77%**（[`results/metrics/vlm_zeroshot_eval.json`](../results/metrics/vlm_zeroshot_eval.json)）。
- [x] **LoRA 参数高效微调与消融**：
  - [x] 实现仅在目标 JSON 回复及结束符区间计算交叉熵损失（前缀与补齐位标签置 `-100`）的 LoRA 训练脚本（[`src/vlm/train_vlm_lora.py`](../src/vlm/train_vlm_lora.py)）。
  - [x] 完成 **V1 整句引用 5 轮消融**（第 2 轮最优，验证集 F1 96.00%，测试集 **F1 95.28% / 召回 97.58% / 误报 2.83%**，[`results/metrics/epoch_ablation.json`](../results/metrics/epoch_ablation.json)）与 **V2 精简短语 3 轮微调**（第 2 轮最优，验证集 F1 95.91%，[`results/metrics/vlm_lora_train_log.json`](../results/metrics/vlm_lora_train_log.json)）。
  - [x] 完成 V2 最优第 2 轮 884 测试集盲测：召回 **93.15% / 误报 1.89% / 精确率 95.06% / F1 94.09%**，微调 VLM 挽回 **18/19（94.74%）** OCR 漏报，验证耗时提速约 **3×**（[`results/metrics/vlm_lora_eval.json`](../results/metrics/vlm_lora_eval.json)、[`vlm_lora_examples.json`](../results/metrics/vlm_lora_examples.json)）。

## 五、 效果评测、在线网页系统与最终交付（朱明亮及全组）
- [x] **汇总全组对比主表与高清图表**：输出五组方案主表（[`results/summary_table.md`](../results/summary_table.md)、[`results/summary_table.csv`](../results/summary_table.csv)）、3 张网络结构图（[`docs/figures/`](figures/)）与 6 张论文级分析图表（[`results/figures/`](../results/figures/)）。
- [x] **开发并上线适老化多模态防诈网页**：基于 Gradio 上线 [`web/app.py`](../web/app.py) 与 Hugging Face Space（https://huggingface.co/spaces/brightml/check-with-us ），支持截图单测、**四模型同图对比**（`OCR + n-gram` / `OCR + DistilBERT` / `Zero-shot VLM` / `LoRA VLM v2`）、**纯文本双模型并行检测**、**样例真实标答自动核验**与**模型原始输出透明展示**；采用单底座共享 `PeftModel` + `disable_adapter()` 避免双份显存占用。
- [x] **双通道公开托管权重与测试截图**：GitHub Release [`v1.0-artifacts`](https://github.com/primeszml/DL_group_homework/releases/tag/v1.0-artifacts) + Hugging Face [`brightml/checkwithus-checkpoints`](https://huggingface.co/brightml/checkwithus-checkpoints) + 课堂演示备用 [`notebooks/06_web_demo.ipynb`](../notebooks/06_web_demo.ipynb)。
- [x] **完成 6 章均衡技术报告（含 6 位真实成员分工）**：完成 Markdown 版（[`deliverables/CheckWithUs_技术报告.md`](../deliverables/CheckWithUs_技术报告.md) 与源码 [`docs/CheckWithUs_技术报告.md`](CheckWithUs_技术报告.md)）、15 页精排版 PDF（[`deliverables/CheckWithUs_技术报告.pdf`](../deliverables/CheckWithUs_技术报告.pdf)）与嵌入全部 8 张高清插图的 DOCX（[`deliverables/CheckWithUs_技术报告.docx`](../deliverables/CheckWithUs_技术报告.docx)）。
- [x] **完成 13 页学术蓝白 PPT 与逐页讲稿**：定稿可编辑 PPTX（[`deliverables/CheckWithUs_课堂汇报.pptx`](../deliverables/CheckWithUs_课堂汇报.pptx)）、PDF 预览版（[`deliverables/CheckWithUs_课堂汇报.pdf`](../deliverables/CheckWithUs_课堂汇报.pdf)）及严格对齐 13 页与 6 人分工的 9 分 30 秒讲稿与 Q&A（[`docs/CheckWithUs_10分钟汇报讲稿与QA.md`](CheckWithUs_10分钟汇报讲稿与QA.md)）。
- [ ] **10 分钟课堂汇报演练与课程平台上传终检**：按讲稿掐表试讲控制在 9 分 30 秒以内，上传最终版技术报告（PDF/DOCX）与 PPTX 至课程平台并确认在线网页可正常访问。
