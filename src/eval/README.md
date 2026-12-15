# `src/eval/` — 统一评测指标、OCR 误差拆分与图表汇总

本目录与 [`src/utils/metrics.py`](../utils/metrics.py) 共同构成全项目的统一评测与可视化模块，确保五组方案（及 V1/V2 对照）在完全同一批 **884 条真实测试样本**上采用一致的统计口径。

---

## 一、 统一评测指标口径（[`src/utils/metrics.py`](../utils/metrics.py)）

所有基线与 VLM 推理脚本统一调用 `compute_binary_metrics(y_true, y_pred, scam_types)`，以 `scam = 1`（正类）、`legit = 0`（负类）计算：
- **诈骗召回率（Scam Recall ↑）**：$\text{Recall} = \frac{TP}{TP + FN}$（衡量高危诈骗漏报控制能力）
- **正常信息误报率（Legit FPR ↓）**：$\text{FPR} = \frac{FP}{FP + TN}$（衡量正常短信误拦控制能力）
- **精确率（Precision ↑）**、**F1 ↑**、**准确率（Accuracy ↑）** 与完整混淆矩阵 `(TP, FP, TN, FN)`
- **分诈骗类别召回率（`recall_by_type`）**：逐类统计测试集各诈骗子类的独立召回率
- **结构化解析通过率（`valid_json_rate`）**：统计 VLM 输出严格通过 JSON 解析的比例

---

## 二、 原始文本 vs OCR 截图误差拆分（[`error_attribution.py`](error_attribution.py)）

针对课程要求「另测原始文本，区分 OCR 与分类错误」，本脚本按 `sample_id` 关联同一套 `DistilBERT` 权重（同温度 `T=1.4072`、同阈值 `thr=0.8436`）在**原始文本**与 **EasyOCR 截图识别文本**上的逐条预测，将全部 884 条测试样本划分为四个互斥象限：

| 象限分类 | 判定条件 | 884 测试集样本数 | 工程含义 |
| :--- | :--- | :---: | :--- |
| `both_correct` | 原始文本对 ∧ OCR 截图对 | **833** | 两阶段方案正确保留了关键特征 |
| `classifier_intrinsic_errors` | 原始文本错 ∧ OCR 截图错 | **20**（占 OCR 总错 **47.62%**） | 分类模型自身的固有语义错误 |
| **`ocr_induced_errors`** | **原始文本对 ∧ OCR 截图错** | **22**（占 OCR 总错 **52.38%**） | **纯 OCR 字符畸变引入的错误（22/22 全部为高危诈骗漏报，0 误报）** |
| `ocr_lucky_flips` | 原始文本错 ∧ OCR 截图偶发对 | **9** | 少数噪声导致的偶发翻转 |

### 端到端 VLM 挽回率统计（`vlm_rescue_on_ocr_errors`）
在锁定上述 **22 条纯 OCR 引入漏报样本**后，自动关联 `pred_vlm_zeroshot_test.csv` 与 `pred_vlm_lora_test.csv` 统计直接读图的挽回比例：
- **Zero-shot VLM**：挽回 **17 / 22（77.27%）**
- **LoRA VLM v2（线上部署版）**：挽回 **21 / 22（95.45%）**

同时导出典型畸变案例（含原文、OCR 畸变文本与概率变化，如 `test_00105` 概率由 `95.38%` 降至 `12.38%`）至 [`results/metrics/ocr_error_examples.json`](../../results/metrics/ocr_error_examples.json)。

---

## 三、 汇总总表与高清图表（[`summarize_all.py`](summarize_all.py)）

读取 `results/metrics/` 下全部 JSON，自动输出：
- 汇总主表：[`results/summary_table.md`](../../results/summary_table.md) 与 [`results/summary_table.csv`](../../results/summary_table.csv)
- 高清分析图表（`results/figures/`）：
  - `metrics_comparison.png`（五组方案召回率 / F1 / 误报率对比）
  - `confusion_matrices.png`（五组方案混淆矩阵并排对照）
  - `per_type_recall.png`（分诈骗类别测试集召回率对比）
  - `error_attribution.png`（OCR 错误 vs 分类器固有错误拆分）
  - `lora_training_curve.png`（LoRA 多轮训练损失与真实验证 F1 曲线）

### 复现命令
```bash
python -m src.eval.error_attribution
python -m src.eval.summarize_all
```
