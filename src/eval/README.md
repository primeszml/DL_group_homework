# `src/eval/` — 统一评测指标、OCR vs 分类器误差解耦与图表汇总

本目录与 [`src/utils/metrics.py`](../utils/metrics.py) 共同构成全项目的统一评测与分析引擎，确保全部 5 组方案（及 v1/v2 消融对照）在完全同一批 **884 条真实测试样本**上采用严格一致的统计口径。

---

## 一、 统一评测指标口径（[`src/utils/metrics.py`](../utils/metrics.py)）

所有基线与 VLM 推理脚本统一调用 `compute_binary_metrics(y_true, y_pred, scam_types)`，以 `scam = 1`（正类）、`legit = 0`（负类）计算：
- **诈骗召回率（Scam Recall ↑）**：$\text{Recall} = \frac{TP}{TP + FN}$（核心防漏报指标，直接决定老年人是否错过高危诈骗预警）
- **正常信息误报率（Legit FPR ↓）**：$\text{FPR} = \frac{FP}{FP + TN}$（核心防误拦指标，避免频繁误拦正常验证码/通知导致老人卸载）
- **精确率（Precision ↑）**、**F1-Score ↑**、**Accuracy ↑** 与完整混淆矩阵 `(TP, FP, TN, FN)`
- **分诈骗类型细粒度召回率（`recall_by_type`）**：逐类统计测试集 7 类诈骗（`bank_alert`、`delivery`、`gift_card`、`impostor`、`investment`、`other`、`prize`）的独立召回率
- **结构化合规率（`valid_json_rate`）**：VLM 专属指标，衡量严格 JSON 解析一次通过率

---

## 二、 原始文本 vs OCR 截图误差解耦原理（[`error_attribution.py`](error_attribution.py)）

针对课程题库核心评测要求「**另测原始文本，区分 OCR 与分类错误**」，本脚本以 `sample_id` 内连接同一套 `DistilBERT` 权重（同温度 `T=1.4072`、同阈值 `thr=0.8436`）在**原始文本**与 **EasyOCR 截图识别文本**上的逐条预测，将全部 884 条测试样本严格划分为四个互斥象限：

| 象限分类 | 判定条件 | 884 测试集实测数 | 工程含义 |
| :--- | :--- | :---: | :--- |
| `both_correct` | 原始文本对 ∧ OCR 截图对 | **833** | 两阶段流水线正确保留了语义特征 |
| `classifier_intrinsic_errors` | 原始文本错 ∧ OCR 截图错 | **20**（占 OCR 总错 **47.62%**） | 分类模型本身的语义判别局限 |
| **`ocr_induced_errors`** | **原始文本对 ∧ OCR 截图错** | **22**（占 OCR 总错 **52.38%**） | **纯 OCR 字符畸变引入的级联退化（且 22/22 全为高危诈骗漏报，0 误报！）** |
| `ocr_lucky_flips` | 原始文本错 ∧ OCR 截图偶发对 | **9** | 极少数噪声巧合翻转 |

### 端到端 VLM 挽回率统计（`vlm_rescue_on_ocr_errors`）
在锁定上述 **22 条纯 OCR 引入漏报样本**后，自动关联 `pred_vlm_zeroshot_test.csv` 与 `pred_vlm_lora_test.csv` 计算端到端直接读图的挽回比例：
- **Zero-shot VLM**：挽回 **17 / 22（77.27%）**
- **LoRA VLM v2（线上部署版）**：挽回 **21 / 22（95.45%）**

同时导出典型错例对照（含原始文本、畸变后 OCR 文本及概率骤降记录，如 `test_00105` 概率从 `0.954` 暴跌至 `0.124`）至 [`results/metrics/ocr_error_examples.json`](../../results/metrics/ocr_error_examples.json)。

---

## 三、 汇总总表与论文级可视化（[`summarize_all.py`](summarize_all.py)）

读取 `results/metrics/` 下全部轻量 JSON，自动输出：
- 汇总主表：[`results/summary_table.md`](../../results/summary_table.md) 与 [`results/summary_table.csv`](../../results/summary_table.csv)
- 论文与 PPT 高清图表（`results/figures/`）：
  - `metrics_comparison.png`（五组方案 Scam Recall / F1 / FPR 双子图对比）
  - `confusion_matrices.png`（五组方案混淆矩阵并排对照）
  - `per_type_recall.png`（7 类诈骗细粒度召回率热力/柱状对比）
  - `error_attribution.png`（OCR vs 分类器误差拆分与 VLM 挽回率）
  - `lora_training_curve.png`（LoRA 训练 Loss 与跨 Epoch 真实 `val` F1 饱和曲线）

### 复现命令
```bash
python -m src.eval.error_attribution
python -m src.eval.summarize_all
```
