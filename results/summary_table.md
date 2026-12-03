# Check With Us 实验结果汇总表（Test Set）

| 模型方法 | 输入模态 | 样本数 | 诈骗召回率 (Recall ↑) | 正常信息误报率 (FPR ↓) | Precision ↑ | F1 ↑ | Accuracy ↑ | 输出支持文字 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| n-gram + LR | Raw Text | 884 | 0.9597 | 0.0236 | 0.9407 | 0.9501 | 0.9717 | No |
| DistilBERT | Raw Text | 884 | 0.9194 | 0.0142 | 0.9620 | 0.9402 | 0.9672 | No |
| OCR + DistilBERT | Screenshot | 884 | 0.8347 | 0.0000 | 1.0000 | 0.9099 | 0.9536 | No |
| Zero-shot VLM | Screenshot | 884 | 0.7581 | 0.2563 | 0.5356 | 0.6277 | 0.7477 | Yes |
| LoRA VLM | Screenshot | 884 | 0.9597 | 0.0393 | 0.9049 | 0.9315 | 0.9604 | Yes |

## 原始文本 vs 截图 OCR 误差拆分
- 原始文本 DistilBERT 总错误数：**29**
- 截图 OCR + DistilBERT 总错误数：**41**
  - 其中分类模型本身错误：**20**（占比 48.8%）
  - 其中 OCR 引入的错误：**21**（占比 51.2%）
- 端到端 VLM 在 OCR 错误样本上的挽回情况：`{'lora': {'ocr_induced_evaluated': 21, 'rescued_by_vlm': 19, 'rescue_rate': 0.9048}}`
