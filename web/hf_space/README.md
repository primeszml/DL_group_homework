---
title: Check With Us — Anti-Scam SMS & Screenshot Guard
emoji: 🛡️
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 5.23.1
python_version: 3.12
app_file: app.py
pinned: false
---

# 🛡️ Check With Us — 老年人与家属多模态防诈识别系统

面向老年人及协助核实的家属，支持**上传短信/聊天截图**、**三模型同图横向对比**与**粘贴短信文本**，快速给出高对比度风险警示并高亮标出图中支持判断的关键依据文字。

- **端到端最优模型**：`Qwen2.5-VL-3B-Instruct` + 全量 7,608 张多风格短信截图 LoRA 微调（Best Epoch 2，Test **F1 = 95.28%**，Scam Recall **97.58%**，Legit FPR **2.83%**，挽回 **18/19 = 94.74%** OCR 漏报）
- **配套权重仓库**：[brightml/checkwithus-checkpoints](https://huggingface.co/brightml/checkwithus-checkpoints)
- **项目代码仓库**：`primeszml/DL_group_homework`
