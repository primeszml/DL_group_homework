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

面向老年人及协助核实的家属，支持**上传短信/聊天截图**、**三模型同图横向对比**与**粘贴短信文本**，快速给出高对比度风险警示，并以醒目胶囊 + 原文标红高亮直出图中支持判断的高危关键短语。

- **线上部署最优模型（v2 精简短语版）**：`Qwen2.5-VL-3B-Instruct` + 全量 7,608 张多风格短信截图 3-Epoch LoRA 微调（Best Epoch 2，Test **F1 = 94.09%**，Scam Recall **93.15%**，Legit FPR **1.89%**，JSON 合规率 **100.00%**，成功挽回 **21/22 = 95.45%** OCR 引入漏报；v1 全文引用消融对照版 Test F1 = 95.28%）
- **ZeroGPU 免费额度提示**：匿名访客共享每日免费 ZeroGPU 次数；如需多次测试截图页，登录免费 Hugging Face 账号即可获得 **300 秒/天** GPU 额度；「💬 粘贴短信文本检测」页全程 CPU 运行，免登录无限次使用。
- **配套权重仓库**：[brightml/checkwithus-checkpoints](https://huggingface.co/brightml/checkwithus-checkpoints)
- **项目代码仓库**：[primeszml/DL_group_homework](https://github.com/primeszml/DL_group_homework)
