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

面向老年人及协助核实的家属，同时支持**手机截图识别**（截图单测 + 四模型同图对比：`OCR + n-gram` / `OCR + DistilBERT` / `Zero-shot VLM` / `LoRA VLM v2`）与**短信文字判断**（`n-gram + DistilBERT` 双模型并行对比与单模型核验）；内置 **9 张代表性截图** 与 **9 条代表性短信**（6 类高发诈骗 + 3 类正常与难负样本），全部附带真实标答，推理后自动核验是否与标答一致并透明展示原图风险短语与模型原始输出。

- **线上部署最优模型（V2 精简短语版）**：`Qwen2.5-VL-3B-Instruct` + 全量 7,608 张多风格短信截图 3 轮 LoRA 微调（第 2 轮最优，测试集 **F1 = 94.09%**，诈骗召回率 **93.15%**，正常误报率 **1.89%**，端到端 LoRA VLM 挽回 **18/19 = 94.74%** OCR 引入漏报；V1 整句引用对照版测试集 F1 = 95.28%）
- **ZeroGPU 免费额度提示**：匿名访客共享每日免费 ZeroGPU 次数；如需多次测试截图页，登录免费 Hugging Face 账号即可获得 **300 秒/天** GPU 额度；「纯文本检测」页全程 CPU 运行，免登录无限次使用。
- **配套权重仓库**：[brightml/checkwithus-checkpoints](https://huggingface.co/brightml/checkwithus-checkpoints)
- **项目代码仓库**：[primeszml/DL_group_homework](https://github.com/primeszml/DL_group_homework)
