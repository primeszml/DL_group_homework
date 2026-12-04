---
title: Check With Us — Anti-Scam SMS & Screenshot Guard
emoji: 🛡️
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 5.15.0
app_file: app.py
pinned: false
---

# 🛡️ Check With Us — Hugging Face Spaces 永久在线部署包

本目录为可直接上传到 **Hugging Face Spaces** 的完整一键部署包，支持免费获得长期可访问的公网 Demo 链接（适合直接写入课程技术报告与课堂演示）。

## 3 步快速部署到 Hugging Face Spaces

1. 登录 [Hugging Face](https://huggingface.co/new-space)，点击 **Create new Space**：
   - **Space name**：例如 `check-with-us-scam-guard`
   - **SDK**：选择 **Gradio**
   - **Hardware**：
     - 免费 **CPU Basic (2 vCPU, 16 GB RAM)**：可稳定运行 `n-gram + 逻辑回归`、`DistilBERT`、`OCR + DistilBERT` 全部基线；
     - 若申请到免费 **ZeroGPU** 或付费 **T4 Small**：可同时一键开启 `Qwen2.5-VL-3B` 零样本与 **LoRA 最优 Epoch 2** 截图识别！
2. 将本仓库中的 `src/`、`configs/`、`web/examples/` 以及本目录下全部文件（`app.py`、`requirements.txt`、`README.md`）推送至该 Space 仓库。
3. 若 GitHub 仓库 `primeszml/DL_group_homework` 保持为私有，请在 Space 的 **Settings → Variables and secrets** 中新增一个 `GITHUB_TOKEN` Secret（公开仓库无需配置），Space 启动时会自动从 GitHub Release `v1.0-artifacts` 拉取最优 `vlm_lora_best_epoch2.zip` 与 `distilbert_checkpoint.zip` 并直接上线！
