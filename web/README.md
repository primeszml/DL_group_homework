# Check With Us 适老化防诈网页使用与部署说明

本目录包含面向老年人及家属的防诈识别 Web 应用（`web/app.py`，基于 Gradio 构建），提供大字号、高对比度风险卡片以及双模式体验：
1. **上传短信/聊天截图检测**：支持切换 `LoRA 微调 VLM`、`零样本 VLM`、`OCR + DistilBERT`，展示风险判断与**图中支持判断的关键文字**。
2. **粘贴短信文本检测**：支持切换 `DistilBERT` 与 `n-gram + 逻辑回归`，内置 5 条一键体验测试短信。

## 方式一：在 Google Colab 一键启动并生成公网链接（推荐课堂演示）
直接打开并运行 `notebooks/06_web_demo.ipynb`，运行后控制台会输出 `https://xxxx.gradio.live` 公网链接，手机与电脑均可直接访问体验。

## 方式二：本地启动
```bash
pip install -r requirements.txt
# 确保已通过 02 和 04 Notebook 生成对应权重，或设置 DL_STORAGE_DIR 指向权重目录
python web/app.py --port 7860
```

## 方式三：部署长期在线链接（Hugging Face Spaces）
1. 在 Hugging Face 新建一个 **Gradio** 类型的 Space（可免费使用 CPU 运行 `n-gram+LR` / `DistilBERT`，或挂载 ZeroGPU 运行 `Qwen2.5-VL`）。
2. 将 `src/`、`configs/`、`web/app.py`（重命名为根目录 `app.py`）和 `requirements.txt` 上传至 Space，并将训练好的轻量权重放到 Space 模型仓库中，即可获得永久可访问链接写入课程技术报告。
