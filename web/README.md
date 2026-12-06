# Check With Us 适老化防诈网页使用说明

本目录包含面向老年人及协助核实家属的多模态防诈识别 Gradio 应用（[`web/app.py`](app.py)），提供三大功能页：

1. **📸 短信/聊天截图检测**：支持切换 **LoRA 微调 VLM v2（Best Ep2：Test F1 = 94.09%、FPR = 1.89%、JSON 100%）**、**零样本 VLM** 与 **EasyOCR + DistilBERT**，内置 4 张测试集真实一键体验截图（[`web/examples/`](examples/)，含 `test_00105` OCR 漏报被 LoRA VLM 挽回案例）。
2. **⚖️ 三模型同图横向对比**：上传一张截图，同屏并排对比三套视觉方案的判定差异与证据文字。
3. **💬 粘贴短信文本检测**：支持切换 `DistilBERT`（Test F1 = 94.87%）与 `n-gram + 逻辑回归`（Test F1 = 95.01%），内置 5 条一键体验测试短信。

> 注：零样本与 LoRA VLM 共享同一份底座权重并通过 `PeftModel.disable_adapter()` 切换，可在单张 15 GB T4 上避免双份显存占用。

---

## 访问与运行方式

### 方式一：在线体验（Hugging Face Space）
- **在线地址**：https://huggingface.co/spaces/brightml/check-with-us
- **配套权重仓**：https://huggingface.co/brightml/checkwithus-checkpoints
- **说明**：未登录匿名访客共享有限的每日 GPU 截图体验次数，登录免费 Hugging Face 账号即可获得 300 秒/天额度；纯文本检测页在 CPU 运行，免登录无限次使用。
- 同步更新 Space 代码命令：`hf upload brightml/check-with-us web/hf_space . --type space`

### 方式二：Google Colab 一键启动（课堂演示备用）
运行 [`notebooks/06_web_demo.ipynb`](../notebooks/06_web_demo.ipynb)（T4 GPU），自动拉取最优权重并生成 72 小时公网链接。

### 方式三：本地启动
```bash
pip install -r requirements.txt
python -m src.utils.download_release_artifacts
python web/app.py --port 7860
```
