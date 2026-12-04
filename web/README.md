# Check With Us 适老化防诈网页使用与部署说明

本目录包含面向老年人及协助核实家属的防诈识别 Web 应用（`web/app.py`，基于 Gradio 构建），提供三大功能页：
1. **📸 短信/聊天截图检测**：支持切换 **LoRA 微调 VLM（最优 Epoch 2，Test F1=95.28%）**、**零样本 VLM** 与 **OCR + DistilBERT**，大字号红/绿风险卡片高亮展示判断结论与**图中支持判断的关键文字**；内置 4 张来自测试集的真实一键样例截图（含 `test_00105` OCR 漏报被 LoRA VLM 挽回案例）。
2. **⚖️ 三模型同图横向对比**：上传一张截图，同屏并排展示 `OCR + DistilBERT`、`Zero-shot VLM` 与 `LoRA VLM` 三个方案的判定差异与证据文字。
3. **💬 粘贴短信文本检测**：支持切换 `DistilBERT` 与 `n-gram + 逻辑回归`，内置 5 条一键体验测试短信。

> **显存优化**：`web/app.py` 采用单底座共享 `PeftModel` + `disable_adapter()` 零延迟切换技术，在单张 15GB T4 GPU 上同时使用零样本 VLM 与 LoRA VLM 也不会显存溢出。

---

## 方式一：Google Colab 一键启动公网链接（课堂现场演示首选）
直接打开并运行 `notebooks/06_web_demo.ipynb`（T4 GPU）：
- 自动挂载 Google Drive 权重，若未挂载则自动调用 `python -m src.utils.download_release_artifacts` 从 GitHub Release `v1.0-artifacts` 下载最优权重；
- 启动 `python web/app.py --share` 后控制台会输出 `https://xxxx.gradio.live` 公网体验链接（72 小时有效，手机和电脑均可直接扫码/访问）。

## 方式二：长期永久在线链接（Hugging Face Spaces — 方案 B，已上线！）
- **永久在线体验地址（ZeroGPU 免费 GPU 加速）**：https://huggingface.co/spaces/brightml/check-with-us
- **配套权重仓库**：https://huggingface.co/brightml/checkwithus-checkpoints
- 仓库内 [`web/hf_space/`](hf_space/README.md) 保留完整部署源码（含 ZeroGPU `@spaces.GPU` 适配版 `app.py`、`requirements.txt`、`README.md`），支持一键复刻或通过 `hf upload` 同步更新。

## 方式三：本地启动
```bash
pip install -r requirements.txt
python -m src.utils.download_release_artifacts   # 一键拉取 Release v1.0-artifacts 最优权重
python web/app.py --port 7860
```
