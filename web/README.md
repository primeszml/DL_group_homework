# Check With Us 适老化防诈网页使用说明

本目录包含面向老年人及协助核实家属的多模态防诈识别 Gradio 应用（[`web/app.py`](app.py)），界面采用高对比度大字号设计，提供三大功能页：

1. **截图防诈检测**：支持切换 **LoRA 微调 VLM v2（第 2 轮最优：测试集 F1 = 94.09%、正常误报率 = 1.89%）**、**Zero-shot VLM**、**EasyOCR + DistilBERT** 与 **EasyOCR + n-gram** 四种方案；内置 4 张带真实标答的测试集样例截图（[`web/examples/`](examples/)，含 `test_00105` 深色截图 OCR 漏报被 LoRA VLM 挽回案例），点击后实时显示样例真实标答，推理完成后自动核验「与标答一致 / 漏报 / 误报」。
2. **四模型同图对比**：上传或选择一张截图，以 2×2 卡片同屏并排对比 `EasyOCR + n-gram`、`EasyOCR + DistilBERT`、`Zero-shot VLM` 与 `LoRA VLM v2` 四套方案的判定结果、原图风险短语高亮、标答核验状态与模型原始输出。
3. **纯文本检测**：默认提供「**双模型并行对比（n-gram + DistilBERT）**」，也可单独切换 `DistilBERT`（测试集 F1 = 94.87%）或 `n-gram + 逻辑回归`（测试集 F1 = 95.01%）；内置 5 条带真实标答的测试短信。

> **透明原始输出与显存复用说明**：
> - 每张推理卡片均附带「**模型原始输出（Raw Output）**」等宽代码框，如实展示 n-gram 原始线性得分 / 偏置 / 最高正向特征、DistilBERT 原始 logits / 温度系数，以及 VLM 未经修饰的原始 JSON 文本回复。
> - Zero-shot VLM 与 LoRA VLM 共享同一份底座权重并通过 `PeftModel.disable_adapter()` 切换，在单张 15 GB T4 或 ZeroGPU 上无需加载两份 3B 权重即可运行四模型对比。

---

## 访问与运行方式

### 方式一：在线体验（Hugging Face Space）
- **在线地址**：https://huggingface.co/spaces/brightml/check-with-us
- **配套权重仓**：https://huggingface.co/brightml/checkwithus-checkpoints
- **说明**：未登录匿名访客共享有限的每日 GPU 截图体验次数，登录免费 Hugging Face 账号即可获得 300 秒/天额度；纯文本检测页全程运行在 CPU 上，免登录即可无限次使用。
- 同步更新 Space 代码命令：`hf upload brightml/check-with-us web/hf_space . --repo-type space`

### 方式二：Google Colab 一键启动（课堂演示备用）
运行 [`notebooks/06_web_demo.ipynb`](../notebooks/06_web_demo.ipynb)（T4 GPU），自动拉取最优权重并生成 72 小时公网链接。

### 方式三：本地启动
```bash
pip install -r requirements.txt
python -m src.utils.download_release_artifacts
python web/app.py --port 7860
```
