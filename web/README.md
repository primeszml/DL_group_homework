# Check With Us 适老化防诈网页使用说明

本目录包含面向老年人及协助核实家属的多模态防诈识别 Gradio 应用（[`web/app.py`](app.py)），界面采用高对比度大字号设计，提供三大功能页：

1. **截图防诈检测（图片）**：支持切换 **LoRA 微调 VLM v2（第 2 轮最优：测试集 F1 = 94.09%、正常误报率 = 1.89%）**、**Zero-shot VLM**、**EasyOCR + DistilBERT** 与 **EasyOCR + n-gram** 四种方案；内置 **9 张代表性测试集样例截图**（[`web/examples/`](examples/)，涵盖仿冒银行、冒充快递 OCR 漏报、冒充政府、深色 OCR 漏报挽回、虚假中奖、仿冒投资 6 类诈骗，以及银行防诈提醒、深色账单、日常聊天 3 类正常样本），点击后实时显示真实标答，推理后自动核验是否与标答一致。
2. **四模型同图对比（图片）**：上传或选择一张截图，以 2×2 卡片同屏并排对比 `EasyOCR + n-gram`、`EasyOCR + DistilBERT`、`Zero-shot VLM` 与 `LoRA VLM v2` 四套方案的判定结果、原图风险短语高亮、标答核验状态与模型原始输出。
3. **短信文字判断（纯文本）**：默认提供「**双模型并行对比（n-gram + DistilBERT）**」，也可单独切换 `DistilBERT`（测试集 F1 = 94.87%）或 `n-gram + 逻辑回归`（测试集 F1 = 95.01%）；内置 **9 条带真实标答的代表性测试短信**（6 类高发诈骗 + 3 类正常与难负样本）。

> **透明原始输出与显存复用说明**：
> - 每张推理卡片均附带「**模型原始输出（Raw Output）**」等宽代码框，如实展示 n-gram 原始线性得分 / 偏置 / 最高正向特征、DistilBERT 原始 logits / 温度系数，以及 VLM 未经修饰的原始 JSON 文本回复。
> - Zero-shot VLM 与 LoRA VLM 共享同一份底座权重并通过 `PeftModel.disable_adapter()` 切换，在单张 15 GB T4 或 ZeroGPU 上无需加载两份 3B 权重即可运行四模型对比。

---

## 访问与运行方式

### 方式一：在线体验（Hugging Face Space）
- **在线地址**：https://huggingface.co/spaces/brightml/check-with-us
- **配套权重仓**：https://huggingface.co/brightml/checkwithus-checkpoints
- **说明**：未登录匿名访客共享有限的每日 GPU 截图体验次数，登录免费 Hugging Face 账号即可获得 300 秒/天额度；纯文本检测页全程运行在 CPU 上，免登录即可无限次使用。
- 同步更新 Space 代码命令：`hf upload brightml/check-with-us web/hf_space . --type space`

### 方式二：Google Colab 一键启动（课堂演示备用）
运行 [`notebooks/06_web_demo.ipynb`](../notebooks/06_web_demo.ipynb)（T4 GPU），自动拉取最优权重并生成 72 小时公网链接。

### 方式三：本地启动
```bash
pip install -r requirements.txt
python -m src.utils.download_release_artifacts
python web/app.py --port 7860
```
