# Check With Us 适老化防诈网页使用与部署说明

本目录包含面向老年人及协助核实家属的多模态防诈识别 Web 应用（[`web/app.py`](app.py)，基于 Gradio 构建），提供三大核心功能页：

1. **📸 短信/聊天截图检测**：支持切换 **LoRA 微调 VLM v2（精简短语最优 Epoch 2：Test F1 = 94.09%、FPR = 1.89%、JSON 合规率 100.00%、OCR 漏报挽回率 95.45%）**、**零样本 VLM** 与 **EasyOCR + DistilBERT**；以高对比度大字号红/绿风险卡片展示风险结论，并以**醒目短语胶囊 + 原文标红高亮**直出模型原生提取的高危关键词（如钓鱼短链、索款金额、紧迫威胁词）。内置 4 张测试集真实一键体验截图（[`web/examples/`](examples/)，含 `test_00105` 深色截图 OCR 漏报被 LoRA VLM 挽回案例）。
2. **⚖️ 三模型同图横向对比**：上传一张短信截图，同屏并排对比 `EasyOCR + DistilBERT`、`Zero-shot VLM` 与 `LoRA VLM v2` 三个方案的判定结果与关键依据文字。
3. **💬 粘贴短信文本检测**：支持切换 `DistilBERT`（温度校准版，Test F1 = 94.87%）与 `n-gram + 逻辑回归`（1 MB 轻量版，Test F1 = 95.01%），内置 5 条一键体验测试短信，全程在 CPU 毫秒级响应。

> **显存优化技术**：`web/app.py` 与 `web/hf_space/app.py` 均采用**单底座共享 `PeftModel` + `with model.disable_adapter():` 零开销热切换**架构，在单张 15 GB T4 GPU 或 Hugging Face ZeroGPU 上同时运行零样本与微调双模型也不会显存溢出。

### 系统部署架构与五大工程改造全景图

![Check With Us 适老化多模态网页系统部署架构与五大工程改造](../docs/figures/arch_web_deployment.png)

> 关于 DistilBERT 与 Qwen2.5-VL 在网页部署阶段的详细改造（顶层 `@spaces.GPU` 配额分层、Tab 3 锁定 CPU 免扣额、双源零冷启动引导、后台预热与原生短语胶囊渲染）见 [`docs/模型网络结构与训练部署改动详解.md`](../docs/模型网络结构与训练部署改动详解.md)。

---

## 方式一：永久在线体验链接（Hugging Face ZeroGPU Space — 已上线，首选）

- **永久在线访问地址**：https://huggingface.co/spaces/brightml/check-with-us
- **配套公开权重仓库**：https://huggingface.co/brightml/checkwithus-checkpoints
- **独立部署源码目录**：[`web/hf_space/`](hf_space/README.md)（包含适配 ZeroGPU 顶层 `@spaces.GPU` 装饰器的 `app.py`、`requirements.txt` 与 Space 卡片 `README.md`）

> **💡 ZeroGPU 免费配额使用贴士**：
> - 未登录匿名 IP 共享平台免费 ZeroGPU 配额（每 24 小时约 3～5 次 GPU 截图推理），超出时截图页会提示 ZeroGPU quota 限制；
> - **点击页面右上角登录免费的 Hugging Face 账号，即可获得每天 300 秒专属 ZeroGPU 免费加速额度**；
> - 第 3 个标签页「💬 粘贴短信文本检测」仅使用 CPU 推理，**无论是否登录均可无限次免费使用**。

如需将本地修改后的部署包同步至线上 Space，使用已登录的 `hf` CLI 执行：
```bash
hf upload brightml/check-with-us web/hf_space . --type space
```

---

## 方式二：Google Colab 一键启动公网链接（课堂现场演示兜底方案）

直接打开并运行 [`notebooks/06_web_demo.ipynb`](../notebooks/06_web_demo.ipynb)（T4 GPU）：
- 自动挂载 Google Drive 权重；若未挂载则自动调用 `python -m src.utils.download_release_artifacts` 从 GitHub Release `v1.0-artifacts` 下载最优权重；
- 启动 `python web/app.py --share` 后，控制台会输出 72 小时有效的 `https://xxxx.gradio.live` 独立公网链接（不受 ZeroGPU 公共配额影响，手机扫码与电脑投影均可直接现场点击演示）。

---

## 方式三：本地启动

```bash
pip install -r requirements.txt
python -m src.utils.download_release_artifacts   # 一键拉取 Release v1.0-artifacts 最优权重与测试截图
python web/app.py --port 7860
```
启动后在浏览器访问 `http://127.0.0.1:7860` 即可体验（若需支持截图 VLM 推理，建议本机配备 ≥ 12 GB 显存的 NVIDIA GPU；无 GPU 环境下文本检测页同样可正常运行）。
