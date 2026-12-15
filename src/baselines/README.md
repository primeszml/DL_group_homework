# `src/baselines/` — 纯文本基线与两阶段 OCR 截图方案

本目录完整复现上游 [builtbyd3v/checkwithus](https://github.com/builtbyd3v/checkwithus) 的两条纯文本基线，并构建面向同一批 884 张短信截图的两阶段 `EasyOCR + DistilBERT` 对照方案，用于与端到端 VLM（见 [`src/vlm/README.md`](../vlm/README.md)）进行横向评测及 OCR 误差拆分。

---

## 一、 传统基线：特征哈希 `n-gram + 逻辑回归`（[`train_ngram.py`](train_ngram.py)）

![n-gram + 逻辑回归网络结构图](../../docs/figures/arch_ngram_pipeline.png)

### 1. 特征工程与线性层本质
面向手机端低内存短信过滤场景（如 iOS 短信过滤扩展内存限制约 25～30 MB），采用无需维护字符串词表的**特征哈希 + 单层线性分类器**：
- **文本规范化**：转小写、将全部数字替换为 `0`（抽象金额/验证码/短码格式）、折叠连续空白；
- **多粒度切片**（`extract_features`）：并行提取字符 3/4/5-gram（前缀 `c:`）与词 1/2-gram（前缀 `w:`、`b:`）；
- **FNV-1a 哈希与长度归一化**：采用 32 位 **FNV-1a** 哈希映射到固定 $2^{18} = 262,144$ 维空间，单条去重后赋予统一权重 $1 / \sqrt{|F(x)|}$；
- **单层线性模型（`HashedNGramLR`）**：本质为 262,144 维线性层 $z = w^\top x + b$ 接 Sigmoid；PyTorch 实现中使用 `nn.EmbeddingBag(262144, 1, mode="sum")` 按命中索引稀疏查表求和，与向量内积完全等价。权重文件 [`ngram_model.pt`](../../checkpoints/ngram/ngram_model.pt) 仅约 **1.1 MB**，CPU 单条推理 **< 1 ms**。

### 2. 训练与阈值标定
- **损失与优化**：二元交叉熵 `BCEWithLogitsLoss`，`Adam(lr=0.05, weight_decay=1e-6)`，`batch_size=64`，训练 12 轮，`seed=42`；
- **验证集阈值标定**：在 854 条真实 `val.csv` 正样本概率上按 `target_recall = 0.97` 确定阈值 **`0.649732`**，并冻结用于测试集评测。

---

## 二、 专用深度基线：`DistilBERT` 全量微调与温度缩放校准（[`train_distilbert.py`](train_distilbert.py)）

![DistilBERT 网络结构图](../../docs/figures/arch_distilbert_pipeline.png)

> 完整逐层参数表与对照说明见专题文档：[`docs/模型网络结构与微调详解.md`](../../docs/模型网络结构与微调详解.md)。

### 1. 模型结构与全量微调
- 基于预训练蒸馏模型 `distilbert-base-uncased`（6 层编码器，约 **66M** 参数，取 `[CLS]` 向量经线性分类头输出 2 维 logits）；
- 在 `train.csv`（7,608 条）上采用二类交叉熵全量微调，`max_len=128`、`batch_size=32`、`AdamW(lr=5e-5)` 配合线性衰减，训练 **2 轮**；
- 工程适配：自动适配 `CUDA / MPS / CPU`，并在批处理分词中显式设置 `return_token_type_ids=False` 并移除 `token_type_ids`，兼容新版 `transformers`。

### 2. 验证集温度缩放校准与阈值标定
- 冻结全部模型参数，在 854 条真实 `val.csv` 的 logits 上优化温度系数 **`T = 1.4072`**（$p_{\text{cal}} = \text{softmax}(z / T)$），在不改变样本排序的前提下平滑过度自信概率，将测试集期望校准误差（10-bin ECE）降至 **`0.0160`**；
- 基于校准后的验证集正样本概率按 `target_recall = 0.97` 锁定阈值 **`0.8436`**，保存于 `checkpoints/distilbert/guard_meta.json` 供纯文本与 OCR 截图两条评测路线共用。

---

## 三、 两阶段截图方案：`EasyOCR + DistilBERT`（[`run_ocr_distilbert.py`](run_ocr_distilbert.py)）

在完全相同的 **884 张真实测试截图**上执行两阶段推理：
```text
手机短信截图 (.png) ──▶ [阶段 1] EasyOCR 提取文字
                   ──▶ [清洗层] 正则过滤顶部时间、电量、发件号等非正文界面元素
                   ──▶ [阶段 2] 复用同一 DistilBERT 权重、温度 T=1.4072 与阈值 0.8436
                   ──▶ 输出诈骗概率与分类结果
```
- 识别结果缓存至 `data/processed/test_ocr_easyocr.csv` 供误差拆分分析；
- 当截图处于深色主题、细体字或长钓鱼网址折行时，OCR 字符畸变（如 `$6000 → S6000`、`// → Il`）直接破坏分类器依赖的关键特征，导致诈骗召回率较纯文本骤降 **−7.26 个百分点**（详见 [`src/eval/README.md`](../eval/README.md)）。

---

## 四、 基线测试集核心结果对照（测试集，n = 884）

| 方法 | 输入模态 | 诈骗召回率 ↑ | 正常误报率 ↓ | 精确率 ↑ | F1 ↑ | 准确率 ↑ | 关键参数 / 校准信息 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `n-gram + 逻辑回归` | 原始文本 | 95.97% | 2.36% | 94.07% | 95.01% | 97.17% | `bits=18`, `thr=0.649732` |
| `DistilBERT` | 原始文本 | 93.15% | 1.26% | 96.65% | 94.87% | 97.17% | `T=1.4072`, `thr=0.8436`, `ECE=0.0160` |
| `EasyOCR + DistilBERT` | 手机截图 | 85.89% | **0.16%** | **99.53%** | 92.21% | 95.93% | 严格复用上述同一权重与阈值 |

### 复现命令
```bash
python -m src.baselines.train_ngram
python -m src.baselines.train_distilbert
python -m src.baselines.run_ocr_distilbert --engine easyocr
```
