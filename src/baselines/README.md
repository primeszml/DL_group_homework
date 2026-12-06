# `src/baselines/` — 传统文本基线、专用深度模型与两阶段 OCR 截图流水线

本目录完整复现上游 [builtbyd3v/checkwithus](https://github.com/builtbyd3v/checkwithus) 的两条纯文本基线，并构建面向同一批 884 张短信截图的两阶段 `OCR + DistilBERT` 对照流水线，用于与端到端 VLM（见 [`src/vlm/README.md`](../vlm/README.md)）进行公平横向评测及 OCR 误差解耦。

---

## 一、 传统基线：哈希 `n-gram + 逻辑回归`（[`train_ngram.py`](train_ngram.py)）

### 1. 方法原理与特征工程
面向移动端的低内存拦截场景（如 iOS 短信过滤扩展仅允许约 25～30 MB 内存），采用无词表膨胀的**特征哈希（Feature Hashing）**：
- **文本规范化**：转小写、将全部数字归一化为 `0`（捕获金额/验证码/短码模式而不记忆具体数字）、折叠连续空白；
- **多粒度 n-gram 提取**（`extract_features`）：
  - 字符 3/4/5-gram（带首尾空格填充，前缀 `c:`），对拼写变体、仿冒域名与短链片段极敏感；
  - 词 unigram（前缀 `w:`）与词 bigram（前缀 `b:`）；
- **哈希映射与归一化**：采用 32 位 **FNV-1a** 哈希函数映射至 $2^{18} = 262,144$ 维哈希桶，按样本去重后对每个命中特征赋予 $L_2$ 归一化权重 $1 / \sqrt{|F(x)|}$。

### 2. 模型结构（`HashedNGramLR`）
```text
稀疏哈希特征集合 F(x) ──▶ EmbeddingBag(num_embeddings=262144, embedding_dim=1, mode="sum", per_sample_weights)
                      ──▶ + 可学习偏置 b ──▶ logit z ──▶ Sigmoid σ(z) = P(scam | x)
```
- 全部权重初始化为 0，单次前向仅做稀疏查表加权求和，整个权重文件 [`ngram_model.pt`](../../checkpoints/ngram/ngram_model.pt) 仅 **~1.1 MB**，CPU 推理耗时 **< 1 ms**。

### 3. 训练策略、监督方式与阈值标定
- **监督方式**：标准二分类监督学习（`scam=1`, `legit=0`），损失函数为 `BCEWithLogitsLoss`；
- **优化配置**：`Adam(lr=0.05, weight_decay=1e-6)`，`batch_size=64`，共训练 `12` 个 Epoch，固定随机种子 `seed=42`；
- **防泄漏阈值标定**：训练完成后冻结权重，仅在 854 条真实 `val.csv` 的正样本预测概率上按目标召回率 `target_recall = 0.97` 取分位点确定决策阈值（最终标定 `threshold = 0.649732`），直接迁移至 884 条 `test.csv` 盲测。

---

## 二、 专用深度基线：`DistilBERT` 全参微调与温度缩放校准（[`train_distilbert.py`](train_distilbert.py)）

![DistilBERT 网络结构、微调校准与两阶段 OCR / 网页部署改造全景图](../../docs/figures/arch_distilbert_pipeline.png)

> 完整逐层参数表与网页端 CPU/GPU 部署改造对比见专题文档：[`docs/模型网络结构与训练部署改动详解.md`](../../docs/模型网络结构与训练部署改动详解.md)。

### 1. 模型结构
基于 Hugging Face 预训练蒸馏模型 `distilbert-base-uncased`（约 **66M** 参数）：
```text
原始英文短信 ──▶ WordPiece 分词 (max_len=128, truncation & dynamic padding)
            ──▶ 6 层 Transformer Encoder (hidden_size=768, 12 attention heads, 无 token_type_embeddings)
            ──▶ 取 [CLS] 向量 ──▶ pre_classifier (768→768) + ReLU + Dropout
            ──▶ classifier (768→2) ──▶ 2 维 logits [z_legit, z_scam]
```

### 2. 微调策略与监督方式
- **微调策略**：**全参数端到端微调（Full Fine-Tuning）**，更新全部 Transformer 编码层与二分类头参数；
- **监督方式**：2 类单标签交叉熵损失 $\mathcal{L} = \text{CrossEntropy}(z, y)$，对 `train.csv`（7,608 条）进行监督训练；
- **优化器与学习率调度**：`AdamW(lr=5e-5)` 配合逐 step 线性衰减调度器（`LambdaLR` 从 `1.0` 线性降至 `0.0`），`batch_size=32`，训练 `2` 个 Epoch（按官方基线配方严格对齐，避免在含合成样本的训练集上过拟合）。

### 3. 相对上游代码的工程改动与后处理校准
1. **CUDA / MPS / CPU 自动设备适配**：原仓库面向 Apple Silicon 本地脚本，本项目改造 `get_device()` 优先适配 Colab CUDA GPU 加速训练与批量推理；
2. **跨版本 `transformers` 兼容性修复**：在 `_batches()` 中显式指定 `return_token_type_ids=False` 并执行 `enc.pop("token_type_ids", None)`，修复新版 `transformers` 分词器默认返回 `token_type_ids` 导致 `DistilBertForSequenceClassification.forward()` 报错的兼容性缺陷；
3. **验证集温度缩放校准（Temperature Scaling，`fit_temperature`）**：
   - 微调后的深度模型往往概率过度自信；我们在**冻结全部模型参数**的前提下，仅以 1 个标量温度参数 $T > 0$（下界 `clamp(min=0.05)`）在 `val.csv`（854 条）logits 上使用 `LBFGS(lr=0.1, max_iter=200)` 最小化负对数似然：
     $$p_{\text{cal}}(y \mid x) = \text{softmax}\!\left(\frac{z(x)}{T}\right)$$
   - 拟合得到最优温度 **`T = 1.4072`**，使测试集期望校准误差（10-bin ECE）低至 **`0.0160`**；
4. **验证集高召回阈值标定**：基于校准后的 `val` 正样本概率按 `target_recall = 0.97` 确定阈值 **`threshold = 0.8436`**，写入 `checkpoints/distilbert/guard_meta.json` 供文本与 OCR 两条评测路线严格共用。

---

## 三、 两阶段截图基线：`EasyOCR + DistilBERT`（[`run_ocr_distilbert.py`](run_ocr_distilbert.py)）

### 1. 方法原理与流水线结构
模拟传统「先识字、再分类」工程范式，在完全相同的 **884 张真实测试截图**上执行两阶段串行推理：
```text
手机短信截图 (.png) ──▶ [阶段 1] EasyOCR (CRAFT 文本检测 + CRNN 字符识别，支持切换 Tesseract)
                   ──▶ [清洗层] UI_CHROME_PATTERNS 正则过滤状态栏/时间/发件号等固定壳文字
                   ──▶ [阶段 2] 复用已微调 DistilBERT 权重 + 同一温度 T=1.4072 + 同一阈值 0.8436
                   ──▶ 诈骗概率与二分类判决
```
- **固定壳文字清洗（`_clean_ocr_lines`）**：过滤 5 类已知 UI 非正文行（时钟 `HH:MM`、`5G 92%`、`Text Message · SMS`、`Today HH:MM`、固定格式的虚拟发件号），并将识别文本缓存至 `data/processed/test_ocr_easyocr.csv` 供误差归因分析。

### 2. 暴露的核心局限
由于两阶段流水线完全冻结分类器且无法端到端感知原始像素，当截图处于深色主题、细体字或长钓鱼链接折行时，OCR 会产生字符级畸变（例如 `$6000 → S6000`、`// → Il`、`5G 92% → 56 92%0` 绕过正则清洗），破坏了下游 `DistilBERT` 依赖的关键子词特征，导致诈骗召回率较纯文本骤降 **−7.26 个百分点**（详见 [`src/eval/README.md`](../eval/README.md) 误差解耦分析）。

---

## 四、 基线测试集核心结果对照（Test Set, n = 884）

| 方法 | 输入模态 | Scam Recall ↑ | Legit FPR ↓ | Precision ↑ | F1 ↑ | Accuracy ↑ | 关键参数 / 校准元数据 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `n-gram + LR` | Raw Text | 95.97% | 2.36% | 94.07% | 95.01% | 97.17% | `bits=18`, `thr=0.649732` |
| `DistilBERT` | Raw Text | 93.15% | 1.26% | 96.65% | 94.87% | 97.17% | `T=1.4072`, `thr=0.8436`, `ECE=0.0160` |
| `EasyOCR + DistilBERT` | Screenshot | 85.89% | **0.16%** | **99.53%** | 92.21% | 95.93% | 严格沿用上述同一权重与阈值 |

### 复现命令
```bash
python -m src.baselines.train_ngram
python -m src.baselines.train_distilbert
python -m src.baselines.run_ocr_distilbert --engine easyocr
```
