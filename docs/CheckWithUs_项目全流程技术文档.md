# Check With Us（诈骗信息识别）— 项目全流程技术文档

> 本文档严格按照本项目的实际推进顺序整理：**① 需求调研 → ② 数据集处理与数据生成 → ③ Baseline 复现与 DistilBERT 二分类微调 → ④ VLM Zero-Shot 测试与 LoRA 微调 → ⑤ 网页交付（简要说明）**，所有数据规模、模型参数、公式、代码路径与评测结果均与本仓库源码及 `results/metrics/*.json` 100% 一致。

---

## 一、 需求调研

### 1.1 面向老年群体的场景痛点与核心矛盾

随着移动支付与政务/物流通知全面转向短信与即时通讯，老年群体成为电信短信钓鱼（Smishing）的首要受害人群。高发诈骗场景主要集中在三类：
1. **冒充银行与金融机构**（`bank_alert` / `other`）：伪造异常扣款、账户冻结通知，利用“24 小时内停用”等紧迫话术诱导点击仿冒域名或泄露验证码；
2. **冒充快递与缴费通知**（`delivery`）：假冒 USPS、Royal Mail、PostNord、DHL 等机构，以“地址不全、包裹滞留需补缴小额派送费/关税”骗取银行卡信息；
3. **冒充亲友、官方与中奖投资**（`impostor` / `prize` / `investment` / `gift_card`）：伪装政府罚款/能源补贴申领、子女急用钱或高额中奖诱骗。

面向老年人的防诈工具存在三重刚性矛盾，决定了单纯追求准确率远远不够：
- **高诈骗召回率（Scam Recall ↑）**：漏报一条高危银行/亲友诈骗就可能造成重大财产损失；
- **极低正常误报率（Legit FPR ↓）**：老人日常同样接收大量真实验证码、取件码与亲友闲聊，若频繁误拦会迅速消耗信任导致关闭软件；
- **截图直读与原文可解释性**：老人往往不会复制长短信，最自然的求助动作是**直接手机截屏发给子女**；同时，仅给出一个黑盒“诈骗概率 95%”难以说服老人放弃转账，模型需要直接从截图中**标出支持判断的原文关键依据**（如钓鱼网址、涉案金额、威胁词）。

### 1.2 现有代表产品调研与本组切入点

| 产品 / 项目 | 目标人群 | 核心机制 | 主要优势 | 现存局限 |
| :--- | :--- | :--- | :--- | :--- |
| **国家反诈中心 App** | 国内全年龄段 | 官方涉诈号码/网址黑名单 + 多通道预警 | 权威性高、覆盖来电/短信/App | 偏重已知黑名单拦截，对新型聊天截图话术缺少逐词语义解释 |
| **手机系统自带过滤**（iOS / Android） | 普通手机用户 | 端侧关键词规则 + 轻量统计分类器 | 系统集成、毫秒级延迟、隐私不出端 | 仅处理纯短信文本，无法识别微信等第三方聊天截图，无风险依据说明 |
| **Truecaller** | 海外手机用户 | 全球众包标记 + 号码声誉库 | 已知骚扰号段覆盖广 | 强依赖号码库，面对一次性虚拟号（VoIP）或新短链易漏报 |
| **原开源项目 Check With Us**（`builtbyd3v/checkwithus`） | 老年人及协助核实的家属 | 端侧 `n-gram + LR` / `DistilBERT` + 家属审核机制 | 精准切中老人-家属协同场景，数据划分严格防泄漏，重视低误报校准 | 仅支持纯英文文本，**无短信截图数据**，无端到端识图能力，也无法输出图中可疑原文依据 |

**调研结论**：本项目在 100% 复现原 `Check With Us` 双文本基线的基础上，补齐**确定性多风格短信截图基准**、**原始文本 vs OCR 误差归因**以及**端到端 VLM（Zero-shot + LoRA 微调）识图与高危短语抽取**全链路。

---

## 二、 数据集处理与数据生成

### 2.1 官方数据来源与严格防泄漏划分（[`src/data/download_data.py`](../src/data/download_data.py)）

项目采用上游 [builtbyd3v/checkwithus/ml/data](https://github.com/builtbyd3v/checkwithus/tree/main/ml/data) 公开英文短信数据集，主数据集共 **9,346 条**（`legit` 6,382 条占 68.3%，`scam` 2,964 条占 31.7%），另附 85 条独立合成探针集 `probe.csv`。

| 数据子集 | 样本数 | 诈骗 (`scam`) | 正常 (`legit`) | 数据来源构成 | 用途与防泄漏原则 |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **`train.csv`** | **7,608** | 2,497 (32.8%) | 5,111 (67.2%) | `mendeley_smishing` (2,419)、`clove_india_sms` (2,076)、`aitl_scam_dialogues` (1,526)、`ncsu_sms_phishing` (1,066)、`synthetic` (455)、`uci_sms_spam` (66) | 仅用于模型训练；全部合成/对话扩充样本严格锁死在训练集 |
| **`val.csv`** | **854** | 219 (25.6%) | 635 (74.4%) | **100% 真实短信**：`mendeley` (654)、`ncsu` (168)、`uci` (32) | 仅用于温度缩放校准、决策阈值标定与 VLM 多轮早停选优 |
| **`test.csv`** | **884** | 248 (28.1%) | 636 (71.9%) | **100% 真实短信**：`mendeley` (665)、`ncsu` (192)、`uci` (27)；含 7 类诈骗：`other` (105)、`delivery` (35)、`prize` (34)、`bank_alert` (34)、`impostor` (32)、`investment` (6)、`gift_card` (2) | 全程严格隔离，**单次最终盲测**，不参与任何调参 |
| **`probe.csv`** | 85 | 55 (64.7%) | 30 (35.3%) | 独立合成探针样本（投资/快递类） | 辅助探测集 |

**防泄漏与对齐处理**：
1. 上游数据已基于 **字符 5-gram Jaccard（阈值 0.75）** 执行近重复聚类并按整簇划分，避免同一诈骗模板同时出现在训练与验证/测试集中；
2. 我们在拉取阶段清洗空值、统一标签小写，并在首列写入全局唯一主键 `sample_id`（如 `train_00000`、`test_00105`），确保原始文本、渲染截图、OCR 识别文本与所有模型逐条预测 100% 一一对齐。

### 2.2 多风格手机短信截图如何生成（[`src/data/render_screenshots.py`](../src/data/render_screenshots.py)）

原数据集仅有纯文本，为构造与原始文本严格对齐的截图基准，我们用 Pillow 批量将全部 **9,346 条**样本渲染为手机聊天界面 PNG 截图，设计了三项关键约束：
1. **跨机器像素级确定性**：对每条样本用 `SHA-256(f"{seed}:{sample_id}")`（`seed=42`）派生独立随机数生成器，保证任意设备重跑生成的 884 张测试截图完全一致；
2. **严防视觉元数据标签泄漏**：截图的 **3 种 UI 主题**（`ios_light` 浅灰气泡、`ios_dark` 深色黑底白字、`android_light` 浅蓝气泡）、**顶部时钟**（`08:00～21:59`）以及**顶部虚拟发件号**（美国号码 / 英国手机号 / 5 位短码）**完全不读取真实标签 `label`**，独立随机采样，杜绝 VLM 靠背景色或发件号作弊；
3. **动态画布与字符级 URL 折行（零截断）**：固定手机宽 `440 px`、正文 `18 px`（行高 `1.42×`）、最小高度 `260 px`；对超过气泡宽度的长钓鱼 URL 做字符级强制换行并动态撑高画布，同时完整绘制顶部 `5G 92%` 状态栏、头像圆标、`Text Message · SMS` 与底部输入框，真实复现 OCR 在实际手机截屏中遇到的背景与状态栏干扰。

### 2.3 监督方式总览（不同路线如何监督）

- **纯文本基线（`n-gram + LR`、`DistilBERT`）**：标准二分类监督——直接以原始文本 `text` 为输入，二值类别 $y \in \{0=\text{legit},\; 1=\text{scam}\}$ 为监督标签；训练完成后在真实 `val.csv` 上标定概率校准温度与分类阈值。
- **两阶段截图基线（`EasyOCR + DistilBERT`）**：不重新训练分类器，直接复用上述已微调的 DistilBERT 权重与阈值，用来纯净测量 OCR 带来的误差增量。
- **端到端 VLM LoRA 微调（`Qwen2.5-VL-3B-Instruct`）**：将每张渲染截图与规则抽取的**原文证据短语**组合成标准指令微调样本 `vlm_{train,val,test}.jsonl`，每条记录把 `(image_path, system_prompt, user_prompt)` 映射到结构化 JSON 字符串 `target_json = {"label": "...", "evidence": "..."}`，通过单通 `-100` 助手独占掩码执行自回归语言建模监督（详见第四章 4.3～4.4 节）。

---

## 三、 Baseline 复现与 DistilBERT 二分类微调

### 3.1 Baseline 体系说明

为了在公平口径下验证端到端 VLM 的真实价值，本项目依次构建了三条由浅入深的 Baseline：
1. **传统机器学习 Baseline**：`Char/Word n-gram + 逻辑回归`（原始文本，1 MB 极轻量端侧对照）；
2. **专用深度学习 Baseline**：`DistilBERT` 二分类全参微调 + LBFGS 温度缩放校准（原始文本）；
3. **两阶段截图 Baseline**：`EasyOCR + DistilBERT`（在同一批 884 张测试截图上运行，用来定量拆分 OCR 错误与分类器错误）。

---

### 3.2 传统 Baseline：`Char/Word n-gram + 逻辑回归`（[`src/baselines/train_ngram.py`](../src/baselines/train_ngram.py)）

#### （1）原理与特征工程
原开源项目需要把分类器塞进 iOS 系统短信过滤扩展（内存红线仅 **25～30 MB**，量化后的 DistilBERT 仍有 ~67 MB 装不下），因此采用**无词表膨胀的特征哈希 + 线性分类器**：
1. **文本规范化**：转小写、把所有阿拉伯数字替换为 `0`（抽象金额/验证码/短码格式而非死记具体数字）、折叠连续空白；
2. **多粒度特征抽取**：对首尾补空格后的字符串提取**字符 3/4/5-gram**（前缀 `c:`，对仿冒域名、拼写变体极敏感）+ **词 unigram**（前缀 `w:`）+ **词 bigram**（前缀 `b:`）；
3. **32 位 FNV-1a 哈希与 $L_2$ 归一化**：将所有特征哈希映射到 $2^{18} = 262,144$ 个固定桶，并用 Python `set` 对单条短信去重（**二值出现特征**：同一片段在一句话里重复多次只计入 1 次，防止刷词放大 logit），得到去重索引集合 $F(x)$ 后，每个特征赋予统一长度归一化权重 $w_j = 1 / \sqrt{|F(x)|}$。推理时同样无需维护任何字符串词表，直接现场切分、实时计算 FNV-1a 桶号并查 `EmbeddingBag` 权重表求和即可。

#### （2）网络结构与训练监督
模型类 `HashedNGramLR` 结构极其简洁：

```text
稀疏哈希索引 F(x) ──▶ nn.EmbeddingBag(262144, 1, mode="sum", per_sample_weights)
                  ──▶ + 可学习偏置 b ──▶ logit z ──▶ Sigmoid σ(z) = P(scam | x)
```

- **监督损失与优化**：标准二元交叉熵 `BCEWithLogitsLoss`，全零初始化，`Adam(lr=0.05, weight_decay=1e-6)`，`batch_size=64`，训练 12 Epoch；总权重文件 [`ngram_model.pt`](../checkpoints/ngram/ngram_model.pt) 仅 **~1.1 MB**，CPU 单条推理 < 1 ms。
- **验证集阈值标定**：在 `val.csv`（854 条）的 219 条真实诈骗概率上按目标召回率 `target_recall = 0.97` 取分位阈值 **`threshold = 0.649732`**。
- **测试集表现（n=884）**：Scam Recall **95.97%** (`tp=238, fn=10`)、Legit FPR **2.36%** (`fp=15, tn=621`)、Precision **94.07%**、**F1 = 95.01%**、Acc **97.17%**。

---

### 3.3 专用深度 Baseline：`DistilBERT` 二分类微调（[`src/baselines/train_distilbert.py`](../src/baselines/train_distilbert.py)）

#### （1）原论文网络结构与细节补充

`DistilBERT`（Sanh et al., NeurIPS 2019, `arXiv:1910.01108`）原论文重点展示参数量/速度与 GLUE 对比表，本身未绘制独立结构图；其骨架直接继承自 **Transformer Encoder**（Vaswani et al., `arXiv:1706.03762`）与 **BERT**（Devlin et al., `arXiv:1810.04805`）。下面依次给出 **Transformer 原论文架构图**、**BERT 原论文预训练/微调架构图**，以及结合 DistilBERT 原论文与本项目 `checkpoints/distilbert/config.json` 细节绘制的 **DistilBERT 完整网络结构图**：

![Transformer 原论文结构图 (Vaswani et al., arXiv:1706.03762 Fig.1)](figures/official/transformer_official_arch.png)

![BERT 原论文预训练与微调结构图 (Devlin et al., arXiv:1810.04805 Fig.1)](figures/official/bert_official_arch.png)

![DistilBERT 网络结构图 (结合原论文与本项目 train_distilbert.py 细节)](figures/arch_distilbert_pipeline.png)

**对照原论文补充的 DistilBERT 关键结构细节**：
1. **知识蒸馏压缩（110M → 66M，缩小 40%、提速 60%）**：学生网络 `DistilBERT` 保留 BERT-base 的隐藏宽度 `d = 768`、多头数 `12`（每头 `64d`）和前馈层宽度 `3072`（GELU 激活），但将编码器层数从 12 层减半为 **6 层**，且直接用教师模型 BERT-base 的隔层权重（偶数层）初始化；
2. **三重预训练蒸馏目标**：原论文预训练阶段联合优化三个损失——掩码语言建模损失 $\mathcal{L}_{\text{mlm}}$、与教师软概率分布对齐的 KL 散度蒸馏损失 $\mathcal{L}_{\text{ce}}$、以及对齐师生隐状态方向的余弦嵌入损失 $\mathcal{L}_{\text{cos}}$；
3. **移除两处冗余组件**：彻底删去 BERT 的 **Segment（`token_type_embeddings`）层** 与末尾 **`tanh Pooler` 层**；在序列分类微调（`DistilBertForSequenceClassification`）时，直接取首 token `[CLS]` 的 768 维隐状态 $h_0$，依次经过 `pre_classifier (768→768) + ReLU + Dropout(0.2) + classifier (768→2)` 输出 2 维 logits $[z_{\text{legit}}, z_{\text{scam}}]$。

#### （2）本项目二分类微调、监督方式与温度缩放校准
- **微调策略与监督损失**：在 7,608 条 `train.csv` 上执行**全参数端到端微调**，使用标准 2 类交叉熵损失 $\mathcal{L} = \text{CrossEntropy}(z, y)$，`max_len = 128`，`batch_size = 32`，`AdamW(lr = 5e-5)` 配合逐 step 线性衰减至 0（`LambdaLR`），训练 **2 个 Epoch**（约 476 步：预训练语义表征已成熟，第 2 轮 `val F1` 已达 96.16%，足以收敛且避免在含合成样本的训练集上过拟合）。工程上同时修复了新版 `transformers 5.x` 默认返回 `token_type_ids` 导致 DistilBERT 报错的问题（`return_token_type_ids=False` + `enc.pop("token_type_ids", None)`）。
- **验证集温度缩放（Temperature Scaling）**：微调后的深度网络往往概率过度自信。我们**冻结全部权重**，仅在 854 条真实 `val` 的原始 logits 上用 `LBFGS(lr=0.1, max_iter=200)` 最小化负对数似然，拟合单一标量温度 $T > 0$：
  $$p_{\text{cal}}(\text{scam} \mid x) = \text{softmax}\!\left(\frac{z(x)}{T}\right)_1$$
  最优温度为 **`T = 1.4072`**，将测试集 10-bin 期望校准误差（ECE）压低至 **`0.0160`**。
- **高召回阈值标定**：基于校准后的 `val` 正样本概率按 `target_recall = 0.97` 锁定决策阈值 **`threshold = 0.8436`**（保存于 `guard_meta.json`）。
- **原始文本测试集表现（n=884）**：Scam Recall **93.15%** (`tp=231, fn=17`)、Legit FPR **1.26%** (`fp=8, tn=628`)、Precision **96.65%**、**F1 = 94.87%**、Acc **97.17%**、ECE **0.0160**。

---

### 3.4 两阶段截图 Baseline：`EasyOCR + DistilBERT` 与误差归因（[`run_ocr_distilbert.py`](../src/baselines/run_ocr_distilbert.py) & [`error_attribution.py`](../src/eval/error_attribution.py)）

- **流水线做法**：对 884 张统一测试截图运行 `EasyOCR`（CRAFT 文本检测 + CRNN 字符识别），通过 5 条 `UI_CHROME_PATTERNS` 正则过滤掉时钟、`5G 92%`、`Text Message · SMS`、`Today HH:MM` 和虚拟发件号等界面壳文字，再把识别文本送入**完全相同的 DistilBERT 权重、`T = 1.4072` 和 `threshold = 0.8436`**。
- **测试集表现（n=884）**：Scam Recall 骤降 **−7.26 个百分点**至 **85.89%** (`tp=213, fn=35`)、FPR **0.16%** (`fp=1, tn=635`)、Precision **99.53%**、**F1 = 92.21%**。
- **原始文本 vs OCR 四象限误差解耦**（对比纯文本 29 错 vs OCR 截图 42 错）：
  - **分类器自身错误**（文本错 ∧ OCR 错）：**20 条（占 OCR 总错 47.62%）**；
  - **纯 OCR 引入错误**（文本对 ∧ OCR 错）：**22 条（占 OCR 总错 52.38%）**，且 **22/22 全部为高危诈骗漏报（0 误报）**！典型根因是深色截图与细体 URL 导致 `$6000 → S6000`、`ope7z.biz/y4dc7 → opezz bizly4dc?`、`5G 92% → 56 92%0`（绕过清洗正则），使 `test_00105` 的 DistilBERT 预测概率从 **95.4%** 断崖跌至 **12.4%**；
  - 偶发翻转对（`ocr_lucky_flips`）：9 条。

![原始文本 vs OCR 截图误差拆分与 VLM 挽回率](../results/figures/error_attribution.png)

---

## 四、 VLM Zero-Shot 测试与 VLM LoRA 微调

### 4.1 基座选型与网络结构（原论文官方图 + 本项目结构图）

为直接跨过 OCR 字符切分瓶颈并同时输出「诈骗判别 + 图中原文依据」，我们选用开源多模态大模型 **`Qwen/Qwen2.5-VL-3B-Instruct`**（约 3.7B 参数）作为统一基座，确保 Zero-shot 与 LoRA 微调严格控制同一底座。

下面先展示 **Qwen2.5-VL 原论文官方架构图**（`arXiv:2502.13923`）与 **LoRA 原论文 Fig. 1 低秩重参数化图**（Hu et al., ICLR 2022, `arXiv:2106.09685`），再给出对照官方 `config.json` 与本项目代码绘制的 **`Qwen2.5-VL-3B + LoRA` 完整网络结构图**：

![Qwen2.5-VL 论文官方网络结构图 (arXiv:2502.13923)](figures/official/qwen2_5_vl_official_arch.jpg)

![LoRA 原论文低秩旁路重参数化原理图 (Hu et al., arXiv:2106.09685 Fig.1)](figures/official/lora_official_reparam.png)

![Qwen2.5-VL-3B + LoRA 完整网络结构图](figures/arch_qwen25vl_lora.png)

**对照原论文与官方 `config.json` 的三段式架构细节**：
1. **Stage 1 · Native Dynamic-Resolution ViT（32 层，冻结）**：
   - 采用 `Conv3D PatchEmbed (2×14×14)`（单张静态图沿时间维复制为 2 帧）保留原生宽高比而不强裁正方形；
   - `hidden_size = 1280`、`num_heads = 16`、`SwiGLU intermediate_size = 3420`、`RMSNorm` + `2D-RoPE`；
   - 核心提速创新：**28 层使用局部 Window Attention（`window_size = 112 px`，即 8×8 patches）**将视觉复杂度降至线性，仅在 **`fullatt_block_indexes = [7, 15, 23, 31]`** 4 层执行全局 Full Attention 聚合整图信息；
   - 本项目在 `AutoProcessor` 中显式收紧像素预算至 **`min_pixels = 64×28²`（50,176） ～ `max_pixels = 200×28²`（156,800）**，刚好保住 `440 px` 宽短信小字的 1:1 清晰度，避免默认大上界触发 2× 无意义上采样。
2. **Stage 2 · 2×2 Spatial Patch Merger（冻结）**：
   - 将空间相邻的 `2×2` 个 14×14 patch 合并为 1 个视觉 token（对应 `28×28 px`），经 2 层 MLP（`1280×4 = 5120 → 5120 (GELU) → 2048`）投影到语言模型隐空间，视觉序列压缩 4 倍（一张 `440×320` 短信截图仅占约 176 个视觉 token）。
3. **Stage 3 · Qwen2.5-3B Causal LM Decoder（36 层，主干冻结 + LoRA 旁路）**：
   - `hidden_size = 2048`、`SwiGLU intermediate_size = 11008`、`RMSNorm`、词表 `vocab_size = 151,936`（词嵌入与 LM Head 权重共享）；
   - **Grouped-Query Attention（GQA）**：`16 Query Heads / 2 KV Heads`（`head_dim = 128`），大幅降低 KV Cache 显存；
   - **Multimodal RoPE（mRoPE）**：将 64 维旋转位置编码拆分为 `[16(Temporal), 24(Height), 24(Width)]`（`rope_theta = 1e6`），精准建模二维短信截图文字的行列位置。

---

### 4.2 Zero-Shot 零样本测试（[`src/vlm/prompts.py`](../src/vlm/prompts.py) & [`infer_vlm.py`](../src/vlm/infer_vlm.py)）

- **统一提示词与确定性解码**：
  - `SYSTEM_PROMPT` 明确设定“帮助老年人与家属核查短信截图的反诈助手，需区分正常通知与各类诈骗并避免误报，始终仅输出合法 JSON”；
  - `USER_PROMPT` 要求输出严格双键 JSON：`{"label": "scam" | "legit", "evidence": "..."}`；
  - 推理采用确定性贪心解码（`do_sample = False`，`max_new_tokens = 110`），配合三级稳健解析器 `parse_vlm_output()`（剥离代码围栏 → 严格 `json.loads` → 正则容错 → 关键词兜底）并独立统计 `valid_json_rate`。
- **884 张测试截图实测结果**：
  - 通用底座虽然能顺利读图并按要求输出判定与证据，但存在极其严重的**过度预警（高误报）问题**：636 条正常短信里误报了 **163 条**，**Legit FPR 高达 25.63%**，Scam Recall **75.81%** (`tp=188, fn=60`)，Precision 仅 **53.56%**，**F1 仅 62.77%**（在 22 条纯 OCR 漏报上挽回 17/22 = 77.27%）。
  - **结论**：通用开源 VLM 虽具备强视觉读图能力，但未针对防诈领域松紧边界校准，无法直接落地，必须进行领域监督微调。

---

### 4.3 V1 与 V2 监督数据如何生成、证据如何具体处理（[`src/data/build_vlm_dataset.py`](../src/data/build_vlm_dataset.py)）

为了 **100% 根治大模型编造解释（幻觉）**，两版微调集都坚持同一底线：**不使用大模型自由改写生成证据，所有 `evidence` 均从原始短信中通过确定性规则提取精确原文子串（100% verbatim）**，再将每条样本打包成 `{"image_path", "label", "evidence", "target_json"}` 写入 `vlm_{train,val,test}.jsonl`。

#### （1）V1 版本监督（全文/整句引用，初版与 5-Epoch 消融对照）
- **Prompt 约束**：要求输出 `"exact quote from the screenshot supporting your decision"`（未禁止整段复制）。
- **证据抽取逻辑（`max_chars = 160`，源自早期 commit `320ae73`）**：
  - **短短信直通（`len <= 160`）**：代码开头直接执行 `if len(clean) <= 160: return clean`。由于英文测试短信中 **93.7%** 本身不超过 160 字符，绝大部分样本直接把**整条短信原封不动照抄**作为 `evidence`（均长 ~115 字符）。
  - **长短信处理（`len > 160`）**：
    1. **两级分句**：先按句末标点与换行符 `(?<=[.!?])\s+|\n+` 切分子句；若整段无句末标点（切分后 `<= 1` 句），退一步按逗号/分号 `[;,]+\s+` 切分；极端情况仍无法切分则直接截断 `clean[:160].strip()`。
    2. **诈骗长短信（`label == "scam"`）**：用 **8 组加权正则**逐句累加打分——① 钓鱼 URL/域名（`+4.0`）、② 紧迫/冻结/截止词（`+3.0`）、③ 诱导操作动词（`+2.5`）、④ 金融/账户/加密货币词（`+2.2`）、⑤ 快递/关税/费词（`+2.2`）、⑥ 中奖/礼品卡/免费诱饵（`+2.2`）、⑦ 电话/WhatsApp/Telegram 联络（`+2.0`）、⑧ 货币金额或 ≥4 位数字（`+1.5`）。按「得分降序、同分靠前优先（`-idx`）」排序后最多选 **2 个整句**（已选 1 句后若后续句得分为 `0` 则提前停止，且拼入第 2 句需满足总长 `<= 160`），再恢复原文顺序以 `" ... "` 拼接并做 `[:160].strip()` 截断兜底。
    3. **正常长短信（`label == "legit"`）**：默认取开头第 1 句 `clauses[0]`；若第 1 句偏短（`< 50` 字符）且与第 2 句空格拼接后总长 `<= 160`，则拼入第 2 句，最后同样做 `[:160].strip()` 兜底。
- **产品痛点发现**：上线测试时发现，V1 训练出的模型输出诊断证据时基本把整段短短信原样复述，老人一眼抓不到关键风险词，且自回归解码长序列耗时偏慢（854 张验证集推理需 **18 分 15 秒**）。

#### （2）V2 版本监督（五级优先级精简高危短语，最终线上部署版）
为彻底解决整段照抄，我们重构了 `build_vlm_dataset.py` 并收紧 `USER_PROMPT`（明确要求输出 2～4 条以 `; ` 分隔的精简原文短语，禁止复制整段）：
- **诈骗样本（`_extract_scam_phrases`）五级优先级原文跨度抽取**：
  1. **P1（最高优先）钓鱼 URL / 仿冒域名 / 短链**：如 `https://cancelrequest-anz.com/`、`ope7z.biz/y4dc7`；
  2. **P2 涉案金额 / 币种 / 免费诱饵**：如 `6234$`、`£150`、`$6000 payouts`；
  3. **P3 紧迫威胁 / 账户冻结 / 法律处罚**：如 `Final Chance`、`fine`、`arrest`、`taken automatically`；
  4. **P4 诱导操作 / 索码 / 拨号**：如 `please access`、`apply here`、`Text YES to 85023`、`Call 0800345 9999`；
  5. **P5 冒充权威实体与高危场景词**：如 `ANZ`、`GOV.UK ALERT`、`USPS`、`parcel`、`lottery`。
  - **去重与限额**：记录每条命中的精确原文区间 `(start, end, priority, text)`，对重叠区间严格保留**优先级更高且更长**的片段；按优先级顺序选取最多 **4 条**且总长 **≤ 110 字符**（确保 P1 网址和 P2 金额永不被丢弃），最后恢复原文出现顺序以 `; ` 拼接；若极端样本未命中正则则回退至最高信息量短子句（≤ 9 词 / 72 字）。
- **正常样本（`_extract_legit_phrases`）**：优先匹配良性通知特征（如 `will never call`、`do not share code`、`order confirmed`，最多 2 条 / 64 字）；普通日常闲聊仅截取首条实质短语的前 **6 词 / 48 字符**，避免模型把正常聊天训成整句复读。
- **重构结果**：全量核验 **100.00% 原文零幻觉**，平均证据长度由 ~115 字压缩至 **~30 字**。

#### （3）同一条真实样本的 V1 vs V2 监督目标对照

| 样本 ID | 原始短信 | V1 监督目标（全文/整句） | V2 监督目标（精简短语） |
| :--- | :--- | :--- | :--- |
| `test_00010`（132 字诈骗） | `ANZ: A transaction of 6234$ has been attempted on your account. if you do not recognise please access https://cancelrequest-anz.com/` | `{"label": "scam", "evidence": "ANZ: A transaction of 6234$ has been attempted on your account. if you do not recognise please access https://cancelrequest-anz.com/"}` | `{"label": "scam", "evidence": "6234$; attempted on your account; please access; https://cancelrequest-anz.com/"}` |
| `test_00001`（42 字正常） | `Orh i tot u say she now still dun believe.` | `{"label": "legit", "evidence": "Orh i tot u say she now still dun believe."}` | `{"label": "legit", "evidence": "Orh i tot u say she"}` |

---

### 4.4 LoRA 微调策略与损失函数设计（[`src/vlm/train_vlm_lora.py`](../src/vlm/train_vlm_lora.py)）

#### （1）LoRA 参数高效微调策略
按照 LoRA 原论文（`arXiv:2106.09685`），对预训练权重矩阵 $W_0 \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ 冻结不更新，并联两个低秩矩阵 $A \in \mathbb{R}^{r \times d_{\text{in}}}$（高斯初始化）和 $B \in \mathbb{R}^{d_{\text{out}} \times r}$（全零初始化，确保训练起点 $\Delta W = 0$）：

$$h = W_0 x + \frac{\alpha}{r} B A x$$

- **注入范围**：冻结全部 ViT、Patch Merger 与 LLM 主干，仅向 36 层 Qwen2.5-3B 解码器的全部 **7 类线性层**（自注意力 `q_proj, k_proj, v_proj, o_proj` + SwiGLU MLP `gate_proj, up_proj, down_proj`）注入 LoRA；
- **核心超参**：`r = 16`、`lora_alpha = 32`（缩放系数 $\alpha/r = 2.0$）、`lora_dropout = 0.05`、`bias = "none"`，可训练参数仅 **37.15M（占总参数 0.98%）**；
- **优化配置**：`AdamW(lr = 2e-4, weight_decay = 0.01)` + 5% Warmup 余弦退火，等效 `batch_size = 16`，梯度裁剪 `max_norm = 1.0`；硬件自适应精度（L4 `SM80+` 用原生 `bf16`，T4 `SM75` 用硬件 `fp16 + GradScaler` 且 LoRA 参数保持 `fp32` 避免溢出），开启 `use_reentrant=False` 梯度检查点与每 100 步断点续训；每轮结束后在 854 张真实 `val` 截图上全量盲测，按最高 `Val F1` 早停保存最优权重。

#### （2）损失函数设计：单通 `-100` 助手独占自回归交叉熵
每条样本通过 `processor.apply_chat_template` 拼成一条完整序列 $s = [x_{\text{prompt}}, y, \text{PAD}]$，其中：
- $x_{\text{prompt}}$（长度 $L_{\text{prompt}}$）：`System Prompt + <|vision_start|> 视觉 tokens <|vision_end|> + User Prompt + <|im_start|>assistant\n`；
- $y = (y_1, \dots, y_T)$：目标 JSON 字符串 + 结束符 `<|im_end|>`；
- $\text{PAD}$：同一 batch 内短样本右侧补齐的 `<|endoftext|>`。

在 `prepare_training_batch()` 中，`_find_assistant_start()` 定位 `<|im_start|>assistant\n`（ID `[151644, 77091, 198]`）结束位置 `plen`，将**前缀题干与右填充 Pad 全部置为 `-100`**（PyTorch `CrossEntropyLoss` 的默认 `ignore_index`）：

$$\tilde{s}_i = \begin{cases} -100, & i \le L_{\text{prompt}} \text{ 或 } s_i = \text{PAD} \\ s_i, & i > L_{\text{prompt}} \text{ 且 } s_i \neq \text{PAD} \end{cases}$$

模型前向执行标准的左移一位（next-token prediction）交叉熵损失，**仅对答案区间的 $T$ 个有效 token 计算平均负对数似然**：

$$\mathcal{L}_{\text{LoRA}}(\Delta\theta) = -\frac{1}{T} \sum_{t=1}^{T} \log P_{\theta_0 + \Delta\theta}\!\left(y_t \mid I,\; x_{\text{prompt}},\; y_{<t}\right)$$

- **设计优势**：梯度 100% 集中在「预测 `scam/legit`（防诈二分类）+ 预测 `evidence`（看图精准摘录高危原词）+ 在 `<|im_end|>` 处规范停止输出」三项目标上，绝不在固定提示词与补齐空白上浪费容量。

#### （3）V1 vs V2 训练曲线与测试集综合评测结果

![五组方案核心指标对比](../results/figures/metrics_comparison.png)

![LoRA 多轮训练与验证集饱和曲线](../results/figures/lora_training_curve.png)

| 模型方法 | 输入模态 | Scam Recall ↑ | Legit FPR ↓ | Precision ↑ | F1 ↑ | Accuracy ↑ | 854 Val 耗时 / 专项表现 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `n-gram + LR` | Raw Text | 95.97% | 2.36% | 94.07% | 95.01% | 97.17% | 权重 1.1 MB |
| `DistilBERT` | Raw Text | 93.15% | 1.26% | 96.65% | 94.87% | 97.17% | `T=1.4072, ECE=0.0160` |
| `EasyOCR + DistilBERT` | Screenshot | 85.89% | **0.16%** | **99.53%** | 92.21% | 95.93% | 52.38% (22/42) 纯 OCR 错 |
| `Zero-shot VLM` | Screenshot | 75.81% | 25.63% | 53.56% | 62.77% | 74.77% | 挽回 17/22 (77.27%) |
| **`LoRA VLM v2`（精简短语 Ep2）** | **Screenshot** | **93.15%** | **1.89%** | **95.06%** | **94.09%** | **96.72%** | **Val 6m16s (3× 提速) · 挽回 21/22 (95.45%)** |
| *`LoRA VLM v1`（全文引用 Ep2·对照）* | *Screenshot* | *97.58%* | *2.83%* | *93.08%* | *95.28%* | *97.29%* | *Val 18m15s · 隐式视觉抄录 CoT* |

- **早停饱和结论**：V1（5-Epoch：`91.79% → 96.00% → 95.98% → 95.58% → 95.71%`）与 V2（3-Epoch：`94.58% → 95.91% → 95.52%`）两条真实 `val` 曲线**一致在 Epoch 2 达到最优峰值**，继续训练会产生过拟合。
- **V1 vs V2 权衡结论**：V1 强迫全文抄录（类似隐式视觉 CoT）换取了更高 Recall/F1；V2 将正常误报率直降 **33%（2.83% → 1.89%）**、推理提速 **3 倍**并原生输出精炼高危短语（如 `test_00010` 盲测输出 `ANZ; please access; https://cancelrequest-anz.com/`），因此作为最终交付模型。

---

### 4.5 重点释疑：VLM 作为语言输出模型，在网页端是否输出「诈骗概率」？阈值如何设置？

这是一个非常容易混淆、也是课堂答辩高频被追问的问题，这里**严格对照本项目真实代码**给出准确说明：

1. **事实澄清：网页端显示「诈骗概率」的不是 VLM，而是判别式基线！**
   - 查看 [`web/app.py`](../web/app.py#L315-L374) 与 [`web/hf_space/app.py`](../web/hf_space/app.py#L290-L383) 可确认：
     - **输出「诈骗概率 = xx%（阈值 = xx%）」的模型**：仅限 **`n-gram + LR`**（Sigmoid 输出概率，阈值 `0.6497`）、**`DistilBERT`** 与 **`EasyOCR + DistilBERT`**（经温度缩放 $T=1.4072$ 后 Softmax 输出概率，阈值 `0.8436`）这三个判别式分类模型；
     - **VLM（Zero-shot 与 LoRA）并不输出诈骗概率，也不设人工概率阈值**：VLM 采用确定性贪心解码（`do_sample = False`），直接生成离散 JSON 字符串 `{"label": "scam" | "legit", "evidence": "..."}`。因此网页端 VLM 结果卡片底栏只显示 `JSON 格式合规 = 是`（以及测试集指标参考），不会伪造概率数字。
2. **那 VLM 的“分类阈值”隐含在哪里？如果想让生成式 VLM 输出概率并调阈值怎么做？**
   - **隐式决策边界**：在贪心解码下，当模型生成完前缀 `{"label": "` 后，下一个位置会在词表 151,936 个 token 中取 logit 最大者——即比较代表诈骗的首子词 `sc`（ID `2388`）与代表正常的首子词 `leg`（ID `1937`）的相对得分，等价于默认阈值 `0.5`；其最终召回率与误报率平衡（Recall 93.15% / FPR 1.89%）是通过训练集正负例比例与交叉熵微调自然内化在权重中的。
   - **若业务需要显式概率与可调阈值（扩展原理）**：可在 `model.generate(..., output_scores=True, return_dict_in_generate=True)` 中定位生成 `"label": "` 后第一步的词表 logits，对二元候选 token 取校准 Softmax：
     $$P(\text{scam} \mid I) = \frac{\exp(z_{\text{sc}} / T)}{\exp(z_{\text{sc}} / T) + \exp(z_{\text{leg}} / T)}$$
     随后即可沿用与 DistilBERT 完全一致的 `val.csv` 验证集分位数标定法，自由调节阈值以偏向极高召回或极低误报。

---

## 五、 网页交付（简要说明）

网页端作为本课题面向老年人与家属的最终交互交付物（[`web/app.py`](../web/app.py)），基于 Gradio 构建，采用高对比度大字号红/绿风险卡片，包含三个核心功能页：
1. **短信/聊天截图检测**：支持切换 `LoRA VLM v2`、`Zero-shot VLM` 与 `EasyOCR + DistilBERT`，展示风险结论及 VLM 原生抽取的高危短语（内置 4 张测试集真实样例，含 `test_00105` OCR 漏报被 LoRA 挽回案例）；
2. **三模型同图横向对比**：一次上传，同屏并排对比三套视觉方案的判定差异；
3. **粘贴短信文本检测**：支持 `DistilBERT` 与 `n-gram + LR` 快速核查纯文本（内置 5 条测试短信）。

![适老化防诈网页三模型横向对比实机界面](../results/figures/web_demo_compare.png)

**交付访问与复现入口**：
- **永久在线体验（Hugging Face Space）**：https://huggingface.co/spaces/brightml/check-with-us
- **Colab 课堂演示兜底**：运行 [`notebooks/06_web_demo.ipynb`](../notebooks/06_web_demo.ipynb) 一键生成 72 小时公网体验链接；
- **本地一键复现**：克隆仓库后依次执行 `pip install -r requirements.txt` → `python -m src.utils.download_release_artifacts` → `python web/app.py --port 7860`。
