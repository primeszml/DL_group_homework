# Check With Us（诈骗信息识别）— 项目全流程技术文档

> 本文档按本项目的实际推进顺序整理：**① 需求调研 → ② 数据集处理与手机截图生成 → ③ 基线复现与 DistilBERT 微调及 OCR 误差归因 → ④ VLM 零样本测试与 LoRA 微调 → ⑤ 网页交付**。所有数据规模、模型参数、公式、代码路径与评测结果均与本仓库源码及 `results/metrics/*.json` 严格一致。

---

## 一、 需求调研

### 1.1 面向老年群体的场景痛点与核心需求

随着移动支付与政务、物流通知全面转向短信与即时通讯，老年群体成为电信短信钓鱼的主要受害人群。高发诈骗场景主要集中在三类：
1. **冒充银行与金融机构**（`bank_alert` / `other`）：伪造异常扣款、账户冻结通知，利用“24 小时内停用”等紧迫话术诱导点击仿冒域名或泄露验证码；
2. **冒充快递与缴费通知**（`delivery`）：假冒 USPS、Royal Mail、PostNord、DHL 等物流机构，以“地址不全、包裹滞留需补缴派送费或关税”骗取银行卡信息；
3. **冒充亲友、官方与中奖投资**（`impostor` / `prize` / `investment` / `gift_card`）：伪装政府罚款或补贴申领、子女急用钱或高额中奖诱骗。

面向老年人的防诈工具需要同时平衡四项核心目标：
- **较高召回率（Scam Recall ↑）**：尽量减少高危银行、快递与亲友诈骗漏报，守住老人财产底线；
- **较低误报率（Legit FPR ↓）**：老人日常同样接收真实验证码、账单与亲友聊天，若频繁误拦会迅速消耗信任导致关闭软件；
- **手机截图直接识别**：老年人通常不习惯长按复制短信，最自然的求助动作是直接手机截屏发给子女或工具核验；
- **原图短语依据**：仅给出一个黑盒“高风险”难以说服老人放弃转账，模型需要直接从原图中摘出可疑链接、涉案金额与威胁措辞辅助核实。

### 1.2 现有代表产品调研与本项目改进方向

| 产品 / 项目 | 目标人群 | 核心机制 | 主要优势 | 现存局限 |
| :--- | :--- | :--- | :--- | :--- |
| **国家反诈中心 App** | 国内全年龄段 | 官方涉诈号码/网址黑名单 + 多通道预警 | 权威性高、覆盖来电/短信/App | 更依赖已知黑名单，对新型聊天截图话术缺少逐词语义解释 |
| **手机系统自带过滤**（iOS / Android） | 普通手机用户 | 端侧关键词规则 + 轻量统计分类器 | 系统集成、响应极快、隐私不出端 | 仅处理原生纯短信，无法识别微信等第三方聊天截图，无风险依据说明 |
| **Truecaller** | 海外手机用户 | 全球众包标记 + 号码声誉库 | 已知骚扰号段覆盖广 | 强依赖号码库，面对一次性虚拟号或新注册短链易漏报 |
| **原开源项目 Check With Us**（`builtbyd3v/checkwithus`） | 老年人及协助核实的家属 | 端侧 `n-gram + 逻辑回归` / `DistilBERT` + 家属核验 | 聚焦老人与家属场景，重视低误报控制 | 仅处理纯文本短信，无手机截图基准与端到端识图能力，也无法输出原图短语依据 |

**调研结论**：本项目在完整复现原 `Check With Us` 双纯文本基线的基础上，从**手机截图基准构建**、**两阶段 OCR 误差归因**、**端到端 VLM（零样本与 LoRA 微调）**与**适老化多模态交互网页**四个维度完成系统扩展。

---

## 二、 数据集处理与手机截图生成

### 2.1 官方数据来源与严格防泄漏划分（[`src/data/download_data.py`](../src/data/download_data.py)）

项目采用上游 [builtbyd3v/checkwithus/ml/data](https://github.com/builtbyd3v/checkwithus/tree/main/ml/data) 公开英文短信数据集，主数据集共 **9,346 条**（`legit` 6,382 条占 68.3%，`scam` 2,964 条占 31.7%），另附 85 条独立合成探测集 `probe.csv`。

| 数据子集 | 样本数 | 诈骗 (`scam`) | 正常 (`legit`) | 数据来源构成 | 用途与防泄漏原则 |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **`train.csv`** | **7,608** | 2,497 (32.8%) | 5,111 (67.2%) | `mendeley_smishing` (2,419)、`clove_india_sms` (2,076)、`aitl_scam_dialogues` (1,526)、`ncsu_sms_phishing` (1,066)、`synthetic` (455)、`uci_sms_spam` (66) | 仅用于模型训练；全部合成与对话扩充样本严格限制在训练集 |
| **`val.csv`** | **854** | 219 (25.6%) | 635 (74.4%) | **100% 真实短信**：`mendeley` (654)、`ncsu` (168)、`uci` (32) | 仅用于温度缩放校准、决策阈值标定与 VLM 多轮早停选优 |
| **`test.csv`** | **884** | 248 (28.1%) | 636 (71.9%) | **100% 真实短信**：`mendeley` (665)、`ncsu` (192)、`uci` (27)；细分 `other` (105)、`delivery` (35)、`prize` (34)、`bank_alert` (34)、`impostor` (32)、`investment` (6)、`gift_card` (2) | 全程严格隔离，**单次最终盲测**，不参与任何调参 |
| **`probe.csv`** | 85 | 55 (64.7%) | 30 (35.3%) | 人工构造边界探测样本 | 补充泛化探测 |

**数据规范与对齐处理**：
1. 直接沿用上游公开划分，验证集（854 条）与测试集（884 条）均为 100% 真实短信，合成扩充样本严格限制在训练集内；
2. 拉取阶段清洗空值、统一标签小写，并在首列写入全局唯一主键 `sample_id`（如 `train_00000`、`test_00105`），确保原始文本、渲染截图、OCR 识别文本与所有模型逐条预测精确一一对应。

### 2.2 多风格手机短信截图生成（[`src/data/render_screenshots.py`](../src/data/render_screenshots.py)）

原数据集仅有纯文本，为构造与原始文本严格对齐的截图基准，本项目用 Pillow 批量将全部 **9,346 条**样本渲染为手机聊天界面 PNG 截图，设计了三项关键约束：
1. **跨设备像素级确定性**：对每条样本用 `SHA-256(f"{seed}:{sample_id}")`（`seed=42`）派生独立随机数生成器，保证任意机器重跑生成完全一致的 884 张测试截图；
2. **严防视觉标签泄漏**：**3 种界面主题**（`ios_light` 浅灰气泡、`ios_dark` 深色黑底白字、`android_light` 浅蓝气泡）、**顶部时钟**（`08:00～21:59`）与**虚拟发件号**（美国号码 / 英国手机号 / 5 位短码）均**独立于真实标签 `label`** 随机采样，杜绝视觉外观作弊；
3. **动态画布与字符级网址折行（无截断）**：固定手机宽度 `440 px`、正文 `18 px`（行高 `1.42×`）、最小高度 `260 px`；对超过气泡宽度的长钓鱼网址按字符强制折行并动态撑高画布，同时完整绘制顶部 `5G 92%` 状态栏、头像圆标、`Text Message · SMS` 与底部输入框，真实复现手机截屏的界面元素。

### 2.3 不同路线的监督方式总览

- **纯文本基线（`n-gram + 逻辑回归`、`DistilBERT`）**：标准二分类监督——直接以原始文本为输入、二值类别 $y \in \{0=\text{legit},\; 1=\text{scam}\}$ 为标签；训练完成后在真实 `val.csv` 上标定温度参数与分类阈值。
- **两阶段截图基线（`EasyOCR + DistilBERT`）**：不重新训练分类器，直接复用上述已微调的 DistilBERT 权重、温度与阈值，纯粹度量 OCR 环节引入的误差增量。
- **端到端 VLM LoRA 微调（`Qwen2.5-VL-3B-Instruct`）**：将每张截图与规则从原短信截取的短语依据打包为 `vlm_{train,val,test}.jsonl`，把 `(image_path, system_prompt, user_prompt)` 映射到目标 JSON 回复 `{"label": "...", "evidence": "..."}`，将前缀与补齐位标签置为 `-100`，仅在目标回复区计算自回归交叉熵损失。

---

## 三、 基线复现、DistilBERT 微调与 OCR 误差归因

### 3.1 传统基线：`Char/Word n-gram + 逻辑回归`（[`src/baselines/train_ngram.py`](../src/baselines/train_ngram.py)）

![n-gram + 逻辑回归网络结构图](figures/arch_ngram_pipeline.png)

#### （1）特征工程与线性层本质
面向手机端低内存短信过滤扩展（如 iOS 内存上限约 25～30 MB），采用无需维护字符串词表的特征哈希 + 单层线性分类器：
1. **文本规范化**：转小写、将全部数字替换为 `0`（抽象金额与编号格式）、折叠连续空白；
2. **多粒度切片**：提取字符 3/4/5-gram（前缀 `c:`）与词 1/2-gram（前缀 `w:`、`b:`）；
3. **FNV-1a 哈希与长度归一化**：通过 32 位 FNV-1a 哈希映射到 $2^{18} = 262,144$ 维空间，单条去重保留二值特征集合 $F(x)$，并赋予统一权重 $1/\sqrt{|F(x)|}$；
4. **单层线性分类器**：本质为 262,144 维线性层 $z = w^\top x + b$ 接 Sigmoid；PyTorch 中通过 `nn.EmbeddingBag(262144, 1, mode="sum")` 按命中索引稀疏查表求和实现，与向量内积完全等价。

#### （2）训练配置、纯文本表现与截图局限实测
- **训练与阈值**：二元交叉熵 `BCEWithLogitsLoss`，`Adam(lr=0.05, weight_decay=1e-6)`，`batch_size=64`，训练 12 轮；权重文件 [`ngram_model.pt`](../checkpoints/ngram/ngram_model.pt) 仅约 **1.1 MB**，CPU 单条推理 **< 1 ms**；在 `val.csv` 上按 97% 目标召回确定阈值 **`0.649732`**。
- **纯文本测试表现（n=884）**：诈骗召回率 **95.97%** (`tp=238, fn=10`)、正常误报率 **2.36%** (`fp=15, tn=621`)、精确率 **94.07%**、**F1 = 95.01%**、准确率 **97.17%**。
- **截图接入局限实测（`test_00105`）**：原始纯文本下模型激活 375 维特征（`logit = +0.9771`），输出 **72.65%** 准确拦截，最强正向特征为货币片段 `c: $0`（`+0.231`）与 `c:$00`（`+0.184`）；经 EasyOCR 将深色截图中的 `$6000` 错识为 `S6000` 后两项货币特征消失，状态栏噪声又将特征数拉高至 449 维稀释权重，导致 `logit` 跌至 `-0.9388`、概率骤降至 **28.12%** 发生漏报。

---

### 3.2 专用深度基线：`DistilBERT` 二分类微调（[`src/baselines/train_distilbert.py`](../src/baselines/train_distilbert.py)）

#### （1）原论文架构与本项目结构图

`DistilBERT`（Sanh et al., NeurIPS 2019, `arXiv:1910.01108`）继承自 **Transformer Encoder**（Vaswani et al., `arXiv:1706.03762`）与 **BERT**（Devlin et al., `arXiv:1810.04805`）。下面依次给出原论文结构图与本项目 `DistilBERT` 完整结构图：

![Transformer 原论文结构图 (Vaswani et al., arXiv:1706.03762 Fig.1)](figures/official/transformer_official_arch.png)

![BERT 原论文预训练与微调结构图 (Devlin et al., arXiv:1810.04805 Fig.1)](figures/official/bert_official_arch.png)

![DistilBERT 网络结构图 (结合原论文与本项目 train_distilbert.py 细节)](figures/arch_distilbert_pipeline.png)

**核心结构特点**：
1. **知识蒸馏压缩（110M → 66M）**：保留隐层宽度 `768`、多头数 `12` 与前馈宽度 `3072`，将 12 层编码器减半为 **6 层**并用教师模型隔层权重初始化，预训练阶段联合优化掩码语言建模、教师软分布 KL 散度与隐状态余弦对齐三重蒸馏损失；
2. **精简组件与分类头**：移除了 `token_type_embeddings` 与末尾 `tanh Pooler`；微调时取 `[CLS]` 顶层向量依次经 `pre_classifier (768→768) + ReLU + Dropout(0.2) + classifier (768→2)` 输出二分类 logits。

#### （2）全量微调、温度缩放校准与测试表现
- **全量微调**：在 7,608 条训练集上使用二类交叉熵、`max_len = 128`、`batch_size = 32`、`AdamW(lr = 5e-5)` + 线性衰减微调 **2 轮**（约 476 步），并在编码阶段显式关闭 `token_type_ids` 兼容新版 `transformers`。
- **验证集温度缩放校准**：冻结微调参数，在 854 条真实验证集原始 logits 上优化温度系数 **`T = 1.4072`**：
  $$p_{\text{cal}}(\text{scam} \mid x) = \text{softmax}\!\left(\frac{z(x)}{T}\right)_1$$
  在不改变样本排序的前提下平滑过度自信概率，将测试集期望校准误差（ECE）降至 **`0.0160`**；随后按 97% 目标召回确定分类阈值 **`0.8436`**。
- **原始文本测试表现（n=884）**：诈骗召回率 **93.15%** (`tp=231, fn=17`)、正常误报率降至 **1.26%** (`fp=8, tn=628`)、精确率 **96.65%**、**F1 = 94.87%**、准确率 **97.17%**。

---

### 3.3 两阶段截图基线：`EasyOCR + DistilBERT` 与误差归因（[`run_ocr_distilbert.py`](../src/baselines/run_ocr_distilbert.py) & [`error_attribution.py`](../src/eval/error_attribution.py)）

- **两阶段流程**：对 884 张统一测试截图运行 `EasyOCR` 提取文字，使用正则过滤顶部时钟、`5G 92%`、`Text Message · SMS`、`Today HH:MM` 与虚拟发件号等非正文元素，再送入**完全相同的 DistilBERT 权重、`T = 1.4072` 与阈值 `0.8436`**。
- **测试集表现（n=884）**：诈骗召回率骤降 **−7.26 个百分点**至 **85.89%** (`tp=213, fn=35`)，漏报数量由 17 条增至 35 条；正常误报率 **0.16%** (`fp=1, tn=635`)、精确率 **99.53%**、**F1 = 92.21%**。
- **原始文本 vs OCR 四象限误差拆分**（纯文本 25 错 vs OCR 截图 36 错）：
  - **分类器自身固有错误**（原文错 ∧ OCR 错）：**17 条（占 OCR 总错 47.22%，含 16 漏报 + 1 误报）**；
  - **纯 OCR 识别引入错误**（原文对 ∧ OCR 错）：**19 条（占 OCR 总错 52.78%）**，且 **19/19 全部表现为高危诈骗漏报（0 误报）**。典型错例包括深色截图与细体网址下的 `$6000 → S6000`、`ope7z.biz/y4dc7 → opezz bizly4dc?`、`/2 → lz`、`// → Il`，使 `test_00105` 的 DistilBERT 预测概率从 **95.38%** 跌至 **12.38%**；
  - 偶发翻转样本（`ocr_lucky_flips`）：**8 条**（7 条原误报翻回正常 + 1 条原漏报翻为命中，故漏报满足 `17 − 1 + 19 = 35`）。

![原始文本 vs OCR 截图误差拆分与 VLM 挽回率](../results/figures/error_attribution.png)

---

## 四、 VLM 零样本测试与 LoRA 微调

### 4.1 基座选型与网络结构

选用开源视觉语言模型 **`Qwen/Qwen2.5-VL-3B-Instruct`**（约 3.79B 参数）作为统一基座，确保零样本与 LoRA 微调严格控制同一底座。下面依次给出 Qwen2.5-VL 论文原图、LoRA 原论文低秩旁路图与本项目完整架构图：

![Qwen2.5-VL 论文官方网络结构图 (arXiv:2502.13923)](figures/official/qwen2_5_vl_official_arch.jpg)

![LoRA 原论文低秩旁路重参数化原理图 (Hu et al., arXiv:2106.09685 Fig.1)](figures/official/lora_official_reparam.png)

![Qwen2.5-VL-3B + LoRA 完整网络结构图](figures/arch_qwen25vl_lora.png)

**三段式多模态前向细节**：
1. **动态视觉编码器（冻结）**：原生支持可变宽高比而不强裁正方形，使用局部窗口注意力与全局注意力结合提取二维文字特征；本项目将输入像素预算锁定为 `min_pixels = 64×28²` ～ `max_pixels = 200×28²`，保留 `440 px` 宽短信截图细字清晰度，同时避免多余上采样；
2. **`2×2` 空间合并层（冻结）**：将相邻 4 个 `14×14` 图像块合并为 1 个视觉 token 并经 MLP 映射至语言模型维度，序列长度压缩 4 倍；
3. **语言解码器（主干冻结 + LoRA 旁路）**：拼接视觉特征与提示词后，借助多模态旋转位置编码（mRoPE）与分组查询注意力（GQA）自回归生成结构化 JSON。

---

### 4.2 零样本基线测试（[`src/vlm/prompts.py`](../src/vlm/prompts.py) & [`infer_vlm.py`](../src/vlm/infer_vlm.py)）

- **提示词与贪心解码**：要求模型阅读截图后输出标准 JSON `{"label": "scam" | "legit", "evidence": "..."}`，采用确定性贪心解码（`do_sample = False`，`max_new_tokens = 110`）配合三级稳健解析器（剥离代码围栏 → 标准 `json.loads` → 正则容错 → 关键词兜底）。
- **884 张测试截图实测结果**：零样本模型可直接读出细字内容，但由于通用安全对齐偏保守，在 636 条正常短信中误报 **163 条**，**正常误报率高达 25.63%**，诈骗召回率 **75.81%**、精确率 **53.56%**、**F1 仅 62.77%**，必须通过领域监督微调校准判别边界。

---

### 4.3 V1 与 V2 两版监督数据构造（[`src/data/build_vlm_dataset.py`](../src/data/build_vlm_dataset.py)）

两版微调数据的核心原则一致：**所有 `evidence` 均通过确定性规则从原始短信逐字截取，不使用大模型自由改写**，随后与渲染截图配对写入 `vlm_{train,val,test}.jsonl`。

#### （1）V1 对照版（整句引用）
- `len <= 160` 字符的短短信直接保留全文（覆盖 93.7% 的英文短信），超过 160 字符的长短信按句切分后根据网址、紧迫词、金融/快递/中奖关键词打分选取最多 2 个子句；
- 平均依据长度约 **115 字符**，导致模型习惯整段复述短信，老年用户阅读抓不住重点且 854 张验证集推理耗时达 **18 分 15 秒**。

#### （2）V2 推荐版（精简原图短语，线上部署）
- **诈骗样本**：依次按**钓鱼网址/域名 → 涉案金额/免费诱饵 → 紧迫威胁/账户冻结 → 诱导操作/拨号索码 → 冒充权威机构**提取最多 4 条不重叠原图短语（总长 ≤ 110 字符，按原文顺序以 `; ` 拼接）；
- **正常样本**：优先提取良性安全提示，普通日常闲聊仅保留前 6 词（≤ 48 字符）；
- **效果**：所有短语 100% 逐字出自原图，平均长度压缩至约 **30 字符**，验证集推理提速约 **3 倍**（缩短至 **6 分 16 秒**）。

| 样本编号 | 原始短信 | V1 监督目标（整句引用） | V2 监督目标（精简短语） |
| :--- | :--- | :--- | :--- |
| `test_00010`（诈骗） | `ANZ: A transaction of 6234$ has been attempted on your account. if you do not recognise please access https://cancelrequest-anz.com/` | `{"label": "scam", "evidence": "ANZ: A transaction of 6234$ has been attempted on your account. if you do not recognise please access https://cancelrequest-anz.com/"}` | `{"label": "scam", "evidence": "6234$; attempted on your account; please access; https://cancelrequest-anz.com/"}` |
| `test_00001`（正常） | `Orh i tot u say she now still dun believe.` | `{"label": "legit", "evidence": "Orh i tot u say she now still dun believe."}` | `{"label": "legit", "evidence": "Orh i tot u say she"}` |

---

### 4.4 LoRA 参数高效微调、损失函数与多轮消融（[`src/vlm/train_vlm_lora.py`](../src/vlm/train_vlm_lora.py)）

#### （1）LoRA 微调配置
对冻结的预训练权重矩阵 $W_0$ 并联低秩增量矩阵 $A$ 与 $B$：

$$h = W_0 x + \frac{\alpha}{r} B A x$$

- **注入位置与规模**：冻结视觉编码器、空间合并层与语言模型主干，在语言解码器的注意力投影（`q_proj, k_proj, v_proj, o_proj`）与前馈投影（`gate_proj, up_proj, down_proj`）插入 LoRA（`r = 16, lora_alpha = 32, lora_dropout = 0.05`），可训练参数仅 **37.15M（约 0.98%）**；
- **优化器与早停**：`AdamW(lr = 2e-4, weight_decay = 0.01)` + 5% 预热余弦退火，等效批大小 16，启用梯度检查点与每 100 步断点续训；每轮结束后在 854 张真实验证截图上评估并保存最优权重。

#### （2）仅在目标回复区计算交叉熵损失
对单条样本拼接后的完整序列 $s = [x_{\text{prompt}}, y, \text{PAD}]$，定位 `<|im_start|>assistant\n` 结束位置 $L_{\text{prompt}}$，将系统提示、视觉特征、用户问题与右填充位标签置为 `-100`：

$$\tilde{s}_i = \begin{cases} -100, & i \le L_{\text{prompt}} \text{ 或 } s_i = \text{PAD} \\ s_i, & i > L_{\text{prompt}} \text{ 且 } s_i \neq \text{PAD} \end{cases}$$

交叉熵损失仅在目标 JSON 回复及结束符 `<|im_end|>` 的 $T$ 个 token 上反向传播：

$$\mathcal{L}_{\text{LoRA}}(\Delta\theta) = -\frac{1}{T} \sum_{t=1}^{T} \log P_{\theta_0 + \Delta\theta}\!\left(y_t \mid I,\; x_{\text{prompt}},\; y_{<t}\right)$$

#### （3）训练曲线与 884 测试集全量对比

![五组方案核心指标对比](../results/figures/metrics_comparison.png)

![LoRA 多轮训练与验证集曲线](../results/figures/lora_training_curve.png)

| 模型方法 | 输入模态 | 召回率 ↑ | 误报率 ↓ | 精确率 ↑ | F1 ↑ | 准确率 ↑ | 关键说明 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `n-gram + 逻辑回归` | 原始文本 | 95.97% | 2.36% | 94.07% | 95.01% | 97.17% | 权重约 1.1 MB |
| `DistilBERT` | 原始文本 | 93.15% | 1.26% | 96.65% | 94.87% | 97.17% | 温度 `T=1.4072`，期望校准误差 `0.0160` |
| `EasyOCR + DistilBERT` | 手机截图 | 85.89% | **0.16%** | **99.53%** | 92.21% | 95.93% | 52.78% (19/36) 为纯 OCR 引入漏报 |
| `Zero-shot VLM` | 手机截图 | 75.81% | 25.63% | 53.56% | 62.77% | 74.77% | 未微调前正常误报率偏高 |
| **`LoRA VLM v2`（精简短语第 2 轮）** | **手机截图** | **93.15%** | **1.89%** | **95.06%** | **94.09%** | **96.72%** | **验证 6 分 16 秒（提速约 3×）· 召回追平纯文本 DistilBERT** |
| *`LoRA VLM v1`（整句引用第 2 轮·对照）* | *手机截图* | *97.58%* | *2.83%* | *93.08%* | *95.28%* | *97.29%* | *验证 18 分 15 秒 · 挽回 18/19 (94.74%) OCR 漏报* |

- **早停结论**：V1（5 轮：`91.79% → 96.00% → 95.98% → 95.58% → 95.71%`）与 V2（3 轮：`94.58% → 95.91% → 95.52%`）均在**第 2 轮**达到真实验证集峰值，继续训练略微过拟合。
- **方案选型**：V2 将正常误报率由 V1 的 2.83% 降低至 **1.89%**（降幅 33%），验证推理提速约 3 倍，并直接输出精简原图短语，因此选作线上最终部署模型。

---

### 4.5 常见问题释疑：VLM 在网页端是否输出诈骗概率与阈值？

1. **网页端区分展示判别式概率与生成式 JSON**：
   - `n-gram + 逻辑回归`（阈值 `0.6497`）、`DistilBERT` 与 `EasyOCR + DistilBERT`（温度 `T=1.4072`，阈值 `0.8436`）是判别式分类模型，网页卡片如实展示连续诈骗概率、分类阈值与原始线性得分/logits；
   - `Zero-shot VLM` 与 `LoRA VLM v2` 是生成式模型，在贪心解码（`do_sample = False`）下直接输出离散 JSON，网页卡片直接展示未经修饰的原始 JSON 文本，不伪造概率值。
2. **如需扩展显式概率与可调阈值**：可在 `model.generate(..., output_scores=True, return_dict_in_generate=True)` 中提取生成 `"label": "` 后第一步词表 logits 中正负类首子词（`sc` 与 `leg`）的得分做温度校准 Softmax：
   $$P(\text{scam} \mid I) = \frac{\exp(z_{\text{sc}} / T)}{\exp(z_{\text{sc}} / T) + \exp(z_{\text{leg}} / T)}$$
   随后即可沿用验证集分位数标定法自由调节召回与误报权衡。

---

## 五、 网页交付说明

网页端作为面向老年人与家属的最终交互系统（[`web/app.py`](../web/app.py) 与 [`web/hf_space/app.py`](../web/hf_space/app.py)），基于 Gradio 构建，采用高对比度大字号界面，提供三个核心功能页：
1. **截图防诈检测**：支持切换 `LoRA VLM v2`、`Zero-shot VLM`、`EasyOCR + DistilBERT` 与 `EasyOCR + n-gram` 四种方案，内置 4 张带真实标答的测试集样例（含 `test_00105`），自动核验预测是否与标答一致并展示模型原始输出；
2. **四模型同图对比**：一次上传，以 2×2 卡片同屏并排对比两套 OCR 基线与两套端到端 VLM 的判决差异、标答核验结果与原始输出；
3. **纯文本检测**：默认提供「双模型并行对比（n-gram + DistilBERT）」，并支持单模型检测与原始特征权重/logits 查看（内置 5 条带标答测试短信）。

![适老化防诈网页四模型同图对比实机界面](../results/figures/web_demo_compare.png)

**交付访问与复现入口**：
- **永久在线体验（Hugging Face Space）**：https://huggingface.co/spaces/brightml/check-with-us
- **Colab 课堂演示兜底**：运行 [`notebooks/06_web_demo.ipynb`](../notebooks/06_web_demo.ipynb) 一键生成 72 小时公网体验链接；
- **本地一键复现**：克隆仓库后依次执行 `pip install -r requirements.txt` → `python -m src.utils.download_release_artifacts` → `python web/app.py --port 7860`。
