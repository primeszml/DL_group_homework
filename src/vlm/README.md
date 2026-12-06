# `src/vlm/` — 开源视觉语言模型（Qwen2.5-VL-3B）零样本推理与端到端 LoRA 微调

本目录是本项目的核心创新模块，基于统一开源多模态基座 **`Qwen/Qwen2.5-VL-3B-Instruct`** 实现端到端手机短信截图防诈判别与原文高危短语抽取，严格控制基座一致以对比 **Zero-shot VLM** 与 **LoRA 微调 VLM（v1 全文引用 vs v2 精简短语）** 的性能与可解释性差异。

---

## 一、 基座模型结构与动态视觉分辨率机制

![Qwen2.5-VL 论文官方网络结构图](../../docs/figures/official/qwen2_5_vl_official_arch.jpg)

![Qwen2.5-VL-3B-Instruct 完整网络结构、LoRA 微调改动与单通 -100 监督机制](../../docs/figures/arch_qwen25vl_lora.png)

> 完整逐层官方 `config.json` 参数（32 层 ViT 含 28 层 Window + `[7, 15, 23, 31]` 4 层 Full Attention、2×2 Merger `5120→2048`、36 层 Qwen2.5-3B GQA `16Q/2KV` + `mRoPE [16,24,24]`）及网页部署改造详解见 [`docs/模型网络结构与训练部署改动详解.md`](../../docs/模型网络结构与训练部署改动详解.md)。

本项目选用 **`Qwen/Qwen2.5-VL-3B-Instruct`**（约 3.7B 总参数），其端到端多模态架构由三大组件构成：

```text
手机短信截图 (440 × H RGB)
   │
   ▼  [1. 原生动态分辨率 ViT 视觉编码器]
      - 支持可变宽高比，无需强制裁切为正方形，避免短信长图文字压扁失真
      - 以 14×14 像素为基本 patch，引入 2D RoPE 与局部窗口注意力保留精确文字空间排布
   │
   ▼  [2. 2×2 空间 Patch Merger（跨模态 MLP 投影器）]
      - 将相邻 2×2 个视觉 patch 压缩为 1 个视觉 token（等效 28×28 像素/token）
      - 线性映射至语言模型隐空间维度，大幅降低长文本截图的视觉序列长度
   │
   ▼  [3. Qwen2.5-3B 自回归因果语言模型（Causal LM）]
      - 将 <|vision_start|>...视觉 token...<|vision_end|> 与 System/User 指令 token 统一拼接
      - 借助 3B 现代 LLM 的多国银行/快递/政府实体世界知识，直接自回归生成结构化 JSON 结论与原文证据
```

### 动态分辨率像素预算裁剪（核心工程设定）
在 `AutoProcessor.from_pretrained`（[`train_vlm_lora.py`](train_vlm_lora.py#L214)、[`infer_vlm.py`](infer_vlm.py#L74-L78)）中显式收紧像素区间：
- `min_pixels = 64 × 28 × 28`（50,176 像素）
- `max_pixels = 200 × 28 × 28`（156,800 像素）

**设计依据**：本项目统一短信截图宽度为 `440 px`、典型高度 `260～360 px`（原生像素约 `114k～158k`）。将 `max_pixels` 锁定在 `200×28²` 可在保持小字号 URL 与货币符号 **1:1 原生清晰度**的前提下，彻底避免默认高上界引发的 2 倍无意义上采样，使视觉 token 数、显存占用与训练耗时显著下降。

---

## 二、 零样本推理与三级稳健结构化解析（[`prompts.py`](prompts.py) & [`infer_vlm.py`](infer_vlm.py)）

### 1. 提示词与确定性解码协议
- **统一对话模板（`build_chat_messages`）**：采用 `system + user([image, text])` 多模态对话格式，约束模型仅输出含 `label`（`"scam"` 或 `"legit"`）与 `evidence`（2～4 条以 `; ` 分隔的原文高危短语，禁止抄录整句）的单一 JSON 对象；
- **推理配置**：确定性贪心解码（`do_sample=False`），`max_new_tokens=110`，采用 **左填充（`padding_side="left"`）** 支持 GPU 批推理（`--batch-size 8` 提速 4～6×），并以 JSONL 按 `sample_id` 实时落盘支持断点续跑。

### 2. 三级稳健解析器（`parse_vlm_output`）
1. **标准 JSON 解析**：剥离可能出现的 Markdown ```` ```json ```` 围栏后，匹配最外层 `{...}` 并调用 `json.loads()` 校验 `label ∈ {"scam", "legit"}`（记为 `valid_json=True`）；
2. **正则容错回退**：当 JSON 存在未转义引号等轻微格式瑕疵时，用 `_LABEL_RE` 与 `_EVIDENCE_RE` 抽取字段（记为 `valid_json=False`）；
3. **关键词安全兜底**：极端异常文本按关键词回退，确保 884 条测试集零崩溃。

> **零样本基线诊断**：未微调的 `Qwen2.5-VL-3B` 虽然取得 **100.00% JSON 合规率**，但由于通用安全对齐策略偏保守，在 636 条正常短信中误拦 163 条（**FPR 高达 25.63%**，Test F1 仅 **62.77%**），验证了领域监督微调的必要性。

---

## 三、 LoRA 微调策略（[`train_vlm_lora.py`](train_vlm_lora.py)）

### 1. 参数高效低秩注入（PEFT LoRA）
冻结视觉编码器、Patch Merger 与语言模型全部预训练主权重 $W_0$，仅向 LLM 全部 **7 类线性投影层**注入低秩增量旁路：
$$W = W_0 + \Delta W = W_0 + \frac{\alpha}{r} B A, \quad A \in \mathbb{R}^{r \times d_{\text{in}}},\; B \in \mathbb{R}^{d_{\text{out}} \times r}$$

| 配置项 | 参数值 | 说明 |
| :--- | :--- | :--- |
| 注入目标层 `target_modules` | `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj` | 覆盖全部自注意力与 SwiGLU FFN 线性层 |
| 低秩维度与缩放 | `r = 16`, `lora_alpha = 32`（$\alpha/r = 2.0$） | 兼顾表达容量与防过拟合 |
| 正则化与偏置 | `lora_dropout = 0.05`, `bias = "none"` | 标准因果语言模型配置（`task_type="CAUSAL_LM"`） |
| 可训练参数占比 | 约 **0.98%**（适配器权重 ~135 MB） | 保留 3B 基座通用多模态读图与世界知识 |
| 优化器与学习率调度 | `AdamW(lr=2e-4, weight_decay=0.01)` + 5% Warmup 余弦退火 | 梯度裁剪 `max_norm = 1.0` |
| 等效批大小 `effective_batch_size` | `16`（如 `micro_bs=4 × grad_accum=4`） | 在 T4/L4 上稳定收敛 |
| 早停选优策略 | 每轮在 **854 张真实 `val` 截图**盲测，按最高 `Val F1` 覆写最优权重 | 严格隔离 884 张 `test` 盲测集 |

---

## 四、 微调的监督方式（Single-Pass Assistant-Only `-100` 掩码）

本项目采用**端到端指令微调（Supervised Fine-Tuning, SFT）**，在 [`prepare_training_batch()`](train_vlm_lora.py#L68-L107) 中实现了高效精准的**单通助手独占损失掩码**：

1. **多模态联合序列拼接**（训练期切换 `padding_side="right"`）：
   ```text
   [<|im_start|>system ... <|im_end|>]
   [<|im_start|>user <|vision_start|> <视觉 tokens...> <|vision_end|> 判定指令 <|im_end|>]
   [<|im_start|>assistant\n]  ◀── _find_assistant_start() 精确定位分界点 plen
   [{"label": "scam", "evidence": "ANZ; please access; https://cancelrequest-anz.com/"} <|im_end|>]
   [<pad> <pad> ...]
   ```
2. **精确 `-100` 标签掩码**：
   - 将 `labels = input_ids.clone()` 中 `[0 : plen]` 区间（包含全部 System Prompt、图像视觉 token、User Prompt 以及 `<|im_start|>assistant\n` 提示前缀）全部设为 **`-100`**；
   - 将所有右填充位置 `labels[labels == pad_token_id]` 同样设为 **`-100`**；
   - 若模板标记匹配异常，自动触发单样本重分词回退路径，保障掩码零错位。
3. **纯目标 JSON 自回归交叉熵监督**：
   $$\mathcal{L}_{\text{SFT}} = -\frac{1}{|\mathcal{T}_{\text{ans}}|} \sum_{t \in \mathcal{T}_{\text{ans}}} \log P_{\theta}\!\left(y_t \mid I,\; x_{\text{prompt}},\; y_{<t}\right)$$
   其中 $\mathcal{T}_{\text{ans}}$ 仅覆盖助手生成的结构化 JSON 与终止符 token。这一监督方式迫使模型同时学习三项能力：
   - **视觉读图抗畸变**：直接从像素识别 `$6000`、折行短链等易被 OCR 破坏的符号；
   - **领域边界校准**：利用 7,608 条正负例把零样本 25.63% 的误报率大幅压低至 1.89%；
   - **零幻觉证据定位**：只能逐字输出原图中真实存在的高危短语（监督目标构造方法见 [`src/data/README.md`](../data/README.md)）。

---

## 五、 本项目的核心微调改动与工程演进

相比标准单轮 QLoRA 脚本，本项目围绕**产品可解释性痛点**与**有限算力（Colab T4 / L4）稳定性**完成了 5 项关键改动：

### 改动 1：监督目标与提示词重构（v1 全文引用 → v2 精简高危短语）
- **问题定位**：初版 v1 的证据上限为 160 字符，而 93.7% 的英文短信本身 ≤ 160 字符，导致微调后 VLM 习惯把整条短短信原样抄录，老年人阅读不够聚焦且自回归解码 token 冗长。
- **改动方案**：重构 [`src/data/build_vlm_dataset.py`](../data/build_vlm_dataset.py) 为五级优先级原文短语抽取器（平均证据长度由 ~115 字符压缩至 **~30 字符**，100% 保持精确子串零幻觉），同步更新 [`prompts.py`](prompts.py) 要求输出 2～4 条 `; ` 分隔短语，并重新完成 3-Epoch 全量 LoRA 微调。
- **两版定量权衡（Test Set, n=884）**：

| 版本 | 监督证据形态 | Best Ep (Val F1) | Test Recall | Test FPR ↓ | Test Precision | Test F1 | ValidJSON | 854 Val 耗时 | OCR 挽回率 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **v1（消融对照）** | 全文/长句引用（~115 字） | Ep2 (96.00%) | **97.58%** | 2.83% | 93.08% | **95.28%** | 99.89% | 18m15s | — |
| **v2（线上部署）** | **2～4 条精简短语（~30 字）** | **Ep2 (95.91%)** | **93.15%** | **1.89%（-33%）** | **95.06%** | **94.09%** | **100.00%** | **6m16s（3× 提速）** | **95.45% (21/22)** |

> 两组对照清晰揭示：v1 类似隐式「视觉抄录 CoT」，以更长解码换取更高 Recall/F1；v2 在保持 F1 稳压两阶段 OCR（+1.88%）的同时将误报率直降 33%、速度提升 3 倍并原生支持前端高危短语胶囊标红，因此选作线上永久服务版本。

### 改动 2：硬件架构精度自适应与 T4 `fp16` 混合精度稳定机制
- 在 Turing 架构 GPU（Colab T4, SM75）上没有硬件 `bf16` Tensor Core，强制 bf16 会触发极慢的软件模拟；
- 代码（[`train_vlm_lora.py`](train_vlm_lora.py#L207-L212)）通过 `torch.cuda.get_device_capability()[0] >= 8` 自动判断：**L4/A100（SM80+）采用原生 `bf16`**，**T4（SM75）采用硬件 `fp16` + `torch.amp.GradScaler("cuda")`**；
- 并在加载/创建 LoRA 适配器后将全部可训练参数显式转为 `fp32`（第 268～270 行），彻底避免 T4 `fp16` 模式下 `GradScaler.unscale_()` 抛出 `Attempting to unscale FP16 gradients` 错误（兼容从零训练与断点续训）。

### 改动 3：非重入梯度检查点与验证态无损切换
- 开启 `gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})` 与 `enable_input_require_grads()`，解决 `peft` 冻结底座叠加视觉输入时反向传播梯度断裂崩溃问题；
- 在 [`evaluate_val_split()`](train_vlm_lora.py#L125-L146) 中临时关闭梯度检查点并开启 KV Cache（`use_cache=True`）加速验证解码，随后在 `finally` 块中无损切回 `padding_side="right"`、`use_cache=False` 与梯度检查点。

### 改动 4：确定性样本置换 + 每 100 步 Google Drive 断点续训
- 每轮使用 `seed + epoch * 1009` 确定性打乱样本索引，每 `resume_every=100` 个优化步自动保存完整快照（`adapter`、`optimizer.pt`、`scheduler.pt`、`scaler.pt`、`state.json`），保障 Colab 长时训练断连后可从精确 micro-step 无缝续跑，零重复计算、零数据顺序偏移。

### 改动 5：跨 Epoch 饱和消融工具链（[`eval_epoch_val.py`](eval_epoch_val.py) & [`train_epoch5_t4.py`](train_epoch5_t4.py)）
- `train_epoch5_t4.py` 用于在 15 GB T4 上以 4-bit NF4 底座续训 v1 第 5 轮验证过拟合拐点；
- `eval_epoch_val.py` 在统一 `fp16` 口径下跨 Epoch 评估全部 854 张验证截图，生成 [`results/metrics/epoch_ablation.json`](../../results/metrics/epoch_ablation.json)，双重证实 v1（5-Epoch）与 v2（3-Epoch）均在 **Epoch 2** 达到泛化峰值。

---

## 六、 复现命令

```bash
# 1. 零样本 VLM 在 884 张测试截图推理（支持断点续跑）
python -m src.vlm.infer_vlm --mode zeroshot --split test --no-4bit --batch-size 8

# 2. v2 精简短语 3-Epoch 全量 LoRA 微调（T4 自动硬件 fp16 + 每轮 val 早停）
python -m src.vlm.train_vlm_lora --epochs 3 --batch-size 4 --grad-accum 4 --no-4bit --val-batch-size 8

# 3. 使用最优 Epoch 2 LoRA 权重在 884 张测试截图盲测
python -m src.vlm.infer_vlm --mode lora --split test --no-4bit --batch-size 8
```
