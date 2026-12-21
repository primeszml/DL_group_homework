# `src/vlm/` — 开源视觉语言模型（Qwen2.5-VL-3B）零样本推理与端到端 LoRA 微调

本目录基于统一开源多模态基座 **`Qwen/Qwen2.5-VL-3B-Instruct`** 实现端到端手机短信截图防诈判别与原图可疑短语摘录，严格控制底座一致以对比 **零样本 VLM** 与 **LoRA 微调 VLM（V1 整句引用 vs V2 精简短语）** 的性能与实用性差异。

---

## 一、 基座模型结构与动态分辨率预算

![Qwen2.5-VL 论文官方网络结构图](../../docs/figures/official/qwen2_5_vl_official_arch.jpg)

![Qwen2.5-VL-3B + LoRA 网络结构图](../../docs/figures/arch_qwen25vl_lora.png)

> 完整逐层官方规格及三模型对照见 [`docs/模型网络结构与微调详解.md`](../../docs/模型网络结构与微调详解.md)。

本项目选用 **`Qwen/Qwen2.5-VL-3B-Instruct`**（约 3.79B 总参数），前向流程分为三段：
1. **动态分辨率视觉编码器**：原生支持可变宽高比，不强制裁切正方形，避免手机长图文字拉伸变形；
2. **`2×2` 空间合并层**：将相邻 4 个 `14×14` 图像块合并为 1 个视觉 token 并映射到语言模型维度，序列长度压缩 4 倍；
3. **语言解码器**：拼接视觉特征与提示词后自回归生成结构化 JSON 结论与原图依据。

### 动态分辨率像素预算设定
在 `AutoProcessor.from_pretrained`（[`train_vlm_lora.py`](train_vlm_lora.py#L214)、[`infer_vlm.py`](infer_vlm.py#L74-L78)）中设定：
- `min_pixels = 64 × 28 × 28`（50,176 像素）
- `max_pixels = 200 × 28 × 28`（156,800 像素）

针对 `440 px` 宽短信截图，该像素预算既能保留小字号网址与货币符号的 1:1 清晰度，又可避免默认过高上界引发的多余上采样与显存开销。

---

## 二、 零样本推理与三级稳健 JSON 解析（[`prompts.py`](prompts.py) & [`infer_vlm.py`](infer_vlm.py)）

- **统一对话模板（`build_chat_messages`）**：约束模型仅输出含 `label`（`"scam"` 或 `"legit"`）与 `evidence`（2～4 条以 `; ` 分隔的原图短语）的 JSON 对象；
- **推理配置**：确定性贪心解码（`do_sample=False`、`max_new_tokens=110`），左填充支持批推理（`--batch-size 8`），并按 `sample_id` 实时落盘支持断点续跑；
- **三级稳健解析器（`parse_vlm_output`）**：依次尝试标准 `json.loads()`、正则容错提取与关键词兜底。

> **零样本基线诊断**：未微调的 `Qwen2.5-VL-3B` 虽然可直接读图，但由于通用安全对齐偏保守，在 636 条正常短信中误报 163 条（**正常误报率高达 25.63%**，测试集 F1 仅 **62.77%**），验证了领域监督微调的必要性。

---

## 三、 LoRA 微调策略与回复区损失计算（[`train_vlm_lora.py`](train_vlm_lora.py)）

### 1. 参数高效低秩适配（PEFT LoRA）
冻结视觉编码器、空间合并层与语言模型主干权重 $W_0$，仅在语言解码器的注意力与前馈线性层插入低秩增量旁路：
$$W = W_0 + \Delta W = W_0 + \frac{\alpha}{r} B A$$

| 配置项 | 参数值 | 说明 |
| :--- | :--- | :--- |
| 注入目标层 `target_modules` | `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj` | 覆盖自注意力与前馈网络线性层 |
| 低秩维度与缩放 | `r = 16`, `lora_alpha = 32`（$\alpha/r = 2.0$） | 兼顾表达容量与防过拟合 |
| 正则化与偏置 | `lora_dropout = 0.05`, `bias = "none"` | 标准因果语言模型微调配置 |
| 可训练参数规模 | **37.15M（约 0.98%）** | 适配器权重约 135 MB，保留基座通用识图与语义知识 |
| 优化器与学习率调度 | `AdamW(lr=2e-4, weight_decay=0.01)` + 5% 预热余弦退火 | 梯度裁剪 `max_norm = 1.0` |
| 等效批大小 | `16`（单步批大小 × 梯度累积） | 在 16 GB 单卡上稳定收敛 |
| 早停选优策略 | 每轮在 **854 张真实 `val` 截图**盲测，按最高验证 F1 保存最优权重 | 884 张测试集全程严格隔离 |

### 2. 仅在目标回复区计算交叉熵损失
在 [`prepare_training_batch()`](train_vlm_lora.py#L68-L107) 中：
- 定位 `<|im_start|>assistant\n` 结束位置 `plen`，将系统提示、图像视觉特征、用户问题与右填充位标签全部置为 **`-100`**；
- 自回归交叉熵损失仅在助手生成的目标 JSON 与终止符 `<|im_end|>` 区间反向传播：
  $$\mathcal{L}_{\text{LoRA}} = -\frac{1}{|\mathcal{T}_{\text{ans}}|} \sum_{t \in \mathcal{T}_{\text{ans}}} \log P_{\theta}\!\left(y_t \mid I,\; x_{\text{prompt}},\; y_{<t}\right)$$

---

## 四、 两版监督消融与工程稳定性设计

### 1. V1（整句引用）vs V2（精简短语）定量对照（测试集，n = 884）

| 版本 | 监督依据形态 | 最优轮次（验证 F1） | 测试召回 ↑ | 测试误报 ↓ | 测试精确率 ↑ | 测试 F1 ↑ | 854 验证耗时 | OCR 漏报挽回 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **V1（消融对照）** | 整句引用（约 115 字符） | 第 2 轮 (96.00%) | **97.58%** | 2.83% | 93.08% | **95.28%** | 18 分 15 秒 | **94.74% (18/19)** |
| **V2（线上部署）** | **2～4 条原图短语（约 30 字符）** | **第 2 轮 (95.91%)** | **93.15%** | **1.89%（降 33%）** | **95.06%** | **94.09%** | **6 分 16 秒（提速约 3×）** | **召回追平纯文本 DistilBERT** |

### 2. 训练稳定性与复现工具
- **梯度检查点与验证态切换**：训练期开启非重入梯度检查点（`use_reentrant=False`）节省显存；验证解码期在 [`evaluate_val_split()`](train_vlm_lora.py#L125-L146) 中自动开启 `use_cache=True` 提速，结束后恢复训练配置。
- **确定性打乱与断点续训**：每轮按 `seed + epoch * 1009` 确定性置换样本，每 100 优化步保存完整快照至存储目录，支持 Colab 断连无缝续训。
- **跨轮次消融脚本**：[`eval_epoch_val.py`](eval_epoch_val.py) 与 [`train_epoch5_t4.py`](train_epoch5_t4.py) 用于验证 V1（5 轮）与 V2（3 轮）均在第 2 轮达到泛化峰值（结果见 [`results/metrics/epoch_ablation.json`](../../results/metrics/epoch_ablation.json)）。

---

## 五、 复现命令

```bash
# 1. 零样本 VLM 在 884 张测试截图推理（支持断点续跑）
python -m src.vlm.infer_vlm --mode zeroshot --split test --no-4bit --batch-size 8

# 2. V2 精简短语 3 轮全量 LoRA 微调（每轮验证早停）
python -m src.vlm.train_vlm_lora --epochs 3 --batch-size 4 --grad-accum 4 --no-4bit --val-batch-size 8

# 3. 使用最优第 2 轮 LoRA 权重在 884 张测试截图盲测
python -m src.vlm.infer_vlm --mode lora --split test --no-4bit --batch-size 8
```
