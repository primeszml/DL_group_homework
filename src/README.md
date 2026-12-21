# `src/` — 核心方法与实验源码总览

本目录按实验流程划分为五大模块化子包，各子目录均配有独立技术说明文档，详细记录方法原理、模型结构、微调配置与运行方式：

| 子模块 | 详细技术文档 | 核心内容 |
| :--- | :--- | :--- |
| **`src/data/`** | [`data/README.md`](data/README.md) | 公开数据拉取与 `sample_id` 对齐、`SHA-256` 确定性多主题截图渲染、**V1 → V2 精简短语监督数据构造** |
| **`src/baselines/`** | [`baselines/README.md`](baselines/README.md) | 约 1.1 MB 特征哈希 `n-gram + 逻辑回归`、**`DistilBERT` 全量微调与温度缩放校准**、两阶段 `EasyOCR + DistilBERT` 截图方案 |
| **`src/vlm/`** | [`vlm/README.md`](vlm/README.md) | **`Qwen2.5-VL-3B` 架构与动态分辨率预算**、零样本与三级稳健 JSON 解析、**LoRA 参数高效微调**、**目标回复区 `-100` 掩码损失**与多轮消融 |
| **`src/eval/`** | [`eval/README.md`](eval/README.md) | 统一二分类与分类别评测指标、**原始文本 vs OCR 四象限误差拆分**、VLM 挽回率计算与高清图表绘制 |
| **`src/utils/`** | — | 路径与 Drive 映射（[`paths.py`](utils/paths.py)）、统一指标计算（[`metrics.py`](utils/metrics.py)）、Release 免登录资产拉取（[`download_release_artifacts.py`](utils/download_release_artifacts.py)）、Colab 安全同步（[`github_sync.py`](utils/github_sync.py)） |

---

## 端到端技术链路一览

```text
data/raw/*.csv (7,608 / 854 / 884)
   ├──▶ [src/baselines]  n-gram + 逻辑回归 (~1.1 MB) / DistilBERT (全量微调 + T=1.4072 温度校准)
   └──▶ [src/data]       SHA-256 确定性三主题手机截图 (9,346 张) + V2 精简短语 JSONL
            ├──▶ [src/baselines]  EasyOCR + DistilBERT 两阶段方案
            ├──▶ [src/vlm]        Qwen2.5-VL-3B 零样本 vs 端到端 LoRA 微调 (回复区 -100 掩码, 第 2 轮最优)
            └──▶ [src/eval]       四象限 OCR 误差拆分 (36 = 17 + 19, 挽回 18/19) + 五组方案总表与高清图表
```
