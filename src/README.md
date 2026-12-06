# `src/` — 核心方法与实验源码总览

本目录按实验流水线划分为五大模块化子包，每个子目录均配有独立技术说明文档，详细记录**方法原理、模型结构、微调策略、工程改动与监督方式**：

| 子模块 | 详细技术文档 | 核心内容 |
| :--- | :--- | :--- |
| **`src/data/`** | [`data/README.md`](data/README.md) | 官方防泄漏 CSV 拉取、SHA-256 确定性多风格截图渲染、**v1 → v2 五级优先级原文短语监督数据构造** |
| **`src/baselines/`** | [`baselines/README.md`](baselines/README.md) | 1 MB 哈希 `n-gram + LR`、**`DistilBERT` 全参微调 + LBFGS 温度缩放校准**、两阶段 `EasyOCR + DistilBERT` 流水线与 UI 壳清洗 |
| **`src/vlm/`** | [`vlm/README.md`](vlm/README.md) | **`Qwen2.5-VL-3B` 架构与动态分辨率裁剪**、零样本与三级稳健 JSON 解析、**7 层线性投影 LoRA 微调策略**、**单通 `-100` 助手独占交叉熵监督**、v1→v2 重构与 T4/L4 硬件精度适配改动 |
| **`src/eval/`** | [`eval/README.md`](eval/README.md) | 统一二分类与分类型评测指标、**原始文本 vs OCR 四象限误差解耦**、VLM 挽回率计算与高清图表一键绘制 |
| **`src/utils/`** | — | 路径与 Drive 映射（[`paths.py`](utils/paths.py)）、统一指标计算（[`metrics.py`](utils/metrics.py)）、Release 免鉴权资产拉取（[`download_release_artifacts.py`](utils/download_release_artifacts.py)）、Colab 安全同步（[`github_sync.py`](utils/github_sync.py)） |

---

## 端到端技术链路一览

```text
data/raw/*.csv (7,608 / 854 / 884)
   ├──▶ [src/baselines]  n-gram + LR (1MB) / DistilBERT (全参微调 + T=1.4072 温度校准)
   └──▶ [src/data]       SHA-256 确定性 3 主题截图 (9,346 张) + v2 五级精简短语 JSONL
            ├──▶ [src/baselines]  EasyOCR + DistilBERT 两阶段流水线
            ├──▶ [src/vlm]        Qwen2.5-VL-3B 零样本 vs 端到端 LoRA SFT (-100 掩码, Best Ep2)
            └──▶ [src/eval]       四象限 OCR 误差归因 (21/22 挽回) + 五组主表与高清图表
```
