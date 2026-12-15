# `data/` 目录说明（原始 CSV 已入库，截图与中间文件外置托管）

本目录用于存放官方原始英文短信 CSV、确定性批量渲染的手机短信截图以及 VLM 指令微调 JSONL 数据。

---

## 一、 Git 跟踪策略（轻重分离）

为兼顾**开箱复现**与**仓库体积精简**，`.gitignore` 对本目录执行分层跟踪策略：

| 子目录 / 文件 | 是否入 Git | 体积 | 说明 |
| :--- | :---: | :---: | :--- |
| `data/raw/{train,val,test,probe}.csv` | **是（已入库）** | ~2.2 MB | 官方防泄漏文本数据集，已写入全局主键 `sample_id` |
| `data/images/test/*.png`（884 张） | 否（外置托管） | ~13 MB | 统一评测测试截图，托管于 GitHub Release `v1.0-artifacts` |
| `data/images/{train,val}/*.png`（8,462 张） | 否（可脚本确定性复现） | ~125 MB | 训练集与验证集截图，可通过固定种子脚本像素级重渲染 |
| `data/processed/*.jsonl` & `test_ocr_easyocr.csv` | 否（可脚本重生成） | ~15 MB | V2 精简短语 VLM 微调 JSONL 与 EasyOCR 提取文本 |

### 数据集划分概况（严格防泄漏）
- `data/raw/train.csv`：**7,608 条**（公开短信 + 455 条合成扩充，仅用于训练）
- `data/raw/val.csv`：**854 条**（100% 真实短信，用于温度校准、阈值标定与 VLM 早停选优）
- `data/raw/test.csv`：**884 条**（100% 真实短信，全程单次盲测，未参与任何超参调节）
- `data/raw/probe.csv`：**85 条**（人工边界探测样本）

---

## 二、 快速获取与从零复现方式

### 1. 仅评测 / 启动网页端：一键拉取 884 张统一测试截图（推荐）
无需重新渲染，直接从公开 GitHub Release `v1.0-artifacts` 下载并解压至 `data/images/test/`：
```bash
python -m src.utils.download_release_artifacts
```

### 2. 本地从零渲染全部 9,346 张截图并构建 V2 精简短语微调集
借助 `SHA-256(seed:sample_id)` 确定性渲染器（覆盖 iOS 浅色、iOS 深色、Android 浅色三种主题，且主题、发件号与时间独立于真实标签采样）与原文短语抽取器（详细算法与 V1 → V2 迭代见 [`src/data/README.md`](../src/data/README.md)），运行以下命令即可完整复现全部截图与微调 JSONL：
```bash
# （可选）重新拉取并核验上游 raw CSV
python -m src.data.download_data

# 批量确定性渲染 train / val / test 共 9,346 张手机短信截图
python -m src.data.render_screenshots

# 构造 V2 精简短语 VLM 指令微调 JSONL
python -m src.data.build_vlm_dataset
```

### 3. Google Colab + Drive 协作目录映射
在 Colab 运行 [`notebooks/01_data_and_screenshots.ipynb`](../notebooks/01_data_and_screenshots.ipynb) 时，大体积截图与中间文件会自动持久化至 Google Drive，避免重启容器后重复生成：
```text
/content/drive/MyDrive/DL_group_homework_storage/data/
├── raw/
│   ├── train.csv            # 7,608 条
│   ├── val.csv              # 854 条（100% 真实）
│   ├── test.csv             # 884 条（100% 真实）
│   └── probe.csv            # 85 条
├── images/
│   ├── train/               # train_00000.png ~ train_07607.png
│   ├── val/                 # val_00000.png ~ val_00853.png
│   └── test/                # test_00000.png ~ test_00883.png（全组统一测试截图）
└── processed/
    ├── vlm_train.jsonl      # V2 精简原图短语指令微调集
    ├── vlm_val.jsonl
    ├── vlm_test.jsonl
    └── test_ocr_easyocr.csv
```
