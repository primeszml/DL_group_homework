# `data/` 目录说明（不入 Git 仓库）

本目录用于存放原始文本数据、批量渲染的短信截图及 VLM 微调 JSONL。
为了保持 GitHub 仓库轻量整洁，`.gitignore` 已屏蔽本目录下除本说明文件外的**所有文件**。

## 在 Google Colab 中的推荐存放路径
运行 Notebook 时，默认将数据持久化存放在 Google Drive：
```text
/content/drive/MyDrive/DL_group_homework_storage/data/
├── raw/
│   ├── train.csv        # 7,608 条（含 sample_id）
│   ├── val.csv          # 854 条（100% 真实文本）
│   ├── test.csv         # 884 条（100% 真实文本）
│   └── probe.csv        # 独立探针集
├── images/
│   ├── train/           # 00000.png ~ 07607.png
│   ├── val/             # 00000.png ~ 00853.png
│   └── test/            # 00000.png ~ 00883.png（全组统一评测截图）
└── processed/
    ├── vlm_train.jsonl
    ├── vlm_val.jsonl
    ├── vlm_test.jsonl
    └── test_ocr_texts.csv
```

## 复现方式
运行 `notebooks/01_data_and_screenshots.ipynb` 即可自动完成全部数据的拉取、截图渲染与 JSONL 构造。
