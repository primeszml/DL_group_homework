# `checkpoints/` 目录说明（不入 Git 仓库）

本目录用于存放各基线模型权重与 VLM LoRA 适配器权重。
为了避免大体积二进制文件塞爆仓库，`.gitignore` 已屏蔽本目录下除本说明文件外的**所有文件**。

## 在 Google Colab 中的推荐存放路径
运行 Notebook 时，模型权重默认持久化保存至 Google Drive：
```text
/content/drive/MyDrive/DL_group_homework_storage/checkpoints/
├── ngram/
│   ├── ngram_model.pt          # n-gram + 逻辑回归权重
│   └── ngram_meta.json         # bits, char_ns, threshold 等配置
├── distilbert/
│   ├── config.json
│   ├── model.safetensors       # 微调后的 DistilBERT 权重
│   ├── tokenizer.json / vocab.txt
│   └── guard_meta.json         # temperature 温度校准系数与 val threshold
└── vlm_lora/
    ├── adapter_config.json     # Qwen2.5-VL-3B LoRA 配置
    └── adapter_model.safetensors
```

## 复现方式
- 运行 `notebooks/02_baselines_and_ocr.ipynb` 生成 `ngram/` 与 `distilbert/` 权重。
- 运行 `notebooks/04_vlm_lora_finetune.ipynb` 生成 `vlm_lora/` 适配器权重。
