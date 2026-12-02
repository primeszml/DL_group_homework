"""QLoRA / LoRA fine-tuning of Qwen2.5-VL-3B-Instruct on SMS screenshots.

Trained end-to-end on `(screenshot -> {"label": ..., "evidence": ...})` pairs from
`STORAGE/data/processed/vlm_train.jsonl`, masking prompt + visual tokens with `-100`
so cross-entropy loss is computed strictly on the assistant's structured JSON output.

Designed for Google Colab GPUs (T4 16GB with 4-bit QLoRA, or L4/A100 with bf16 LoRA).
Saves lightweight LoRA adapters to `STORAGE/checkpoints/vlm_lora/` (ignored by Git)
and training loss curve JSON to `results/metrics/vlm_lora_train_log.json` (synced to GitHub).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from PIL import Image
from torch.utils.data import Dataset
from tqdm import tqdm
from transformers import AutoProcessor, BitsAndBytesConfig, get_cosine_schedule_with_warmup

from src.utils.metrics import save_json
from src.utils.paths import (
    checkpoint_dir,
    load_config,
    processed_data_dir,
    results_metrics_dir,
)
from src.vlm.infer_vlm import _load_vlm_class
from src.vlm.prompts import build_chat_messages


class ScreenshotSFTDataset(Dataset):
    def __init__(self, jsonl_path: Path, max_samples: int | None = None):
        self.records: List[Dict[str, Any]] = []
        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.records.append(json.loads(line))
        if max_samples is not None:
            self.records = self.records[:max_samples]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.records[idx]


def prepare_training_sample(processor, rec: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    """Build tokenized multimodal tensors with exact prompt masking (`-100`)."""
    with Image.open(rec["image_path"]) as im:
        rgb = im.convert("RGB")

    full_messages = build_chat_messages(rgb, target_json=rec["target_json"])
    prompt_messages = full_messages[:-1]

    prompt_text = processor.apply_chat_template(prompt_messages, tokenize=False, add_generation_prompt=True)
    full_text = processor.apply_chat_template(full_messages, tokenize=False, add_generation_prompt=False)

    prompt_inputs = processor(text=[prompt_text], images=[rgb], return_tensors="pt", padding=False)
    full_inputs = processor(text=[full_text], images=[rgb], return_tensors="pt", padding=False)

    prompt_len = int(prompt_inputs["input_ids"].shape[1])
    labels = full_inputs["input_ids"].clone()
    labels[:, :prompt_len] = -100

    pad_id = processor.tokenizer.pad_token_id
    if pad_id is not None:
        labels[labels == pad_id] = -100

    full_inputs["labels"] = labels
    return full_inputs


def train_vlm_lora(
    storage_dir: str | None = None,
    epochs_override: int | None = None,
    max_train_samples: int | None = None,
    lora_r: int | None = None,
    lr_override: float | None = None,
    grad_accum_override: int | None = None,
    load_in_4bit: bool | None = None,
) -> Path:
    cfg = load_config()
    seed = int(cfg["project"]["seed"])
    vcfg = cfg["vlm"]
    lcfg = vcfg["lora"]

    base_model = str(vcfg["base_model"])
    use_4bit = bool(vcfg["load_in_4bit"]) if load_in_4bit is None else load_in_4bit
    epochs = int(epochs_override or lcfg["epochs"])
    r = int(lora_r or lcfg["r"])
    alpha = int(lcfg["alpha"]) if lora_r is None else r * 2
    dropout = float(lcfg["dropout"])
    lr = float(lr_override or lcfg["lr"])
    grad_accum = int(grad_accum_override or lcfg["grad_accum_steps"])
    warmup_ratio = float(lcfg["warmup_ratio"])
    max_pixels = int(lcfg["max_pixels"])
    target_modules = list(lcfg["target_modules"])

    torch.manual_seed(seed)
    train_jsonl = processed_data_dir(storage_dir) / "vlm_train.jsonl"
    if not train_jsonl.exists():
        raise FileNotFoundError(f"Missing {train_jsonl}. Run `python -m src.data.build_vlm_dataset` first.")

    dataset = ScreenshotSFTDataset(train_jsonl, max_samples=max_train_samples)
    print(f"[VLM LoRA] base={base_model} | samples={len(dataset)} | epochs={epochs} | r={r} | 4bit={use_4bit}")

    model_cls = _load_vlm_class()
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16

    processor = AutoProcessor.from_pretrained(base_model, min_pixels=256 * 28 * 28, max_pixels=max_pixels)
    kwargs: Dict[str, Any] = {"device_map": "auto"}
    if use_4bit and torch.cuda.is_available():
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
    else:
        kwargs["torch_dtype"] = compute_dtype if torch.cuda.is_available() else torch.float32

    model = model_cls.from_pretrained(base_model, **kwargs)
    model.config.use_cache = False

    if use_4bit and torch.cuda.is_available():
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()

    peft_cfg = LoraConfig(
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, peft_cfg)
    model.print_trainable_parameters()

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=0.01,
    )
    total_opt_steps = max(1, math.ceil(len(dataset) / grad_accum) * epochs)
    warmup_steps = int(total_opt_steps * warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_opt_steps)

    out_dir = checkpoint_dir("vlm_lora", storage_dir)
    loss_history: List[Dict[str, Any]] = []
    global_opt_step = 0
    g = torch.Generator().manual_seed(seed)
    t_start = time.time()

    for epoch in range(epochs):
        model.train()
        indices = torch.randperm(len(dataset), generator=g).tolist()
        optimizer.zero_grad()
        accum_loss = 0.0
        accum_count = 0

        pbar = tqdm(enumerate(indices, start=1), total=len(indices), desc=f"LoRA Epoch {epoch + 1}/{epochs}")
        for step_idx, data_idx in pbar:
            batch = prepare_training_sample(processor, dataset[data_idx])
            batch = {k: v.to(model.device) if hasattr(v, "to") else v for k, v in batch.items()}

            outputs = model(**batch)
            loss = outputs.loss / grad_accum
            loss.backward()

            accum_loss += float(outputs.loss.detach().item())
            accum_count += 1

            if step_idx % grad_accum == 0 or step_idx == len(indices):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_opt_step += 1

                avg_loss = accum_loss / max(accum_count, 1)
                current_lr = scheduler.get_last_lr()[0]
                loss_history.append(
                    {
                        "epoch": epoch + 1,
                        "opt_step": global_opt_step,
                        "loss": round(avg_loss, 4),
                        "lr": round(float(current_lr), 8),
                    }
                )
                pbar.set_postfix(loss=f"{avg_loss:.4f}", lr=f"{current_lr:.2e}")
                accum_loss = 0.0
                accum_count = 0

        # Save adapter after each epoch so Colab timeouts never lose an entire run.
        model.save_pretrained(out_dir)
        processor.save_pretrained(out_dir)
        print(f"Saved epoch {epoch + 1} LoRA adapter -> {out_dir}")

    train_log = {
        "base_model": base_model,
        "load_in_4bit": use_4bit,
        "train_samples": len(dataset),
        "epochs": epochs,
        "lora_r": r,
        "lora_alpha": alpha,
        "grad_accum_steps": grad_accum,
        "learning_rate": lr,
        "elapsed_seconds": round(time.time() - t_start, 1),
        "history": loss_history,
    }
    log_path = save_json(train_log, results_metrics_dir() / "vlm_lora_train_log.json")
    print(f"Training complete! Adapter -> {out_dir} | Log -> {log_path}")
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune Qwen2.5-VL-3B with LoRA on SMS screenshots.")
    parser.add_argument("--storage-dir", type=str, default=None, help="Override DL_STORAGE_DIR")
    parser.add_argument("--epochs", type=int, default=None, help="Override training epochs")
    parser.add_argument("--max-train-samples", type=int, default=None, help="Subsample training set (e.g. for smoke test)")
    parser.add_argument("--lora-r", type=int, default=None, help="Override LoRA rank")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate")
    parser.add_argument("--grad-accum", type=int, default=None, help="Override gradient accumulation steps")
    parser.add_argument("--no-4bit", action="store_true", help="Use full bf16/fp16 LoRA instead of 4-bit QLoRA")
    args = parser.parse_args()

    train_vlm_lora(
        storage_dir=args.storage_dir,
        epochs_override=args.epochs,
        max_train_samples=args.max_train_samples,
        lora_r=args.lora_r,
        lr_override=args.lr,
        grad_accum_override=args.grad_accum,
        load_in_4bit=False if args.no_4bit else None,
    )


if __name__ == "__main__":
    main()
