"""QLoRA / LoRA fine-tuning of Qwen2.5-VL-3B-Instruct on SMS screenshots.

Trained end-to-end on `(screenshot -> {"label": ..., "evidence": ...})` pairs from
`STORAGE/data/processed/vlm_train.jsonl`, masking prompt + visual tokens with `-100`
so cross-entropy loss is computed strictly on the assistant's structured JSON output.

Supports true GPU micro-batching (`--batch-size 4` on L4 24GB, `--batch-size 8` on A100/G4)
with native bf16 (`--no-4bit`) or 4-bit QLoRA (T4 16GB).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List

import torch
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from PIL import Image
from torch.utils.data import Dataset
from tqdm import tqdm
from transformers import AutoProcessor, BitsAndBytesConfig, get_cosine_schedule_with_warmup

from src.utils.metrics import compute_binary_metrics, save_json
from src.utils.paths import (
    checkpoint_dir,
    load_config,
    processed_data_dir,
    results_metrics_dir,
)
from src.vlm.infer_vlm import _load_vlm_class, infer_image_batch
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


def _find_assistant_start(input_ids: torch.Tensor, assistant_prefix: List[int]) -> int | None:
    """Locate token index immediately after `<|im_start|>assistant\\n` in a 1-D sequence."""
    seq = input_ids.tolist()
    m = len(assistant_prefix)
    if m == 0 or len(seq) < m:
        return None
    for idx in range(len(seq) - m, -1, -1):
        if seq[idx : idx + m] == assistant_prefix:
            return idx + m
    return None


def prepare_training_batch(
    processor,
    batch_recs: List[Dict[str, Any]],
    assistant_prefix_ids: List[int] | None = None,
) -> Dict[str, torch.Tensor]:
    """Build padded multimodal batch tensors with exact per-sample prompt masking (`-100`)."""
    processor.tokenizer.padding_side = "right"

    rgb_images: List[Image.Image] = []
    full_texts: List[str] = []
    prompt_texts: List[str] = []

    for rec in batch_recs:
        with Image.open(rec["image_path"]) as im:
            rgb = im.convert("RGB")
        rgb_images.append(rgb)

        full_messages = build_chat_messages(rgb, target_json=rec["target_json"])
        full_texts.append(processor.apply_chat_template(full_messages, tokenize=False, add_generation_prompt=False))
        prompt_texts.append(
            processor.apply_chat_template(full_messages[:-1], tokenize=False, add_generation_prompt=True)
        )

    full_inputs = processor(text=full_texts, images=rgb_images, return_tensors="pt", padding=True)
    labels = full_inputs["input_ids"].clone()

    for i in range(len(batch_recs)):
        plen = _find_assistant_start(full_inputs["input_ids"][i], assistant_prefix_ids or [])
        if plen is None:
            # Safe fallback: re-tokenize prompt if template marker wasn't matched directly.
            p_in = processor(text=[prompt_texts[i]], images=[rgb_images[i]], return_tensors="pt", padding=False)
            plen = int(p_in["input_ids"].shape[1])
        labels[i, :plen] = -100

    pad_id = processor.tokenizer.pad_token_id
    if pad_id is not None:
        labels[labels == pad_id] = -100

    full_inputs["labels"] = labels
    return full_inputs


@torch.no_grad()
def evaluate_val_split(
    model,
    processor,
    val_jsonl: Path,
    epoch: int,
    batch_size: int = 8,
    max_val_samples: int | None = None,
    max_new_tokens: int = 110,
    use_grad_ckpt: bool = True,
) -> Dict[str, Any]:
    val_ds = ScreenshotSFTDataset(val_jsonl, max_samples=max_val_samples)
    y_true: List[str] = []
    y_pred: List[str] = []
    valid_count = 0
    prev_use_cache = getattr(model.config, "use_cache", False)
    model.eval()
    if use_grad_ckpt and hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    model.config.use_cache = True
    try:
        indices = list(range(len(val_ds)))
        for start in tqdm(range(0, len(indices), batch_size), desc=f"Val Epoch {epoch + 1} (bs={batch_size})", unit="batch"):
            batch_recs = [val_ds[i] for i in indices[start : start + batch_size]]
            imgs = [Image.open(r["image_path"]).convert("RGB") for r in batch_recs]
            preds = infer_image_batch(model, processor, imgs, max_new_tokens=max_new_tokens)
            for rec, (label, _ev, is_valid, _raw) in zip(batch_recs, preds):
                y_true.append(rec["label"])
                y_pred.append(label)
                if is_valid:
                    valid_count += 1
    finally:
        processor.tokenizer.padding_side = "right"
        model.config.use_cache = prev_use_cache
        if use_grad_ckpt and hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.train()
    metrics = compute_binary_metrics(y_true, y_pred)
    metrics["valid_json_rate"] = round(valid_count / max(1, len(val_ds)), 4)
    metrics["epoch"] = epoch + 1
    print(f"[Val Epoch {epoch + 1}] F1={metrics['f1']:.4f} | Recall={metrics['scam_recall']:.4f} | FPR={metrics['false_positive_rate']:.4f} | Precision={metrics['precision']:.4f} | Acc={metrics['accuracy']:.4f} | ValidJSON={metrics['valid_json_rate']:.4f}")
    return metrics


def train_vlm_lora(
    storage_dir: str | None = None,
    epochs_override: int | None = None,
    max_train_samples: int | None = None,
    lora_r: int | None = None,
    lr_override: float | None = None,
    batch_size_override: int | None = None,
    grad_accum_override: int | None = None,
    load_in_4bit: bool | None = None,
    use_grad_ckpt: bool = True,
    eval_val: bool = True,
    val_batch_size: int = 8,
    max_val_samples: int | None = None,
    resume_every: int = 100,
    auto_resume: bool = True,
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
    batch_size = int(batch_size_override or lcfg["batch_size"])
    grad_accum = int(grad_accum_override or lcfg["grad_accum_steps"])
    warmup_ratio = float(lcfg["warmup_ratio"])
    max_pixels = int(lcfg["max_pixels"])
    target_modules = list(lcfg["target_modules"])

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    train_jsonl = processed_data_dir(storage_dir) / "vlm_train.jsonl"
    if not train_jsonl.exists():
        raise FileNotFoundError(f"Missing {train_jsonl}. Run `python -m src.data.build_vlm_dataset` first.")

    dataset = ScreenshotSFTDataset(train_jsonl, max_samples=max_train_samples)
    eff_bs = batch_size * grad_accum
    print(
        f"[VLM LoRA] base={base_model} | samples={len(dataset)} | epochs={epochs} | "
        f"micro_bs={batch_size} x accum={grad_accum} (eff_bs={eff_bs}) | "
        f"r={r} | 4bit={use_4bit} | grad_ckpt={use_grad_ckpt}"
    )

    model_cls = _load_vlm_class()
    # Only use bf16 on Ampere+ GPUs (SM80+, e.g. L4/A100); Turing T4 (SM75) emulates bf16 slowly in software!
    has_hw_bf16 = (
        torch.cuda.is_available()
        and torch.cuda.get_device_capability()[0] >= 8
        and torch.cuda.is_bf16_supported()
    )
    compute_dtype = torch.bfloat16 if has_hw_bf16 else torch.float16

    processor = AutoProcessor.from_pretrained(base_model, min_pixels=64 * 28 * 28, max_pixels=min(max_pixels, 200 * 28 * 28))
    processor.tokenizer.padding_side = "right"
    assistant_prefix_ids = processor.tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)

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
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=use_grad_ckpt,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
        if use_grad_ckpt and hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    elif use_grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()

    out_dir = checkpoint_dir("vlm_lora", storage_dir)
    resume_dir = out_dir.parent / f"{out_dir.name}_resume_state"
    resume_meta_path = resume_dir / "state.json"

    peft_cfg = LoraConfig(
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )

    resumed_state: Dict[str, Any] | None = None
    if auto_resume and resume_meta_path.exists() and (resume_dir / "adapter_config.json").exists():
        resumed_state = json.loads(resume_meta_path.read_text(encoding="utf-8"))
        print(
            f"[Resume] Found checkpoint at epoch={resumed_state['epoch']} step_idx={resumed_state['step_idx']} "
            f"(global_opt_step={resumed_state['global_opt_step']}). Loading LoRA adapter from {resume_dir} ..."
        )
        model = PeftModel.from_pretrained(model, str(resume_dir), is_trainable=True)
    else:
        model = get_peft_model(model, peft_cfg)
    # Keep trainable LoRA weights in fp32 so GradScaler unscale_() is 100% safe on T4 fp16 (fresh & resumed).
    for p in model.parameters():
        if p.requires_grad and p.dtype != torch.float32:
            p.data = p.data.float()
    model.print_trainable_parameters()

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=0.01,
    )
    micro_batches_per_epoch = math.ceil(len(dataset) / batch_size)
    total_opt_steps = max(1, math.ceil(micro_batches_per_epoch / grad_accum) * epochs)
    warmup_steps = int(total_opt_steps * warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_opt_steps)

    use_fp16_scaler = torch.cuda.is_available() and compute_dtype == torch.float16 and not use_4bit
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16_scaler)
    print(f"[Precision] compute_dtype={compute_dtype} | fp16_grad_scaler={use_fp16_scaler}")

    loss_history: List[Dict[str, Any]] = []
    val_history: List[Dict[str, Any]] = []
    best_val_f1 = -1.0
    best_epoch: int | None = None
    best_val_metrics: Dict[str, Any] | None = None
    val_jsonl = processed_data_dir(storage_dir) / "vlm_val.jsonl"
    global_opt_step = 0
    start_epoch = 0
    skip_step_idx = 0

    if resumed_state is not None:
        if (resume_dir / "optimizer.pt").exists():
            optimizer.load_state_dict(torch.load(resume_dir / "optimizer.pt", map_location="cpu"))
        if (resume_dir / "scheduler.pt").exists():
            scheduler.load_state_dict(torch.load(resume_dir / "scheduler.pt", map_location="cpu"))
        if use_fp16_scaler and (resume_dir / "scaler.pt").exists():
            scaler.load_state_dict(torch.load(resume_dir / "scaler.pt", map_location="cpu"))
        loss_history = list(resumed_state.get("loss_history", []))
        val_history = list(resumed_state.get("val_history", []))
        best_val_f1 = float(resumed_state.get("best_val_f1", -1.0))
        best_epoch = resumed_state.get("best_epoch")
        best_val_metrics = resumed_state.get("best_val_metrics")
        global_opt_step = int(resumed_state.get("global_opt_step", 0))
        start_epoch = int(resumed_state.get("epoch", 0))
        skip_step_idx = int(resumed_state.get("step_idx", 0))

    t_start = time.time()

    def _save_resume(ep_idx: int, st_idx: int) -> None:
        resume_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(resume_dir)
        processor.save_pretrained(resume_dir)
        torch.save(optimizer.state_dict(), resume_dir / "optimizer.pt")
        torch.save(scheduler.state_dict(), resume_dir / "scheduler.pt")
        if use_fp16_scaler:
            torch.save(scaler.state_dict(), resume_dir / "scaler.pt")
        save_json(
            {
                "epoch": ep_idx,
                "step_idx": st_idx,
                "global_opt_step": global_opt_step,
                "best_val_f1": best_val_f1,
                "best_epoch": best_epoch,
                "best_val_metrics": best_val_metrics,
                "val_history": val_history,
                "loss_history": loss_history,
            },
            resume_meta_path,
        )
        print(f"[Resume Saved] epoch={ep_idx + 1} micro_step={st_idx} opt_step={global_opt_step} -> {resume_dir}", flush=True)

    log_path = results_metrics_dir() / "vlm_lora_train_log.json"
    for epoch in range(start_epoch, epochs):
        model.train()
        # Deterministic per-epoch permutation so resuming mid-epoch sees the exact remaining samples!
        g_ep = torch.Generator().manual_seed(seed + epoch * 1009)
        indices = torch.randperm(len(dataset), generator=g_ep).tolist()
        chunks = [indices[i : i + batch_size] for i in range(0, len(indices), batch_size)]
        optimizer.zero_grad()
        accum_loss = 0.0
        accum_count = 0

        pbar = tqdm(enumerate(chunks, start=1), total=len(chunks), desc=f"LoRA Epoch {epoch + 1}/{epochs}")
        for step_idx, idx_chunk in pbar:
            if epoch == start_epoch and step_idx <= skip_step_idx:
                continue
            batch_recs = [dataset[j] for j in idx_chunk]
            batch = prepare_training_batch(processor, batch_recs, assistant_prefix_ids=assistant_prefix_ids)
            batch = {k: v.to(model.device) if hasattr(v, "to") else v for k, v in batch.items()}

            outputs = model(**batch)
            loss = outputs.loss / grad_accum
            if use_fp16_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            accum_loss += float(outputs.loss.detach().item())
            accum_count += 1

            if step_idx % grad_accum == 0 or step_idx == len(chunks):
                if use_fp16_scaler:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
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

                if resume_every > 0 and global_opt_step % resume_every == 0 and step_idx < len(chunks):
                    _save_resume(epoch, step_idx)

        skip_step_idx = 0
        ep_dir = out_dir.parent / f"{out_dir.name}_epoch_{epoch + 1}"
        model.save_pretrained(ep_dir)
        processor.save_pretrained(ep_dir)
        print(f"Saved epoch {epoch + 1} LoRA adapter -> {ep_dir}")
        if eval_val and val_jsonl.exists():
            val_metrics = evaluate_val_split(model, processor, val_jsonl=val_jsonl, epoch=epoch, batch_size=val_batch_size, max_val_samples=max_val_samples, use_grad_ckpt=use_grad_ckpt)
            val_history.append(val_metrics)
            if val_metrics["f1"] > best_val_f1:
                best_val_f1 = val_metrics["f1"]
                best_epoch = epoch + 1
                best_val_metrics = val_metrics
                model.save_pretrained(out_dir)
                processor.save_pretrained(out_dir)
                print(f"New best val F1={best_val_f1:.4f} (epoch {best_epoch}) -> {out_dir}")
        else:
            model.save_pretrained(out_dir)
            processor.save_pretrained(out_dir)

        if resume_every > 0:
            _save_resume(epoch + 1, 0)

        train_log = {
            "base_model": base_model,
            "load_in_4bit": use_4bit,
            "train_samples": len(dataset),
            "epochs": epochs,
            "epochs_completed": epoch + 1,
            "lora_r": r,
            "lora_alpha": alpha,
            "micro_batch_size": batch_size,
            "grad_accum_steps": grad_accum,
            "effective_batch_size": eff_bs,
            "learning_rate": lr,
            "elapsed_seconds": round(time.time() - t_start, 1),
            "best_epoch": best_epoch,
            "best_val_f1": round(best_val_f1, 4) if best_epoch is not None else None,
            "best_val_metrics": best_val_metrics,
            "val_history": val_history,
            "history": loss_history,
        }
        log_path = save_json(train_log, results_metrics_dir() / "vlm_lora_train_log.json")
    print(f"Training complete! Best adapter (epoch {best_epoch}) -> {out_dir} | Log -> {log_path}")
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune Qwen2.5-VL-3B with LoRA on SMS screenshots.")
    parser.add_argument("--storage-dir", type=str, default=None, help="Override DL_STORAGE_DIR")
    parser.add_argument("--epochs", type=int, default=None, help="Override training epochs")
    parser.add_argument("--max-train-samples", type=int, default=None, help="Subsample training set (e.g. for smoke test)")
    parser.add_argument("--lora-r", type=int, default=None, help="Override LoRA rank")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate")
    parser.add_argument("--batch-size", type=int, default=None, help="Micro-batch size per GPU step (e.g. 4 on L4, 8 on A100)")
    parser.add_argument("--grad-accum", type=int, default=None, help="Override gradient accumulation steps")
    parser.add_argument("--no-4bit", action="store_true", help="Use full bf16/fp16 LoRA instead of 4-bit QLoRA")
    parser.add_argument("--no-grad-ckpt", action="store_true", help="Disable gradient checkpointing for extra speed on >=24GB GPUs")
    parser.add_argument("--no-val-eval", action="store_true", help="Disable per-epoch validation evaluation")
    parser.add_argument("--val-batch-size", type=int, default=8, help="Batch size for per-epoch validation inference")
    parser.add_argument("--max-val-samples", type=int, default=None, help="Subsample validation set (e.g. for smoke test)")
    parser.add_argument("--resume-every", type=int, default=100, help="Save resumable snapshot every N optimizer steps (0 to disable)")
    parser.add_argument("--no-resume", action="store_true", help="Ignore any existing resume snapshot and start fresh")
    args = parser.parse_args()
    train_vlm_lora(
        storage_dir=args.storage_dir,
        epochs_override=args.epochs,
        max_train_samples=args.max_train_samples,
        lora_r=args.lora_r,
        lr_override=args.lr,
        batch_size_override=args.batch_size,
        grad_accum_override=args.grad_accum,
        load_in_4bit=False if args.no_4bit else None,
        use_grad_ckpt=not args.no_grad_ckpt,
        eval_val=not args.no_val_eval,
        val_batch_size=args.val_batch_size,
        max_val_samples=args.max_val_samples,
        resume_every=args.resume_every,
        auto_resume=not args.no_resume,
    )


if __name__ == "__main__":
    main()
