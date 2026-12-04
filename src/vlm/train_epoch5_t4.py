"""Resumable Epoch 5 LoRA training on T4 (4-bit NF4, every-500-step Drive checkpoints)."""
from __future__ import annotations
import argparse, json, math, subprocess, time
from pathlib import Path
from typing import Any, Dict, List
import torch
from peft import PeftModel, prepare_model_for_kbit_training
from tqdm import tqdm
from transformers import AutoProcessor, BitsAndBytesConfig, get_cosine_schedule_with_warmup
from src.utils.metrics import save_json
from src.utils.paths import checkpoint_dir, load_config, processed_data_dir, results_metrics_dir
from src.vlm.infer_vlm import _load_vlm_class
from src.vlm.train_vlm_lora import ScreenshotSFTDataset, prepare_training_batch

def _log(msg: str, log_file: Path) -> None:
    print(msg, flush=True)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    with log_file.open("a", encoding="utf-8") as f:
        f.write(msg + "\n")

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--storage-dir", type=str, default=None)
    p.add_argument("--resume-from", type=str, default=None)
    p.add_argument("--output-dir", type=str, default=None)
    p.add_argument("--resume-dir", type=str, default=None)
    p.add_argument("--lr", type=float, default=2.5e-5)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=16)
    p.add_argument("--warmup-ratio", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=47)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--max-train-samples", type=int, default=None)
    p.add_argument("--skip-if-exists", action="store_true")
    args = p.parse_args()

    cfg = load_config()
    vcfg = cfg["vlm"]
    base_model = vcfg["base_model"]
    ckpt_root = checkpoint_dir("vlm_lora", args.storage_dir).parent
    storage_root = ckpt_root.parent
    resume_from = Path(args.resume_from) if args.resume_from else (ckpt_root / "vlm_lora_epoch_4")
    output_dir = Path(args.output_dir) if args.output_dir else (ckpt_root / "vlm_lora_epoch_5")
    resume_dir = Path(args.resume_dir) if args.resume_dir else (ckpt_root / "vlm_lora_epoch_5_resume")
    log_file = storage_root / "epoch5_run.log"

    if args.skip_if_exists and (output_dir / "adapter_model.safetensors").exists():
        _log(f"[Epoch 5] Final checkpoint already exists at {output_dir}, skipping training.", log_file)
        return

    train_jsonl = processed_data_dir(args.storage_dir) / "vlm_train.jsonl"
    dataset = ScreenshotSFTDataset(train_jsonl, max_samples=args.max_train_samples)
    g = torch.Generator().manual_seed(args.seed)
    indices = torch.randperm(len(dataset), generator=g).tolist()
    chunks = [indices[i : i + args.batch_size] for i in range(0, len(indices), args.batch_size)]
    total_steps = len(chunks)
    total_opt_steps = max(1, math.ceil(total_steps / args.grad_accum))
    warmup_steps = int(total_opt_steps * args.warmup_ratio)

    resume_state_path = resume_dir / "resume_state.json"
    start_step_idx = 0
    ep5_opt_step = 0
    prev_elapsed = 0.0
    ep5_loss_history: List[Dict[str, Any]] = []
    adapter_src = resume_from
    if resume_state_path.exists() and (resume_dir / "adapter_model.safetensors").exists():
        st = json.loads(resume_state_path.read_text(encoding="utf-8"))
        start_step_idx = int(st.get("step_idx", 0))
        ep5_opt_step = int(st.get("opt_step", 0))
        prev_elapsed = float(st.get("elapsed_seconds", 0.0))
        ep5_loss_history = list(st.get("loss_history", []))
        adapter_src = resume_dir
        _log(f"[Epoch 5] Resuming from {resume_dir} at step {start_step_idx}/{total_steps} (opt_step={ep5_opt_step})", log_file)
    else:
        _log(f"[Epoch 5] Starting fresh from {resume_from} | total_steps={total_steps} | lr={args.lr}", log_file)

    processor = AutoProcessor.from_pretrained(
        base_model,
        min_pixels=int(vcfg.get("min_pixels", 28 * 28 * 4)),
        max_pixels=int(vcfg.get("max_pixels", 28 * 28 * 200)),
    )
    assistant_prefix_ids = processor.tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    model_cls = _load_vlm_class()
    model = model_cls.from_pretrained(base_model, quantization_config=bnb_cfg, device_map="auto")
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    model = PeftModel.from_pretrained(model, str(adapter_src), is_trainable=True)
    model.print_trainable_parameters()
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    assert trainable_params, "No trainable LoRA parameters found!"

    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_opt_steps)
    trainer_state_path = resume_dir / "trainer_state.pt"
    if adapter_src == resume_dir and trainer_state_path.exists():
        ts = torch.load(trainer_state_path, map_location="cpu", weights_only=False)
        optimizer.load_state_dict(ts["optimizer"])
        scheduler.load_state_dict(ts["scheduler"])
        _log(f"[Epoch 5] Restored optimizer & scheduler state at opt_step={ep5_opt_step}", log_file)
    elif ep5_opt_step > 0:
        for _ in range(ep5_opt_step):
            scheduler.step()

    log_path = results_metrics_dir() / "vlm_lora_train_log.json"
    prev_max_opt_step = 0
    if log_path.exists():
        old_log = json.loads(log_path.read_text(encoding="utf-8"))
        old_hist = [h for h in old_log.get("history", []) if int(h.get("epoch", 0)) < 5]
        if old_hist:
            prev_max_opt_step = max(int(h.get("opt_step", 0)) for h in old_hist)

    model.train()
    optimizer.zero_grad()
    accum_loss = 0.0
    accum_count = 0
    recent_losses: List[float] = []
    t_start = time.time()

    pbar = tqdm(enumerate(chunks, start=1), total=total_steps, initial=start_step_idx, desc="Epoch 5 T4", mininterval=60.0)
    for step_idx, idx_chunk in pbar:
        if step_idx <= start_step_idx:
            continue
        batch_recs = [dataset[j] for j in idx_chunk]
        batch = prepare_training_batch(processor, batch_recs, assistant_prefix_ids)
        batch = {k: v.to(model.device) if hasattr(v, "to") else v for k, v in batch.items()}
        outputs = model(**batch)
        loss = outputs.loss / args.grad_accum
        loss.backward()
        accum_loss += float(outputs.loss.detach().item())
        accum_count += 1

        if step_idx % args.grad_accum == 0 or step_idx == total_steps:
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            ep5_opt_step += 1
            avg_loss = accum_loss / max(accum_count, 1)
            recent_losses.append(avg_loss)
            ep5_loss_history.append({
                "epoch": 5,
                "opt_step": prev_max_opt_step + ep5_opt_step,
                "loss": round(avg_loss, 4),
                "lr": round(float(scheduler.get_last_lr()[0]), 8),
            })
            accum_loss = 0.0
            accum_count = 0

        if step_idx % args.save_every == 0 and step_idx < total_steps:
            resume_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(resume_dir)
            torch.save({"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict()}, trainer_state_path)
            elapsed = prev_elapsed + (time.time() - t_start)
            mean_loss = sum(recent_losses[-32:]) / max(1, len(recent_losses[-32:])) if recent_losses else (accum_loss / max(accum_count, 1))
            tmp_state = resume_dir / "resume_state.json.tmp"
            tmp_state.write_text(json.dumps({
                "step_idx": step_idx,
                "opt_step": ep5_opt_step,
                "elapsed_seconds": round(elapsed, 1),
                "loss_history": ep5_loss_history,
            }), encoding="utf-8")
            tmp_state.replace(resume_state_path)
            _log(f"[Epoch 5] step {step_idx}/{total_steps} | loss={mean_loss:.4f} | elapsed={elapsed:.1f}s", log_file)

    total_elapsed = prev_elapsed + (time.time() - t_start)
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir)
    processor.save_pretrained(output_dir)
    _log(f"[Epoch 5] step {total_steps}/{total_steps} | DONE | saved={output_dir} | elapsed={total_elapsed:.1f}s", log_file)

    if log_path.exists():
        log_data = json.loads(log_path.read_text(encoding="utf-8"))
    else:
        log_data = {"base_model": base_model, "load_in_4bit": True, "train_samples": len(dataset), "history": []}
    merged_hist = [h for h in log_data.get("history", []) if int(h.get("epoch", 0)) != 5] + ep5_loss_history
    log_data["history"] = merged_hist
    log_data["epochs"] = max(int(log_data.get("epochs", 0)), 5)
    log_data["epochs_completed"] = max(int(log_data.get("epochs_completed", 0)), 5)
    save_json(log_data, log_path)

if __name__ == "__main__":
    main()