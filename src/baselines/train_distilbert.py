"""Reproduce the official Check With Us DistilBERT binary classifier baseline.

Faithfully follows `builtbyd3v/checkwithus/ml/train_guard.py`, upgraded for Google Colab CUDA GPUs:
- Fine-tunes `distilbert-base-uncased` for 2 epochs (max_len=128, batch=32, lr=5e-5).
- Fits LBFGS temperature scaling on validation logits and calibrates threshold for 97% val recall.
- Saves weights & calibration metadata to `STORAGE/checkpoints/distilbert/`,
  per-sample test predictions to `STORAGE/predictions/pred_text_distilbert.csv`,
  and lightweight summary JSON to `results/metrics/distilbert_text_eval.json`.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch
from torch.nn.functional import cross_entropy
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.utils.metrics import compute_binary_metrics, format_metrics_summary, save_json
from src.utils.paths import (
    checkpoint_dir,
    load_config,
    predictions_dir,
    raw_data_dir,
    results_metrics_dir,
)


def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _batches(tokenizer, texts: List[str], batch_size: int, max_len: int, device: str):
    for i in range(0, len(texts), batch_size):
        enc = tokenizer(
            texts[i : i + batch_size],
            truncation=True,
            max_length=max_len,
            padding=True,
            return_token_type_ids=False,
            return_tensors="pt",
        )
        enc.pop("token_type_ids", None)
        yield i, {k: v.to(device) for k, v in enc.items()}


@torch.no_grad()
def predict_logits(
    model,
    tokenizer,
    texts: List[str],
    max_len: int = 128,
    batch_size: int = 128,
    device: str = "cpu",
) -> torch.Tensor:
    model.eval()
    chunks = []
    for _, b in _batches(tokenizer, texts, batch_size, max_len, device):
        chunks.append(model(**b).logits.float().cpu())
    return torch.cat(chunks, dim=0)


def fit_temperature(logits: torch.Tensor, y: torch.Tensor) -> float:
    t = torch.ones(1, requires_grad=True)
    opt = torch.optim.LBFGS([t], lr=0.1, max_iter=200)

    def step():
        opt.zero_grad()
        loss = cross_entropy(logits / t.clamp(min=0.05), y)
        loss.backward()
        return loss

    opt.step(step)
    return float(t.clamp(min=0.05).item())


def compute_ece(probs: torch.Tensor, y: torch.Tensor, bins: int = 10) -> float:
    idx = (probs * bins).long().clamp(max=bins - 1)
    total = 0.0
    for b in range(bins):
        mask = idx == b
        if mask.any():
            total += mask.float().mean().item() * abs(probs[mask].mean().item() - y[mask].float().mean().item())
    return round(float(total), 4)


def load_distilbert_checkpoint(storage_dir: str | None = None, device: str | None = None):
    dev = device or get_device()
    ckpt = checkpoint_dir("distilbert", storage_dir)
    meta = json.loads((ckpt / "guard_meta.json").read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(ckpt)
    model = AutoModelForSequenceClassification.from_pretrained(ckpt).to(dev)
    model.eval()
    return model, tokenizer, meta, dev


def train_and_eval(storage_dir: str | None = None, epochs_override: int | None = None) -> dict:
    cfg = load_config()
    seed = int(cfg["project"]["seed"])
    target_recall = float(cfg["baselines"]["target_recall"])
    dcfg = cfg["baselines"]["distilbert"]
    base_model = str(dcfg["base_model"])
    max_len = int(dcfg["max_len"])
    epochs = int(epochs_override or dcfg["epochs"])
    batch_size = int(dcfg["batch_size"])
    lr = float(dcfg["lr"])

    torch.manual_seed(seed)
    device = get_device()
    raw_dir = raw_data_dir(storage_dir)
    tr = pd.read_csv(raw_dir / "train.csv")
    va = pd.read_csv(raw_dir / "val.csv")
    te = pd.read_csv(raw_dir / "test.csv")

    print(f"[DistilBERT] device={device} | train={len(tr)} | val={len(va)} | test={len(te)}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForSequenceClassification.from_pretrained(base_model, num_labels=2).to(device)

    y_tr = torch.tensor((tr["label"] == "scam").astype(int).values, dtype=torch.long)
    y_va = torch.tensor((va["label"] == "scam").astype(int).values, dtype=torch.long)
    y_te = torch.tensor((te["label"] == "scam").astype(int).values, dtype=torch.long)
    tr_texts = tr["text"].fillna("").astype(str).tolist()
    va_texts = va["text"].fillna("").astype(str).tolist()
    te_texts = te["text"].fillna("").astype(str).tolist()

    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    steps_per_epoch = math.ceil(len(tr_texts) / batch_size)
    total_steps = max(1, epochs * steps_per_epoch)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: max(0.0, 1.0 - s / total_steps))
    g = torch.Generator().manual_seed(seed)

    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(tr_texts), generator=g).tolist()
        shuffled = [tr_texts[i] for i in order]
        ys = y_tr[order]
        t0, running = time.time(), 0.0
        for i, batch in _batches(tokenizer, shuffled, batch_size, max_len, device):
            loss = cross_entropy(model(**batch).logits, ys[i : i + batch_size].to(device))
            loss.backward()
            opt.step()
            sched.step()
            opt.zero_grad()
            running += loss.item()
        print(
            f"[DistilBERT] epoch {epoch + 1}/{epochs}: loss={running / steps_per_epoch:.4f} ({time.time() - t0:.1f}s)",
            flush=True,
        )

    # Temperature calibration & threshold tuning strictly on validation set.
    val_logits = predict_logits(model, tokenizer, va_texts, max_len=max_len, device=device)
    temp = fit_temperature(val_logits, y_va)
    p_val = (val_logits / temp).softmax(dim=1)[:, 1]

    k = math.ceil(target_recall * int(y_va.sum().item()))
    thr = float(p_val[y_va == 1].sort(descending=True).values[max(0, k - 1)].item())

    test_logits = predict_logits(model, tokenizer, te_texts, max_len=max_len, device=device)
    p_test = (test_logits / temp).softmax(dim=1)[:, 1]

    val_metrics = compute_binary_metrics(va["label"], (p_val >= thr).numpy(), va["scam_type"])
    val_metrics["ece"] = compute_ece(p_val, y_va)
    test_metrics = compute_binary_metrics(te["label"], (p_test >= thr).numpy(), te["scam_type"])
    test_metrics["ece"] = compute_ece(p_test, y_te)

    result = {
        "model": "DistilBERT (Fine-tuned)",
        "base_model": base_model,
        "modality": "raw_text",
        "epochs": epochs,
        "max_len": max_len,
        "temperature": round(temp, 4),
        "threshold": round(thr, 4),
        "val": val_metrics,
        "test": test_metrics,
    }

    # Save weights to storage (ignored by Git).
    ckpt = checkpoint_dir("distilbert", storage_dir)
    model.save_pretrained(ckpt)
    tokenizer.save_pretrained(ckpt)
    save_json(
        {"base_model": base_model, "max_len": max_len, "temperature": temp, "threshold": thr},
        ckpt / "guard_meta.json",
    )

    # Save per-sample test predictions to storage for OCR error attribution.
    pred_df = pd.DataFrame(
        {
            "sample_id": te["sample_id"],
            "y_true": te["label"],
            "scam_type": te["scam_type"],
            "prob_scam": np.round(p_test.numpy(), 6),
            "y_pred": np.where(p_test.numpy() >= thr, "scam", "legit"),
        }
    )
    pred_df.to_csv(predictions_dir(storage_dir) / "pred_text_distilbert.csv", index=False)

    metrics_path = save_json(result, results_metrics_dir() / "distilbert_text_eval.json")
    print(format_metrics_summary("DistilBERT (Val) ", val_metrics))
    print(format_metrics_summary("DistilBERT (Test)", test_metrics))
    print(f"Saved checkpoint -> {ckpt}\nSaved metrics    -> {metrics_path}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate DistilBERT baseline.")
    parser.add_argument("--storage-dir", type=str, default=None, help="Override DL_STORAGE_DIR")
    parser.add_argument("--epochs", type=int, default=None, help="Override training epochs")
    args = parser.parse_args()
    train_and_eval(storage_dir=args.storage_dir, epochs_override=args.epochs)


if __name__ == "__main__":
    main()
