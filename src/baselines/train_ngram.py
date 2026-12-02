"""Reproduce the official Check With Us n-gram + Logistic Regression baseline.

Faithfully follows `builtbyd3v/checkwithus/ml/train_ngram.py`:
- Hashed character 3/4/5-grams + word unigrams + word bigrams (FNV-1a, 2^18 buckets).
- Validation-set threshold calibration targeting 97% scam recall.
- Saves checkpoint to `STORAGE/checkpoints/ngram/`, predictions to `STORAGE/predictions/`,
  and lightweight metrics summary JSON to `results/metrics/ngram_text_eval.json`.
"""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch

from src.utils.metrics import compute_binary_metrics, format_metrics_summary, save_json
from src.utils.paths import (
    checkpoint_dir,
    load_config,
    predictions_dir,
    raw_data_dir,
    results_metrics_dir,
)


def fnv1a(s: str) -> int:
    h = 0x811C9DC5
    for b in s.encode("utf-8"):
        h = ((h ^ b) * 0x01000193) & 0xFFFFFFFF
    return h


def extract_features(text: str, bits: int = 18, char_ns: Tuple[int, ...] = (3, 4, 5)) -> List[int]:
    s = re.sub(r"\s+", " ", re.sub(r"[0-9]", "0", str(text).lower())).strip()
    grams: List[str] = []
    padded = f" {s} "
    for n in char_ns:
        grams += ["c:" + padded[i : i + n] for i in range(max(0, len(padded) - n + 1))]
    words = s.split(" ") if s else []
    grams += ["w:" + w for w in words]
    grams += ["b:" + a + " " + b for a, b in zip(words, words[1:])]
    mask = (1 << bits) - 1
    return sorted({fnv1a(g) & mask for g in grams})


def build_bags(
    texts: List[str],
    bits: int = 18,
    char_ns: Tuple[int, ...] = (3, 4, 5),
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ids: List[int] = []
    offsets: List[int] = []
    weights: List[float] = []
    for t in texts:
        f = extract_features(t, bits=bits, char_ns=char_ns)
        offsets.append(len(ids))
        ids += f
        if f:
            weights += [1.0 / math.sqrt(len(f))] * len(f)
    return (
        torch.tensor(ids, dtype=torch.long),
        torch.tensor(offsets, dtype=torch.long),
        torch.tensor(weights, dtype=torch.float32),
    )


class HashedNGramLR(torch.nn.Module):
    def __init__(self, bits: int = 18):
        super().__init__()
        self.bits = bits
        self.w = torch.nn.EmbeddingBag(1 << bits, 1, mode="sum")
        torch.nn.init.zeros_(self.w.weight)
        self.b = torch.nn.Parameter(torch.zeros(1))

    def forward(self, ids: torch.Tensor, offsets: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        return self.w(ids, offsets, per_sample_weights=weights).squeeze(1) + self.b


@torch.no_grad()
def predict_probs(
    model: HashedNGramLR,
    texts: List[str],
    bits: int = 18,
    char_ns: Tuple[int, ...] = (3, 4, 5),
) -> np.ndarray:
    model.eval()
    ids, offsets, weights = build_bags(texts, bits=bits, char_ns=char_ns)
    return torch.sigmoid(model(ids, offsets, weights)).cpu().numpy()


def load_ngram_checkpoint(storage_dir: str | None = None):
    import json

    ckpt = checkpoint_dir("ngram", storage_dir)
    meta = json.loads((ckpt / "ngram_meta.json").read_text(encoding="utf-8"))
    model = HashedNGramLR(bits=int(meta["bits"]))
    state = torch.load(ckpt / "ngram_model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model, meta


def train_and_eval(storage_dir: str | None = None) -> dict:
    cfg = load_config()
    seed = int(cfg["project"]["seed"])
    target_recall = float(cfg["baselines"]["target_recall"])
    ncfg = cfg["baselines"]["ngram"]
    bits = int(ncfg["bits"])
    char_ns = tuple(int(x) for x in ncfg["char_ns"])
    epochs = int(ncfg["epochs"])
    batch_size = int(ncfg["batch_size"])
    lr = float(ncfg["lr"])
    wd = float(ncfg["weight_decay"])

    torch.manual_seed(seed)
    raw_dir = raw_data_dir(storage_dir)
    tr = pd.read_csv(raw_dir / "train.csv")
    va = pd.read_csv(raw_dir / "val.csv")
    te = pd.read_csv(raw_dir / "test.csv")

    model = HashedNGramLR(bits=bits)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    y_train = torch.tensor((tr["label"] == "scam").astype(float).values, dtype=torch.float32)
    texts = tr["text"].fillna("").astype(str).tolist()
    g = torch.Generator().manual_seed(seed)

    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(texts), generator=g).tolist()
        total_loss = 0.0
        for i in range(0, len(order), batch_size):
            idx = order[i : i + batch_size]
            logits = model(*build_bags([texts[j] for j in idx], bits=bits, char_ns=char_ns))
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y_train[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += loss.item() * len(idx)
        print(f"[n-gram LR] epoch {epoch + 1:2d}/{epochs}: loss={total_loss / len(texts):.4f}", flush=True)

    # Calibrate decision threshold on validation set only.
    p_val = predict_probs(model, va["text"].fillna("").astype(str).tolist(), bits=bits, char_ns=char_ns)
    scam_probs = np.sort(p_val[(va["label"] == "scam").values])[::-1]
    thr = float(scam_probs[max(0, math.ceil(target_recall * len(scam_probs)) - 1)])

    p_test = predict_probs(model, te["text"].fillna("").astype(str).tolist(), bits=bits, char_ns=char_ns)
    val_metrics = compute_binary_metrics(va["label"], p_val >= thr, va["scam_type"])
    test_metrics = compute_binary_metrics(te["label"], p_test >= thr, te["scam_type"])

    result = {
        "model": "n-gram + Logistic Regression",
        "modality": "raw_text",
        "bits": bits,
        "char_ns": list(char_ns),
        "target_val_recall": target_recall,
        "threshold": round(thr, 6),
        "val": val_metrics,
        "test": test_metrics,
    }

    # Save heavy checkpoint to storage (ignored by Git).
    ckpt = checkpoint_dir("ngram", storage_dir)
    torch.save(model.state_dict(), ckpt / "ngram_model.pt")
    save_json({"bits": bits, "char_ns": list(char_ns), "threshold": thr}, ckpt / "ngram_meta.json")

    # Save per-sample test predictions to storage.
    pred_df = pd.DataFrame(
        {
            "sample_id": te["sample_id"],
            "y_true": te["label"],
            "scam_type": te["scam_type"],
            "prob_scam": np.round(p_test, 6),
            "y_pred": np.where(p_test >= thr, "scam", "legit"),
        }
    )
    pred_path = predictions_dir(storage_dir) / "pred_text_ngram.csv"
    pred_df.to_csv(pred_path, index=False)

    # Save lightweight evaluation JSON to repo results/ (synced to GitHub).
    metrics_path = save_json(result, results_metrics_dir() / "ngram_text_eval.json")
    print(format_metrics_summary("n-gram + LR (Val) ", val_metrics))
    print(format_metrics_summary("n-gram + LR (Test)", test_metrics))
    print(f"Saved checkpoint -> {ckpt}\nSaved metrics    -> {metrics_path}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate n-gram + LR baseline.")
    parser.add_argument("--storage-dir", type=str, default=None, help="Override DL_STORAGE_DIR")
    args = parser.parse_args()
    train_and_eval(storage_dir=args.storage_dir)


if __name__ == "__main__":
    main()
