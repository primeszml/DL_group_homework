"""Two-stage screenshot baseline: OCR (EasyOCR / Tesseract) -> fine-tuned DistilBERT.

Runs OCR over the exact same 884 test screenshots, strips non-message UI chrome if possible
while faithfully keeping raw OCR output for error attribution, then classifies using the
exact DistilBERT checkpoint + temperature + threshold calibrated on `val.csv`.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm

from src.baselines.train_distilbert import load_distilbert_checkpoint, predict_logits
from src.utils.metrics import compute_binary_metrics, format_metrics_summary, save_json
from src.utils.paths import (
    images_dir,
    predictions_dir,
    processed_data_dir,
    raw_data_dir,
    results_metrics_dir,
)

# Common fixed chrome strings rendered in our screenshot UI header/footer.
UI_CHROME_PATTERNS = [
    re.compile(r"^\d{1,2}:\d{2}$"),
    re.compile(r"^5G\s*\d+%$", re.I),
    re.compile(r"^Text\s+Message(?:\s*[·•.-]\s*SMS)?$", re.I),
    re.compile(r"^Today\s+\d{1,2}:\d{2}$", re.I),
    re.compile(r"^(?:\+1\s*\(\d{3}\)\s*\d{3}-\d{4}|\+44\s*7\d{3}\s*\d{6}|\d{5})$"),
]


def _clean_ocr_lines(lines: List[str], strip_chrome: bool = True) -> str:
    kept = []
    for line in lines:
        s = line.strip()
        if not s:
            continue
        if strip_chrome and any(p.match(s) for p in UI_CHROME_PATTERNS):
            continue
        kept.append(s)
    return " ".join(kept).strip()


def extract_ocr_texts(
    df: pd.DataFrame,
    img_root: Path,
    engine: str = "easyocr",
    strip_chrome: bool = True,
) -> List[str]:
    texts: List[str] = []
    if engine == "easyocr":
        import easyocr

        reader = easyocr.Reader(["en"], gpu=torch.cuda.is_available())
        for row in tqdm(df.itertuples(index=False), total=len(df), desc="EasyOCR"):
            img_path = img_root / f"{row.sample_id}.png"
            raw_lines = reader.readtext(str(img_path), detail=0, paragraph=False)
            texts.append(_clean_ocr_lines([str(x) for x in raw_lines], strip_chrome=strip_chrome))
    elif engine == "tesseract":
        import pytesseract

        for row in tqdm(df.itertuples(index=False), total=len(df), desc="Tesseract OCR"):
            img_path = img_root / f"{row.sample_id}.png"
            raw_str = pytesseract.image_to_string(Image.open(img_path))
            texts.append(_clean_ocr_lines(raw_str.splitlines(), strip_chrome=strip_chrome))
    else:
        raise ValueError(f"Unsupported OCR engine: {engine}. Choose 'easyocr' or 'tesseract'.")
    return texts


def run_ocr_pipeline(
    storage_dir: str | None = None,
    engine: str = "easyocr",
    overwrite_ocr: bool = False,
    limit: int | None = None,
) -> dict:
    te = pd.read_csv(raw_data_dir(storage_dir) / "test.csv")
    if limit is not None:
        te = te.head(limit)

    ocr_cache = processed_data_dir(storage_dir) / f"test_ocr_{engine}.csv"
    if ocr_cache.exists() and not overwrite_ocr and limit is None:
        print(f"Loading cached OCR texts from {ocr_cache}")
        ocr_df = pd.read_csv(ocr_cache)
        ocr_df["ocr_text"] = ocr_df["ocr_text"].fillna("").astype(str)
    else:
        img_root = images_dir("test", storage_dir)
        ocr_texts = extract_ocr_texts(te, img_root, engine=engine)
        ocr_df = pd.DataFrame(
            {
                "sample_id": te["sample_id"],
                "raw_text": te["text"],
                "ocr_text": ocr_texts,
                "y_true": te["label"],
                "scam_type": te["scam_type"],
            }
        )
        if limit is None:
            ocr_df.to_csv(ocr_cache, index=False)
            print(f"Saved OCR cache -> {ocr_cache}")

    model, tokenizer, meta, device = load_distilbert_checkpoint(storage_dir)
    logits = predict_logits(
        model,
        tokenizer,
        ocr_df["ocr_text"].tolist(),
        max_len=int(meta["max_len"]),
        device=device,
    )
    probs = (logits / float(meta["temperature"])).softmax(dim=1)[:, 1].numpy()
    thr = float(meta["threshold"])
    y_pred = np.where(probs >= thr, "scam", "legit")

    test_metrics = compute_binary_metrics(ocr_df["y_true"], y_pred, ocr_df["scam_type"])
    result = {
        "model": f"OCR ({engine}) + DistilBERT",
        "ocr_engine": engine,
        "modality": "screenshot",
        "temperature": round(float(meta["temperature"]), 4),
        "threshold": round(thr, 4),
        "test": test_metrics,
    }

    pred_df = pd.DataFrame(
        {
            "sample_id": ocr_df["sample_id"],
            "y_true": ocr_df["y_true"],
            "scam_type": ocr_df["scam_type"],
            "raw_text": ocr_df["raw_text"],
            "ocr_text": ocr_df["ocr_text"],
            "prob_scam": np.round(probs, 6),
            "y_pred": y_pred,
        }
    )
    pred_df.to_csv(predictions_dir(storage_dir) / "pred_ocr_distilbert.csv", index=False)

    metrics_path = save_json(result, results_metrics_dir() / "ocr_distilbert_eval.json")
    print(format_metrics_summary(f"OCR({engine})+DistilBERT (Test)", test_metrics))
    print(f"Saved metrics -> {metrics_path}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run OCR + DistilBERT pipeline on test screenshots.")
    parser.add_argument("--storage-dir", type=str, default=None, help="Override DL_STORAGE_DIR")
    parser.add_argument("--engine", type=str, default="easyocr", choices=["easyocr", "tesseract"])
    parser.add_argument("--overwrite-ocr", action="store_true", help="Re-run OCR even if cache exists")
    parser.add_argument("--limit", type=int, default=None, help="Run only first N test images (smoke test)")
    args = parser.parse_args()
    run_ocr_pipeline(
        storage_dir=args.storage_dir,
        engine=args.engine,
        overwrite_ocr=args.overwrite_ocr,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()
