"""Construct VLM instruction-tuning JSONL datasets with verbatim evidence spans.

Each JSONL record links a rendered SMS screenshot (`image_path`) to:
  - `label`: "scam" or "legit"
  - `evidence`: verbatim substring(s) from the original SMS text supporting the judgment,
    ensuring the VLM learns to cite text actually visible in the screenshot.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import List

import pandas as pd

from src.utils.paths import images_dir, processed_data_dir, raw_data_dir

SCAM_CUE_PATTERNS = [
    (re.compile(r"https?://\S+|www\.\S+|\b[\w-]+\.(?:com|net|org|top|xyz|co|info|ly|vc|uk|us)/\S*", re.I), 4.0),
    (re.compile(r"\b(?:urgent|immediately|suspended|locked|frozen|blocked|expire|24\s*hours?|final\s*notice)\b", re.I), 3.0),
    (re.compile(r"\b(?:verify|confirm|update|click|tap|reply|claim|redeem|unlock|reactivate)\b", re.I), 2.5),
    (re.compile(r"\b(?:bank|account|card|pin|otp|password|ssn|irs|tax|payroll|refund|invoice|wire|crypto|bitcoin|usdt)\b", re.I), 2.2),
    (re.compile(r"\b(?:package|parcel|delivery|usps|fedex|ups|dhl|customs|toll|unpaid|fee)\b", re.I), 2.2),
    (re.compile(r"\b(?:won|winner|prize|award|lottery|gift\s*card|cash|bonus|free|selected|congratulations)\b", re.I), 2.2),
    (re.compile(r"[$£€]\s?\d[\d,]*(?:\.\d+)?|\b\d{4,}\b", re.I), 1.5),
    (re.compile(r"\b(?:call|text|whatsapp|telegram)\s+(?:us|now|back|\+?\d)", re.I), 2.0),
]

CLAUSE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def extract_evidence_span(text: str, label: str, max_chars: int = 160) -> str:
    """Extract verbatim supporting text from the SMS without inventing words."""
    clean = re.sub(r"\s+", " ", str(text)).strip()
    if not clean:
        return ""
    if len(clean) <= max_chars:
        return clean

    clauses = [c.strip() for c in CLAUSE_SPLIT_RE.split(clean) if c.strip()]
    if len(clauses) <= 1:
        # Fall back to comma/semicolon chunks if single long sentence.
        clauses = [c.strip() for c in re.split(r"[;,]+\s+", clean) if c.strip()]
    if not clauses:
        return clean[:max_chars].strip()

    if label == "scam":
        scored: List[tuple[float, int, str]] = []
        for idx, clause in enumerate(clauses):
            score = 0.0
            for pat, weight in SCAM_CUE_PATTERNS:
                if pat.search(clause):
                    score += weight
            # Small preference for earlier context when scores tie.
            scored.append((score, -idx, clause))
        scored.sort(reverse=True)

        selected_indices: List[int] = []
        total_len = 0
        for score, neg_idx, clause in scored:
            idx = -neg_idx
            if selected_indices and score == 0.0:
                break
            added = len(clause) + (3 if selected_indices else 0)
            if total_len + added <= max_chars or not selected_indices:
                selected_indices.append(idx)
                total_len += added
            if len(selected_indices) >= 2:
                break

        selected_indices.sort()
        evidence = " ... ".join(clauses[i] for i in selected_indices)
        return evidence[:max_chars].strip()

    # For legit messages, cite the main opening clause verbatim.
    out = clauses[0]
    if len(out) < 50 and len(clauses) > 1 and len(out) + 1 + len(clauses[1]) <= max_chars:
        out = f"{out} {clauses[1]}"
    return out[:max_chars].strip()


def build_split_jsonl(
    split: str,
    storage_dir: str | None = None,
    limit: int | None = None,
) -> Path:
    csv_path = raw_data_dir(storage_dir) / f"{split}.csv"
    img_dir = images_dir(split, storage_dir)
    out_path = processed_data_dir(storage_dir) / f"vlm_{split}.jsonl"

    df = pd.read_csv(csv_path)
    if limit is not None:
        df = df.head(limit)

    records = 0
    missing_imgs = 0
    with out_path.open("w", encoding="utf-8") as f:
        for row in df.itertuples(index=False):
            img_path = img_dir / f"{row.sample_id}.png"
            if not img_path.exists():
                missing_imgs += 1
                continue
            evidence = extract_evidence_span(str(row.text), str(row.label))
            target_json = json.dumps(
                {"label": str(row.label), "evidence": evidence},
                ensure_ascii=False,
            )
            rec = {
                "sample_id": str(row.sample_id),
                "image_path": str(img_path),
                "label": str(row.label),
                "scam_type": str(getattr(row, "scam_type", "none")),
                "text": str(row.text),
                "evidence": evidence,
                "target_json": target_json,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            records += 1

    print(f"[{split}] Wrote {records} VLM records -> {out_path} (missing images: {missing_imgs})")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build VLM instruction JSONL datasets from rendered screenshots.")
    parser.add_argument("--storage-dir", type=str, default=None, help="Override DL_STORAGE_DIR")
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"], help="Splits to build")
    parser.add_argument("--limit", type=int, default=None, help="Build only first N rows per split")
    args = parser.parse_args()

    for sp in args.splits:
        build_split_jsonl(sp, storage_dir=args.storage_dir, limit=args.limit)


if __name__ == "__main__":
    main()
