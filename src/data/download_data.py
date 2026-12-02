"""Download official Check With Us text splits and assign deterministic sample_id.

Upstream source: https://github.com/builtbyd3v/checkwithus/tree/main/ml/data
Expected official split sizes:
  - train.csv : 7,608 rows (real + synthetic)
  - val.csv   :   854 rows (100% real text)
  - test.csv  :   884 rows (100% real text)
  - probe.csv :    85 rows (held-out synthetic probe)
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import pandas as pd
import requests

from src.utils.paths import load_config, raw_data_dir

EXPECTED_COUNTS = {
    "train": 7608,
    "val": 854,
    "test": 884,
}


def download_splits(
    splits: List[str] | None = None,
    storage_dir: str | None = None,
    force: bool = False,
) -> Path:
    cfg = load_config()
    base_url = cfg["data"]["upstream_base_url"].rstrip("/")
    splits = splits or cfg["data"]["splits"]
    out_dir = raw_data_dir(storage_dir)

    print(f"Target raw data directory: {out_dir}")
    for split in splits:
        out_path = out_dir / f"{split}.csv"
        if not out_path.exists() or force:
            url = f"{base_url}/{split}.csv"
            print(f"Downloading {url} ...")
            resp = requests.get(url, timeout=60)
            resp.raise_for_status()
            out_path.write_bytes(resp.content)
        else:
            print(f"Found existing {out_path}, skipping download (use --force to re-download).")

        df = pd.read_csv(out_path)
        df["text"] = df["text"].fillna("").astype(str)
        df["label"] = df["label"].astype(str).str.strip().str.lower()
        if "scam_type" not in df.columns:
            df["scam_type"] = "unknown"
        else:
            df["scam_type"] = df["scam_type"].fillna("none").astype(str)

        # Assign deterministic sample_id as the first column so every pipeline joins cleanly.
        sample_ids = [f"{split}_{i:05d}" for i in range(len(df))]
        if "sample_id" in df.columns:
            df["sample_id"] = sample_ids
        else:
            df.insert(0, "sample_id", sample_ids)
        df.to_csv(out_path, index=False)

        n_scam = int((df["label"] == "scam").sum())
        n_legit = int((df["label"] == "legit").sum())
        expected = EXPECTED_COUNTS.get(split)
        status = "OK" if (expected is None or len(df) == expected) else f"MISMATCH(expected {expected})"
        print(f"  - {split:5s}: total={len(df):5d} | scam={n_scam:4d} | legit={n_legit:4d} | check={status}")

    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Check With Us official dataset splits.")
    parser.add_argument("--storage-dir", type=str, default=None, help="Override DL_STORAGE_DIR")
    parser.add_argument("--splits", nargs="+", default=None, help="Splits to download (default: train val test probe)")
    parser.add_argument("--force", action="store_true", help="Force re-download even if file exists")
    args = parser.parse_args()
    download_splits(splits=args.splits, storage_dir=args.storage_dir, force=args.force)


if __name__ == "__main__":
    main()
