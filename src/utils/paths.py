"""Unified path management separating GitHub code from Google Drive data/checkpoints.

- Code, configs, docs, lightweight metrics JSON, and figures live under REPO_ROOT (synced to GitHub).
- Raw CSVs, rendered screenshots, processed JSONLs, checkpoints, and per-sample predictions live
  under STORAGE_ROOT (controlled by env var `DL_STORAGE_DIR`, e.g. Google Drive on Colab;
  defaults to REPO_ROOT locally where `.gitignore` excludes them).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO_ROOT / "configs" / "project_config.yaml"


def load_config(path: Path | str | None = None) -> Dict[str, Any]:
    cfg_path = Path(path) if path else CONFIG_PATH
    with cfg_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_storage_root(override: str | Path | None = None) -> Path:
    if override:
        root = Path(override)
    elif os.environ.get("DL_STORAGE_DIR"):
        root = Path(os.environ["DL_STORAGE_DIR"])
    else:
        root = REPO_ROOT
    root.mkdir(parents=True, exist_ok=True)
    return root


def raw_data_dir(storage_root: str | Path | None = None) -> Path:
    p = get_storage_root(storage_root) / "data" / "raw"
    p.mkdir(parents=True, exist_ok=True)
    return p


def images_dir(split: str, storage_root: str | Path | None = None) -> Path:
    p = get_storage_root(storage_root) / "data" / "images" / split
    p.mkdir(parents=True, exist_ok=True)
    return p


def processed_data_dir(storage_root: str | Path | None = None) -> Path:
    p = get_storage_root(storage_root) / "data" / "processed"
    p.mkdir(parents=True, exist_ok=True)
    return p


def checkpoint_dir(name: str, storage_root: str | Path | None = None) -> Path:
    p = get_storage_root(storage_root) / "checkpoints" / name
    p.mkdir(parents=True, exist_ok=True)
    return p


def predictions_dir(storage_root: str | Path | None = None) -> Path:
    p = get_storage_root(storage_root) / "predictions"
    p.mkdir(parents=True, exist_ok=True)
    return p


def results_metrics_dir() -> Path:
    p = REPO_ROOT / "results" / "metrics"
    p.mkdir(parents=True, exist_ok=True)
    return p


def results_figures_dir() -> Path:
    p = REPO_ROOT / "results" / "figures"
    p.mkdir(parents=True, exist_ok=True)
    return p
