"""Hugging Face Spaces entry point for Check With Us.

Automatically fetches optimal checkpoints (`vlm_lora_best_epoch2.zip` and `distilbert_checkpoint.zip`)
from GitHub Release `v1.0-artifacts` into `./hf_storage/checkpoints/` on startup, then launches
the elder-friendly Gradio UI (`web/app.py`).
"""

from __future__ import annotations

import os
import sys
import zipfile
from pathlib import Path
from typing import Dict

import requests

SPACE_ROOT = Path(__file__).resolve().parent
# Support running either when copied to HF Space root alongside `src/` or directly inside `web/hf_space/`
REPO_ROOT = SPACE_ROOT if (SPACE_ROOT / "src").exists() else SPACE_ROOT.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

STORAGE_DIR = REPO_ROOT / "hf_storage"
os.environ.setdefault("DL_STORAGE_DIR", str(STORAGE_DIR))

RELEASE_API = "https://api.github.com/repos/primeszml/DL_group_homework/releases/tags/v1.0-artifacts"
ASSET_TARGETS: Dict[str, Path] = {
    "distilbert_checkpoint.zip": STORAGE_DIR / "checkpoints" / "distilbert",
    "vlm_lora_best_epoch2.zip": STORAGE_DIR / "checkpoints" / "vlm_lora",
}


def bootstrap_release_weights() -> None:
    missing = {k: v for k, v in ASSET_TARGETS.items() if not v.exists() or not any(v.iterdir())}
    if not missing:
        return

    token = os.environ.get("GITHUB_TOKEN", "").strip()
    headers = {"Accept": "application/vnd.github+json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    try:
        resp = requests.get(RELEASE_API, headers=headers, timeout=30)
        resp.raise_for_status()
        assets = {a["name"]: a for a in resp.json().get("assets", [])}
    except Exception as exc:
        print(f"[HF Bootstrap Warning] Could not query GitHub Release v1.0-artifacts: {exc}", flush=True)
        return

    tmp_dir = STORAGE_DIR / "_downloads"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    dl_headers = {"Accept": "application/octet-stream"}
    if token:
        dl_headers["Authorization"] = f"Bearer {token}"

    for asset_name, target_dir in missing.items():
        if asset_name not in assets:
            continue
        url = assets[asset_name]["url"] if token else assets[asset_name]["browser_download_url"]
        zip_path = tmp_dir / asset_name
        print(f"[HF Bootstrap] Downloading {asset_name} ...", flush=True)
        with requests.get(url, headers=dl_headers if token else {}, stream=True, timeout=300) as r:
            r.raise_for_status()
            with zip_path.open("wb") as f:
                for chunk in r.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
        target_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(target_dir)
        zip_path.unlink(missing_ok=True)
        print(f"[HF Bootstrap] Extracted {asset_name} -> {target_dir}", flush=True)


bootstrap_release_weights()

from web.app import CUSTOM_CSS, build_demo  # noqa: E402
import gradio as gr  # noqa: E402
import inspect  # noqa: E402

demo = build_demo(storage_dir=str(STORAGE_DIR))

if __name__ == "__main__":
    launch_kwargs = {}
    if "css" in inspect.signature(demo.launch).parameters and "css" not in inspect.signature(gr.Blocks.__init__).parameters:
        launch_kwargs["css"] = CUSTOM_CSS
    demo.launch(**launch_kwargs)
