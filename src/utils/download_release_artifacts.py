"""Download and extract GitHub Release v1.0-artifacts (checkpoints & test screenshots)."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REPO = "primeszml/DL_group_homework"
DEFAULT_TAG = "v1.0-artifacts"

ARTIFACT_TARGETS: Dict[str, str] = {
    "vlm_lora_best_epoch2.zip": "checkpoints/vlm_lora",
    "distilbert_checkpoint.zip": "checkpoints/distilbert",
    "test_screenshots_884.zip": "data/images/test",
}


class _StripAuthRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is not None and "Authorization" in new_req.headers:
            # Strip GitHub Bearer token when redirected to S3/Azure CDN
            new_req.remove_header("Authorization")
        return new_req


def _fetch_release(repo: str, tag: str, token: str | None) -> dict:
    api_url = f"https://api.github.com/repos/{repo}/releases/tags/{tag}"
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "checkwithus-artifact-downloader",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(api_url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"Failed to query release {api_url} (HTTP {e.code}): {body[:300]}") from e


def _download_file(url: str, dest: Path, token: str | None, use_api_asset: bool) -> None:
    headers = {"User-Agent": "checkwithus-artifact-downloader"}
    if use_api_asset:
        headers["Accept"] = "application/octet-stream"
    if token:
        headers["Authorization"] = f"Bearer {token}"
    opener = urllib.request.build_opener(_StripAuthRedirectHandler())
    req = urllib.request.Request(url, headers=headers)
    with opener.open(req, timeout=300) as resp, open(dest, "wb") as fout:
        shutil.copyfileobj(resp, fout, length=1024 * 1024)


def _safe_extract(zip_path: Path, target_dir: Path) -> int:
    target_dir.mkdir(parents=True, exist_ok=True)
    target_resolved = target_dir.resolve()
    count = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            if member.is_dir():
                continue
            out_path = (target_dir / member.filename).resolve()
            if not str(out_path).startswith(str(target_resolved) + os.sep) and out_path != target_resolved:
                raise RuntimeError(f"Unsafe path in zip: {member.filename}")
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member, "r") as src, open(out_path, "wb") as dst:
                shutil.copyfileobj(src, dst)
            count += 1
    return count


def download_artifacts(
    repo: str = DEFAULT_REPO,
    tag: str = DEFAULT_TAG,
    root_dir: Path = REPO_ROOT,
    token: str | None = None,
) -> None:
    tok = (token if token is not None else os.environ.get("GITHUB_TOKEN", "")).strip() or None
    rel = _fetch_release(repo, tag, tok)
    assets_by_name = {a["name"]: a for a in rel.get("assets", [])}
    missing = [name for name in ARTIFACT_TARGETS if name not in assets_by_name]
    if missing:
        raise RuntimeError(f"Release {tag} missing expected assets: {missing}")

    with tempfile.TemporaryDirectory(prefix="dl_artifacts_") as tmp:
        tmp_dir = Path(tmp)
        for asset_name, rel_target in ARTIFACT_TARGETS.items():
            asset = assets_by_name[asset_name]
            target_dir = root_dir / rel_target
            zip_path = tmp_dir / asset_name
            dl_url = asset["url"] if tok else asset["browser_download_url"]
            print(f"Downloading {asset_name} ({asset['size']:,} bytes) -> {target_dir} ...")
            _download_file(dl_url, zip_path, tok, use_api_asset=bool(tok))
            n_files = _safe_extract(zip_path, target_dir)
            print(f"  Extracted {n_files} files -> {target_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and extract v1.0-artifacts from GitHub Release.")
    parser.add_argument("--repo", default=DEFAULT_REPO, help="GitHub repo owner/name")
    parser.add_argument("--tag", default=DEFAULT_TAG, help="Release tag name")
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help="Target repository root directory")
    args = parser.parse_args()
    download_artifacts(repo=args.repo, tag=args.tag, root_dir=args.root)


if __name__ == "__main__":
    main()
