"""Safe GitHub synchronization helper for Google Colab notebooks.

Ensures that ONLY code, notebooks, docs, lightweight metrics JSON, and figures are pushed,
while datasets (`data/`) and model weights (`checkpoints/`) remain strictly excluded via `.gitignore`.
Tokens are read from Colab Secrets (`GITHUB_TOKEN`) or interactive getpass — never stored in git config.
"""

from __future__ import annotations

import argparse
import getpass
import os
import subprocess
from pathlib import Path

from src.utils.paths import REPO_ROOT

DEFAULT_REPO_URL = "https://github.com/primeszml/DL_group_homework.git"
FORBIDDEN_PREFIXES = ("data/", "checkpoints/")
ALLOWED_PLACEHOLDERS = {"data/README.md", "checkpoints/README.md"}


def _run(cmd: list[str], cwd: Path = REPO_ROOT, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=str(cwd), text=True, capture_output=True, check=check)


def _get_token() -> str:
    token = os.environ.get("GITHUB_TOKEN", "").strip()
    if token:
        return token
    try:
        from google.colab import userdata  # type: ignore

        secret = userdata.get("GITHUB_TOKEN")
        if secret:
            return secret.strip()
    except Exception:
        pass
    return getpass.getpass("请输入 GitHub Personal Access Token (不会保存到代码或磁盘): ").strip()


def sync_to_github(
    commit_message: str,
    branch: str = "main",
    git_name: str | None = None,
    git_email: str | None = None,
    dry_run: bool = False,
) -> None:
    if git_name:
        _run(["git", "config", "user.name", git_name])
    if git_email:
        _run(["git", "config", "user.email", git_email])

    # Stage tracked & allowed new files respecting .gitignore
    _run(["git", "add", "-A"])

    staged = _run(["git", "diff", "--cached", "--name-only"]).stdout.splitlines()
    # Double-guard: verify no dataset or checkpoint ever sneaks into the staging index.
    violations = [
        p
        for p in staged
        if p.startswith(FORBIDDEN_PREFIXES) and p not in ALLOWED_PLACEHOLDERS
    ]
    if violations:
        _run(["git", "reset", "HEAD", "--"] + violations, check=False)
        raise RuntimeError(
            f"Safety guard blocked staging forbidden data/checkpoint files: {violations}"
        )

    status_out = _run(["git", "status", "--short"]).stdout.strip()
    print("=== 待同步变更文件（已自动忽略 data/ 与 checkpoints/）===")
    print(status_out if status_out else "(无新增变更)")

    if not staged:
        print("没有需要提交的新变更，跳过 commit/push。")
        return

    if dry_run:
        print("[dry-run] 已跳过 commit 与 push。")
        return

    _run(["git", "commit", "-m", commit_message])
    print(f"Committed: {commit_message}")

    token = _get_token()
    if not token:
        raise ValueError("未提供 GITHUB_TOKEN，取消推送。本地 commit 已保留。")

    auth_url = DEFAULT_REPO_URL.replace("https://", f"https://{token}@")
    try:
        pull_res = _run(["git", "pull", "--rebase", auth_url, branch], check=False)
        if pull_res.returncode != 0 and "couldn't find remote ref" not in pull_res.stderr:
            print("Pull notice:", pull_res.stderr.strip())
        push_res = _run(["git", "push", auth_url, f"HEAD:{branch}"], check=False)
        if push_res.returncode != 0:
            # Redact token before printing any error message.
            err = push_res.stderr.replace(token, "***")
            raise RuntimeError(f"git push 失败：{err}")
        print(f"已成功同步至 GitHub ({DEFAULT_REPO_URL} @ {branch})！")
    finally:
        # Ensure clean remote URL without embedded token.
        _run(["git", "remote", "set-url", "origin", DEFAULT_REPO_URL], check=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Safely sync non-data/non-checkpoint changes to GitHub.")
    parser.add_argument("-m", "--message", type=str, required=True, help="Git commit message")
    parser.add_argument("--branch", type=str, default="main", help="Target branch (default: main)")
    parser.add_argument("--name", type=str, default=None, help="Optional git user.name")
    parser.add_argument("--email", type=str, default=None, help="Optional git user.email")
    parser.add_argument("--dry-run", action="store_true", help="Inspect staged files without committing/pushing")
    args = parser.parse_args()

    sync_to_github(
        commit_message=args.message,
        branch=args.branch,
        git_name=args.name,
        git_email=args.email,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
