from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Sequence


class GitOps:
    def __init__(self, repo_root: Path, enabled: bool = True):
        self.repo_root = repo_root
        self.enabled = enabled
        self.available = enabled and self._ensure_git_ready()

    def _run(self, args: Sequence[str], check: bool = True) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["git", *args],
            cwd=self.repo_root,
            check=check,
            capture_output=True,
            text=True,
        )

    def _ensure_git_ready(self) -> bool:
        try:
            self._run(["--version"])
        except Exception:
            return False

        try:
            self._run(["rev-parse", "--is-inside-work-tree"])
            self._ensure_identity()
            return True
        except subprocess.CalledProcessError:
            try:
                self._run(["init"])
                self._ensure_identity()
                return True
            except Exception:
                return False

    def _ensure_identity(self) -> None:
        email = self._run(["config", "--get", "user.email"], check=False)
        if not (email.stdout or "").strip():
            self._run(["config", "user.email", "autoeval@local"], check=False)

        name = self._run(["config", "--get", "user.name"], check=False)
        if not (name.stdout or "").strip():
            self._run(["config", "user.name", "AutoEval Bot"], check=False)

    def checkout_branch(self, branch_name: str) -> bool:
        if not self.available:
            return False
        try:
            self._run(["checkout", "-B", branch_name])
            return True
        except subprocess.CalledProcessError:
            return False

    def short_sha(self) -> str:
        if not self.available:
            return "nogit"
        try:
            cp = self._run(["rev-parse", "--short", "HEAD"], check=False)
            text = (cp.stdout or "").strip()
            return text if text else "nogit"
        except Exception:
            return "nogit"

    def commit(self, paths: Sequence[str], message: str) -> str | None:
        if not self.available:
            return None

        add_args = ["add", *paths]
        self._run(add_args)

        cp = self._run(["status", "--porcelain"], check=False)
        if not (cp.stdout or "").strip():
            return None

        commit = self._run(["commit", "-m", message], check=False)
        if commit.returncode != 0:
            return None
        return self.short_sha()
