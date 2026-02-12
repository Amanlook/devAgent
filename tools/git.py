"""
DevAgent — Git Tools
"""

from __future__ import annotations

import subprocess

from core.tool_registry import tool


def _git(args: str) -> str:
    """Run a git command and return its output."""
    result = subprocess.run(
        f"git {args}",
        shell=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    output = result.stdout.strip()
    if result.returncode != 0:
        error = result.stderr.strip()
        return f"[git error] {error}" if error else f"[git exit code {result.returncode}]"
    return output or "(no output)"


@tool
def git_status() -> str:
    """Show the current git status (staged, unstaged, untracked files)."""
    return _git("status --short")


@tool
def git_diff(file_path: str) -> str:
    """Show the git diff for a specific file, or for the entire repo if
    file_path is empty."""
    cmd = f"diff -- {file_path}" if file_path else "diff"
    return _git(cmd)


@tool
def git_commit(message: str) -> str:
    """Stage all changes and create a git commit with the given message."""
    _git("add -A")
    return _git(f'commit -m "{message}"')
