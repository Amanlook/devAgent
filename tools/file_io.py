"""
DevAgent — File I/O Tools
"""

from __future__ import annotations

import os

from core.tool_registry import tool


@tool
def read_file(path: str) -> str:
    """Read the contents of a file at the given path and return its text."""
    abs_path = os.path.abspath(path)
    with open(abs_path, encoding="utf-8") as f:
        return f.read()


@tool
def write_file(path: str, content: str) -> str:
    """Write content to a file at the given path. Creates parent directories
    if they do not exist. Returns a confirmation message."""
    abs_path = os.path.abspath(path)
    os.makedirs(os.path.dirname(abs_path), exist_ok=True)
    with open(abs_path, "w", encoding="utf-8") as f:
        f.write(content)
    return f"✅ Successfully wrote {len(content)} chars to {abs_path}"


@tool
def list_directory(path: str) -> str:
    """List all files and directories inside the given path.
    Returns a newline-separated listing with type indicators."""
    abs_path = os.path.abspath(path)
    entries = sorted(os.listdir(abs_path))
    lines: list[str] = []
    for entry in entries:
        full = os.path.join(abs_path, entry)
        kind = "📁" if os.path.isdir(full) else "📄"
        lines.append(f"{kind} {entry}")
    return "\n".join(lines) if lines else "(empty directory)"
