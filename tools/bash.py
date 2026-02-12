"""
DevAgent — Bash Execution Tool
"""

from __future__ import annotations

import subprocess

from core.tool_registry import tool


@tool(requires_confirmation=True)
def run_command(command: str) -> str:
    """Run a shell command and return combined stdout and stderr.
    The command is executed via the system shell (/bin/sh)."""
    result = subprocess.run(
        command,
        shell=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    output_parts: list[str] = []
    if result.stdout:
        output_parts.append(result.stdout)
    if result.stderr:
        output_parts.append(f"[stderr]\n{result.stderr}")
    output_parts.append(f"[exit code: {result.returncode}]")
    return "\n".join(output_parts)
