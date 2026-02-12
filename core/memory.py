"""
DevAgent — Session Memory
===========================

Persists conversation history and learned facts to a `.devagent/` directory
inside the project so the agent can **remember across sessions**.

Usage
-----
    from core.memory import SessionMemory

    memory = SessionMemory(project_root=".")
    memory.save_message({"role": "user", "content": "hello"})
    memory.learn("test_framework", "pytest")

    # On next startup:
    memory = SessionMemory(project_root=".")
    print(memory.recall())          # summary of past sessions
    print(memory.facts)             # {"test_framework": "pytest"}
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class SessionMemory:
    """Manages persistent memory across agent sessions.

    Storage layout::

        .devagent/
        ├── memory.json          # Learned facts about the project
        └── sessions/
            ├── 2024-01-15_14-30-00.jsonl   # session transcripts
            └── 2024-01-16_09-00-00.jsonl
    """

    def __init__(self, project_root: str = ".") -> None:
        self._root = Path(project_root).resolve()
        self._devagent_dir = self._root / ".devagent"
        self._sessions_dir = self._devagent_dir / "sessions"
        self._memory_file = self._devagent_dir / "memory.json"

        # Ensure directories exist
        self._sessions_dir.mkdir(parents=True, exist_ok=True)

        # Start a new session file
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H-%M-%S")
        self._session_file = self._sessions_dir / f"{ts}.jsonl"
        self._session_start = time.time()

        # Load facts
        self.facts: dict[str, str] = self._load_facts()

    # ── Message logging ──────────────────────────────────────────────

    def save_message(self, message: dict[str, Any]) -> None:
        """Append a message to the current session transcript."""
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            **message,
        }
        with open(self._session_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, default=str) + "\n")

    def save_session_summary(self, task: str, result: str) -> None:
        """Write a summary entry at the end of the session."""
        summary = {
            "type": "session_summary",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "task": task,
            "result": result[:500],
            "duration_seconds": round(time.time() - self._session_start, 1),
        }
        with open(self._session_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(summary) + "\n")

    # ── Fact learning ────────────────────────────────────────────────

    def learn(self, key: str, value: str) -> None:
        """Store a project-level fact (e.g., 'test_framework' → 'pytest')."""
        self.facts[key] = value
        self._save_facts()

    def forget(self, key: str) -> None:
        """Remove a learned fact."""
        self.facts.pop(key, None)
        self._save_facts()

    # ── Recall ───────────────────────────────────────────────────────

    def recall(self, max_sessions: int = 5) -> str:
        """Return a formatted summary of recent sessions and learned facts.

        This is designed to be injected into the system prompt so the agent
        has memory of what happened before.
        """
        sections: list[str] = []

        # Facts
        if self.facts:
            sections.append("## Learned Project Facts")
            for k, v in self.facts.items():
                sections.append(f"- **{k}:** {v}")
            sections.append("")

        # Recent session summaries
        session_files = sorted(self._sessions_dir.glob("*.jsonl"), reverse=True)
        # Skip the current session (first in reverse sorted list)
        past_sessions = session_files[1: max_sessions + 1]

        if past_sessions:
            sections.append("## Recent Sessions")
            for sf in past_sessions:
                summaries = self._read_session_summaries(sf)
                if summaries:
                    session_date = sf.stem.replace("_", " ", 1).replace("-", ":", 2)
                    for summary in summaries:
                        task = summary.get("task", "unknown")
                        result_preview = summary.get("result", "")[:150]
                        duration = summary.get("duration_seconds", "?")
                        sections.append(
                            f"- **{session_date}** — *{task}* "
                            f"({duration}s): {result_preview}"
                        )

        if not sections:
            return ""

        return "\n".join(["## Agent Memory (from past sessions)", ""] + sections)

    def get_past_messages(self, max_sessions: int = 3, max_messages: int = 20) -> list[dict[str, Any]]:
        """Return recent messages from past sessions for context."""
        session_files = sorted(self._sessions_dir.glob("*.jsonl"), reverse=True)
        past_sessions = session_files[1: max_sessions + 1]

        messages: list[dict[str, Any]] = []
        for sf in past_sessions:
            try:
                with open(sf, encoding="utf-8") as f:
                    for line in f:
                        entry = json.loads(line.strip())
                        if entry.get("role") in ("user", "assistant"):
                            messages.append({
                                "role": entry["role"],
                                "content": entry.get("content", ""),
                            })
            except (json.JSONDecodeError, KeyError):
                continue

        return messages[-max_messages:]

    # ── Internals ────────────────────────────────────────────────────

    def _load_facts(self) -> dict[str, str]:
        if self._memory_file.exists():
            try:
                return json.loads(self._memory_file.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                pass
        return {}

    def _save_facts(self) -> None:
        self._memory_file.write_text(
            json.dumps(self.facts, indent=2),
            encoding="utf-8",
        )

    @staticmethod
    def _read_session_summaries(session_file: Path) -> list[dict[str, Any]]:
        summaries: list[dict[str, Any]] = []
        try:
            with open(session_file, encoding="utf-8") as f:
                for line in f:
                    entry = json.loads(line.strip())
                    if entry.get("type") == "session_summary":
                        summaries.append(entry)
        except (json.JSONDecodeError, OSError):
            pass
        return summaries
