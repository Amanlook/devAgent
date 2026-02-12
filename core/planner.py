"""
DevAgent — Planning Phase
==========================

Before executing tasks, the agent first generates an explicit step-by-step
plan, presents it to the user for approval, and then tracks progress through
each step.

This is a **key differentiator** — no copilot shows you a plan before acting.

Usage
-----
    from core.planner import Planner

    planner = Planner(llm=provider)
    plan = planner.create_plan("Add user authentication", project_context="...")
    if planner.confirm_plan(plan):
        # proceed with execution
        ...
"""

from __future__ import annotations

import json
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from core.llm_provider import LLMProvider

console = Console()


PLANNING_PROMPT = """\
You are a senior software architect creating a step-by-step plan.

Given the user's task and the project context below, create a detailed,
numbered plan of **concrete steps** the agent should follow.

Rules:
1. Each step should be a single, actionable item.
2. Steps should be in logical order (read before write, create before use).
3. Include testing/verification as the final step(s).
4. Keep it concise — aim for 4-8 steps.
5. Return your plan as a JSON array of objects: [{{"step": 1, "action": "...", "tool": "..."}}]
   where "tool" is the most likely tool to use (or "reasoning" if no tool needed).
6. Return ONLY the JSON array, no extra text.

{project_context}
"""


class PlanStep:
    """A single step in the agent's plan."""

    def __init__(self, step: int, action: str, tool: str = "reasoning") -> None:
        self.step = step
        self.action = action
        self.tool = tool
        self.status: str = "pending"  # pending | active | done | skipped

    def mark_active(self) -> None:
        self.status = "active"

    def mark_done(self) -> None:
        self.status = "done"

    def mark_skipped(self) -> None:
        self.status = "skipped"

    @property
    def icon(self) -> str:
        return {
            "pending": "⬜",
            "active": "🔄",
            "done": "✅",
            "skipped": "⏭️",
        }.get(self.status, "⬜")


class Plan:
    """An ordered list of plan steps with display and tracking capabilities."""

    def __init__(self, task: str, steps: list[PlanStep]) -> None:
        self.task = task
        self.steps = steps

    @property
    def current_step(self) -> PlanStep | None:
        """Return the first pending step, or None if all done."""
        for step in self.steps:
            if step.status == "pending":
                return step
        return None

    @property
    def progress(self) -> tuple[int, int]:
        """Return (completed, total)."""
        done = sum(1 for s in self.steps if s.status in ("done", "skipped"))
        return done, len(self.steps)

    @property
    def is_complete(self) -> bool:
        return all(s.status in ("done", "skipped") for s in self.steps)

    def advance(self) -> PlanStep | None:
        """Mark the current step as done and return the next one."""
        current = self.current_step
        if current:
            current.mark_done()
        return self.current_step

    def as_prompt(self) -> str:
        """Return the plan formatted for injection into the agent prompt."""
        lines = [f"## Current Plan for: {self.task}\n"]
        for step in self.steps:
            status_label = step.status.upper()
            lines.append(f"  {step.icon} Step {step.step} [{status_label}]: {step.action}")
        done, total = self.progress
        lines.append(f"\nProgress: {done}/{total} steps complete.")
        if self.current_step:
            lines.append(f"▶ Currently working on: Step {self.current_step.step} — {self.current_step.action}")
        return "\n".join(lines)

    def display(self) -> None:
        """Pretty-print the plan using rich."""
        table = Table(
            title=f"📋 Plan: {self.task}",
            show_header=True,
            header_style="bold cyan",
            border_style="dim",
            title_style="bold white",
        )
        table.add_column("#", style="bold", width=4, justify="center")
        table.add_column("Status", width=6, justify="center")
        table.add_column("Action", style="white")
        table.add_column("Tool", style="dim cyan", width=16)

        for step in self.steps:
            status_style = {
                "pending": "dim",
                "active": "bold yellow",
                "done": "green",
                "skipped": "dim strikethrough",
            }.get(step.status, "dim")

            table.add_row(
                str(step.step),
                step.icon,
                Text(step.action, style=status_style),
                step.tool,
            )

        done, total = self.progress
        console.print(table)
        console.print(f"  [dim]Progress: {done}/{total}[/dim]\n")


class Planner:
    """Generates and manages execution plans via the LLM."""

    def __init__(self, llm: LLMProvider) -> None:
        self.llm = llm

    def create_plan(self, task: str, project_context: str = "") -> Plan:
        """Ask the LLM to create a plan for the given task."""

        context_section = ""
        if project_context:
            context_section = f"\n### Project Context\n{project_context}\n"

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": PLANNING_PROMPT.format(project_context=context_section)},
            {"role": "user", "content": f"Create a plan for: {task}"},
        ]

        console.print(
            Panel(
                "[dim italic]Generating plan…[/dim italic]",
                title="[bold cyan]📋 Planning Phase[/bold cyan]",
                border_style="cyan",
            )
        )

        response = self.llm.chat(messages=messages)
        raw_content = response.content or "[]"

        steps = self._parse_plan(raw_content)
        return Plan(task=task, steps=steps)

    def confirm_plan(self, plan: Plan) -> bool:
        """Display the plan and ask user for confirmation."""
        plan.display()

        console.print("[bold yellow]Proceed with this plan?[/bold yellow]")
        console.print("  [dim]y = yes  /  n = no  /  e = edit (regenerate)[/dim]")
        answer = input("> ").strip().lower()

        if answer in ("y", "yes", ""):
            # Mark first step as active
            if plan.current_step:
                plan.current_step.mark_active()
            return True
        elif answer in ("e", "edit"):
            console.print("[yellow]Regenerating plan…[/yellow]")
            return False  # Caller should regenerate
        else:
            console.print("[red]Plan rejected.[/red]")
            return False

    @staticmethod
    def _parse_plan(raw: str) -> list[PlanStep]:
        """Parse the LLM's JSON plan into PlanStep objects."""
        # Try to extract JSON from possible markdown wrapper
        cleaned = raw.strip()
        if "```" in cleaned:
            # Extract content between code fences
            parts = cleaned.split("```")
            for part in parts:
                stripped = part.strip()
                if stripped.startswith("json"):
                    stripped = stripped[4:].strip()
                if stripped.startswith("["):
                    cleaned = stripped
                    break

        try:
            data = json.loads(cleaned)
            if isinstance(data, list):
                return [
                    PlanStep(
                        step=item.get("step", i + 1),
                        action=item.get("action", "Unknown step"),
                        tool=item.get("tool", "reasoning"),
                    )
                    for i, item in enumerate(data)
                ]
        except json.JSONDecodeError:
            pass

        # Fallback: parse as numbered text lines
        steps: list[PlanStep] = []
        for i, line in enumerate(raw.strip().splitlines(), 1):
            line = line.strip().lstrip("0123456789.-) ")
            if line:
                steps.append(PlanStep(step=i, action=line))
        return steps or [PlanStep(step=1, action="Execute the task directly")]
