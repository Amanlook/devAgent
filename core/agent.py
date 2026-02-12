"""
DevAgent — Agent Loop (v2)
===========================

Implements the **Think → Act → Observe** agent loop with five
differentiating features:

1. 🧭 **Project Context Engine** — auto-scans project before reasoning
2. 📋 **Planning Phase** — generates a plan for user approval first
3. 🧠 **Session Memory** — remembers past sessions and learned facts
4. 🪝 **Event Hooks** — lifecycle middleware for extensibility
5. ✨ **Streaming TUI** — live spinners, progress bars, elapsed time
"""

from __future__ import annotations

import json
import time
from typing import Any

from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn
from rich.spinner import Spinner
from rich.table import Table
from rich.text import Text

from core.context import ProjectContext
from core.hooks import hooks
from core.llm_provider import LLMProvider, LLMResponse
from core.memory import SessionMemory
from core.planner import Plan, Planner
from core.prompts import SYSTEM_PROMPT
from core.tool_registry import ToolRegistry, ToolResult

console = Console()


class Agent:
    """Orchestrates the Think-Act-Observe loop with project awareness,
    planning, memory, hooks, and a rich streaming TUI.

    Parameters
    ----------
    llm : LLMProvider
        The language-model backend to use.
    registry : ToolRegistry
        Registry containing all available tools.
    max_iterations : int
        Safety limit to prevent infinite loops (default 15).
    system_prompt : str | None
        Override the default system prompt.
    human_in_the_loop : bool
        If True, pause before executing protected tools.
    enable_planning : bool
        If True, generate a plan before executing (default True).
    enable_memory : bool
        If True, persist sessions and recall past context (default True).
    project_root : str
        Root directory for project context scanning (default ".").
    """

    def __init__(
        self,
        llm: LLMProvider,
        registry: ToolRegistry,
        max_iterations: int = 15,
        system_prompt: str | None = None,
        human_in_the_loop: bool = False,
        auto_approve: bool = False,
        enable_planning: bool = True,
        enable_memory: bool = True,
        project_root: str = ".",
    ) -> None:
        self.llm = llm
        self.registry = registry
        self.max_iterations = max_iterations
        self.system_prompt = system_prompt or SYSTEM_PROMPT
        self.human_in_the_loop = human_in_the_loop
        self.auto_approve = auto_approve
        self.enable_planning = enable_planning
        self.enable_memory = enable_memory
        self.messages: list[dict[str, Any]] = []
        self.plan: Plan | None = None
        self._start_time: float = 0.0

        # Initialise sub-systems
        self.context = ProjectContext(project_root)
        self.memory = SessionMemory(project_root) if enable_memory else None
        self.planner = Planner(llm) if enable_planning else None

    # ── Public entry point ───────────────────────────────────────────

    def run(self, task: str) -> str:
        """Execute the agent loop for the given *task*."""
        self._start_time = time.time()

        # ── Header ───────────────────────────────────────────────────
        console.print()
        self._show_status_bar()
        console.print(
            Panel(
                Text(task, style="bold white"),
                title="[bold cyan]📋 Task[/bold cyan]",
                border_style="cyan",
                padding=(1, 2),
            )
        )

        # ── 🧭 Project Context ───────────────────────────────────────
        console.print(
            Panel(
                self.context.summary(),
                title="[bold green]🧭 Project Context[/bold green]",
                border_style="green",
            )
        )

        # ── 📋 Planning Phase ────────────────────────────────────────
        if self.planner:
            plan = self.planner.create_plan(
                task,
                project_context=self.context.as_prompt(),
            )
            if self.auto_approve:
                console.print("[bold green]✅ Plan auto-approved (--auto-approve)[/bold green]")
                plan.display()
                if plan.current_step:
                    plan.current_step.mark_active()
                approved = True
            else:
                approved = self.planner.confirm_plan(plan)
            if not approved:
                return "❌ Plan rejected by user."
            self.plan = plan
            hooks.emit("on_plan_created", plan)

        # ── Build system prompt with all context ─────────────────────
        full_prompt = self._build_full_prompt(task)

        self.messages = [
            {"role": "system", "content": full_prompt},
            {"role": "user", "content": task},
        ]

        # Save initial messages to memory
        if self.memory:
            self.memory.save_message({"role": "user", "content": task})

        tools_schema = self.registry.get_tools_schema()

        for iteration in range(1, self.max_iterations + 1):
            console.print()
            self._show_iteration_header(iteration)

            # ── THINK ────────────────────────────────────────────────
            hooks.emit("before_llm", self.messages, tools_schema)

            response = self._think_with_spinner(tools_schema)

            hooks.emit("after_llm", response)

            # If the LLM returned plain text with no tool calls → done
            if not response.tool_calls:
                final_text = response.content or "(no response)"
                self._finish(task, final_text)
                return final_text

            # Show reasoning
            if response.content:
                console.print(
                    Panel(
                        Markdown(response.content),
                        title="[bold magenta]💭 Reasoning[/bold magenta]",
                        border_style="magenta",
                    )
                )

            # Append assistant message to history
            self.messages.append(
                {
                    "role": "assistant",
                    "content": response.content or "",
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.tool_name,
                                "arguments": json.dumps(tc.arguments),
                            },
                        }
                        for tc in response.tool_calls
                    ],
                }
            )

            # ── ACT & OBSERVE ────────────────────────────────────────
            for tc in response.tool_calls:
                console.print(
                    Panel(
                        f"[bold green]{tc.tool_name}[/bold green]"
                        f"({json.dumps(tc.arguments, indent=2)})",
                        title="[bold green]🔧 Act[/bold green]",
                        border_style="green",
                    )
                )

                # Human-in-the-loop gate
                if self.human_in_the_loop:
                    tool_def = self.registry.get(tc.tool_name)
                    if tool_def and tool_def.requires_confirmation:
                        if self.auto_approve:
                            console.print(
                                "[bold green]🛡  Auto-approved (--auto-approve)[/bold green]"
                            )
                            answer = "y"
                        else:
                            console.print(
                                Panel(
                                    f"[bold yellow]⚠️  The agent wants to run a "
                                    f"protected tool:[/bold yellow]\n\n"
                                    f"  [bold]{tc.tool_name}[/bold]"
                                    f"({json.dumps(tc.arguments)})",
                                    title="[bold yellow]🛡  Confirmation Required[/bold yellow]",
                                    border_style="yellow",
                                )
                            )
                            answer = input("Allow? [y/N] ").strip().lower()
                        if answer not in ("y", "yes"):
                            result = ToolResult(
                                tool_name=tc.tool_name,
                                success=False,
                                error="User denied execution of this tool.",
                            )
                            console.print(
                                "[dim]  ↳ Skipped (user denied).[/dim]"
                            )
                            self.messages.append(
                                {
                                    "role": "tool",
                                    "tool_call_id": tc.id,
                                    "content": f"ERROR: {result.error}",
                                }
                            )
                            continue

                # ── Execute with hooks ────────────────────────────────
                hooks.emit("before_tool", tc.tool_name, tc.arguments)

                result: ToolResult = self.registry.execute(
                    tc.tool_name, tc.arguments
                )

                hooks.emit("after_tool", tc.tool_name, result)

                # Display result
                display_output = result.output
                if len(display_output) > 2000:
                    display_output = display_output[:2000] + "\n…(truncated)"

                if result.success:
                    console.print(
                        Panel(
                            display_output or "[dim](empty output)[/dim]",
                            title="[bold blue]👁  Observe[/bold blue]",
                            border_style="blue",
                        )
                    )
                else:
                    console.print(
                        Panel(
                            f"[bold red]Error:[/bold red] {result.error}",
                            title="[bold red]❌ Observe (failure)[/bold red]",
                            border_style="red",
                        )
                    )
                    hooks.emit("on_error", result.error)

                # Append tool result to conversation history
                self.messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": result.output if result.success else f"ERROR: {result.error}",
                    }
                )

                # Save to memory
                if self.memory:
                    self.memory.save_message({
                        "role": "tool",
                        "name": tc.tool_name,
                        "content": result.output[:300] if result.success else f"ERROR: {result.error}",
                    })

            # ── Advance plan step ────────────────────────────────────
            if self.plan and not self.plan.is_complete:
                next_step = self.plan.advance()
                if next_step:
                    next_step.mark_active()
                    hooks.emit("on_step_done", self.plan.steps[self.plan.progress[0] - 1])

                # Show plan progress
                self.plan.display()

        # Exceeded max iterations
        timeout_msg = (
            f"⚠️  Reached maximum iterations ({self.max_iterations}). "
            "Stopping the loop."
        )
        console.print(f"\n[bold red]{timeout_msg}[/bold red]")
        self._finish(task, timeout_msg)
        return timeout_msg

    # ── Helpers ──────────────────────────────────────────────────────

    def _build_full_prompt(self, task: str) -> str:
        """Compose the system prompt from all context sources."""
        parts = [self.system_prompt]

        # Project context
        parts.append("\n" + self.context.as_prompt())

        # Memory recall
        if self.memory:
            recall = self.memory.recall()
            if recall:
                parts.append("\n" + recall)

        # Plan context
        if self.plan:
            parts.append("\n" + self.plan.as_prompt())

        return "\n".join(parts)

    def _think_with_spinner(self, tools_schema: list[dict[str, Any]]) -> LLMResponse:
        """Call the LLM with a live spinner animation."""
        with Live(
            Panel(
                Spinner("dots", text=" Thinking…", style="magenta"),
                title="[bold magenta]🧠 Think[/bold magenta]",
                border_style="magenta",
            ),
            console=console,
            refresh_per_second=10,
            transient=True,
        ):
            response = self.llm.chat(
                messages=self.messages,
                tools=tools_schema if tools_schema else None,
            )
        return response

    def _show_iteration_header(self, iteration: int) -> None:
        """Show the iteration header with progress and elapsed time."""
        elapsed = time.time() - self._start_time
        elapsed_str = f"{elapsed:.0f}s"

        plan_info = ""
        if self.plan:
            done, total = self.plan.progress
            plan_info = f"  │  📋 Step {done + 1}/{total}"

        console.rule(
            f"[bold yellow]⚡ Iteration {iteration}/{self.max_iterations}"
            f"{plan_info}  │  ⏱  {elapsed_str}[/bold yellow]"
        )

    def _show_status_bar(self) -> None:
        """Show a status bar with provider and model info."""
        table = Table(show_header=False, show_edge=False, box=None, padding=(0, 2))
        table.add_column(style="bold cyan")
        table.add_column(style="dim")
        table.add_row(
            f"🤖 DevAgent",
            f"Provider: {self.llm.name}  │  "
            f"Tools: {len(self.registry.list_tools())}  │  "
            f"Planning: {'ON' if self.enable_planning else 'OFF'}  │  "
            f"Memory: {'ON' if self.enable_memory else 'OFF'}  │  "
            f"Safety: {'ON' if self.human_in_the_loop else 'OFF'}",
        )
        console.print(Panel(table, border_style="dim cyan"))

    def _finish(self, task: str, result_text: str) -> None:
        """Handle final output — display, save to memory, mark plan done."""
        console.print()
        elapsed = time.time() - self._start_time

        console.print(
            Panel(
                Markdown(result_text),
                title="[bold cyan]✅ Final Answer[/bold cyan]",
                subtitle=f"[dim]Completed in {elapsed:.1f}s[/dim]",
                border_style="cyan",
                padding=(1, 2),
            )
        )

        # Mark remaining plan steps as done
        if self.plan:
            while not self.plan.is_complete:
                self.plan.advance()
            self.plan.display()

        # Persist to memory
        if self.memory:
            self.memory.save_message({"role": "assistant", "content": result_text[:500]})
            self.memory.save_session_summary(task, result_text)

            # Auto-learn from context
            if self.context.info.test_framework:
                self.memory.learn("test_framework", self.context.info.test_framework)
            if self.context.info.language != "Unknown":
                self.memory.learn("language", self.context.info.language)
            if self.context.info.framework:
                self.memory.learn("framework", self.context.info.framework)
