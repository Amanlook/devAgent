"""
DevAgent — Event Hooks / Middleware
====================================

A lightweight lifecycle-hook system that lets users tap into every stage
of the agent loop: before/after LLM calls, before/after tool execution.

Usage
-----
    from core.hooks import hook, hooks

    @hook("before_tool")
    def log_tool(tool_name: str, arguments: dict):
        print(f"About to run: {tool_name}")

    @hook("after_tool")
    def check_result(tool_name: str, result):
        if not result.success:
            print(f"⚠️  {tool_name} failed: {result.error}")

    # Or register programmatically:
    hooks.on("before_llm", my_callback)
"""

from __future__ import annotations

from typing import Any, Callable

from rich.console import Console

console = Console()

# Supported hook events
HOOK_EVENTS = (
    "before_llm",      # (messages, tools) → called before each LLM call
    "after_llm",       # (response) → called after LLM responds
    "before_tool",     # (tool_name, arguments) → before executing a tool
    "after_tool",      # (tool_name, result) → after tool execution
    "on_plan_created", # (plan) → when a plan is generated
    "on_step_done",    # (step) → when a plan step completes
    "on_error",        # (error) → when any error occurs
)


class HookRegistry:
    """Central registry for lifecycle hooks.

    Hooks are simple callables registered against event names. Multiple
    hooks can be registered for the same event — they run in registration
    order.
    """

    def __init__(self) -> None:
        self._hooks: dict[str, list[Callable[..., Any]]] = {
            event: [] for event in HOOK_EVENTS
        }

    def on(self, event: str, callback: Callable[..., Any]) -> None:
        """Register a callback for the given event."""
        if event not in self._hooks:
            raise ValueError(
                f"Unknown hook event '{event}'. "
                f"Available: {', '.join(HOOK_EVENTS)}"
            )
        self._hooks[event].append(callback)

    def off(self, event: str, callback: Callable[..., Any]) -> None:
        """Unregister a callback."""
        if event in self._hooks:
            self._hooks[event] = [
                cb for cb in self._hooks[event] if cb is not callback
            ]

    def emit(self, event: str, *args: Any, **kwargs: Any) -> None:
        """Fire all callbacks registered for *event*.

        Errors in hooks are caught and logged — they never crash the agent.
        """
        for callback in self._hooks.get(event, []):
            try:
                callback(*args, **kwargs)
            except Exception as exc:
                console.print(
                    f"[dim red]Hook error ({event} → {callback.__name__}): {exc}[/dim red]"
                )

    def list_hooks(self) -> dict[str, list[str]]:
        """Return a mapping of event → list of registered callback names."""
        return {
            event: [cb.__name__ for cb in cbs]
            for event, cbs in self._hooks.items()
            if cbs
        }

    def clear(self, event: str | None = None) -> None:
        """Remove all hooks, or all hooks for a specific event."""
        if event:
            self._hooks[event] = []
        else:
            for key in self._hooks:
                self._hooks[key] = []


# ── Module-level singleton & decorator ───────────────────────────────────

hooks = HookRegistry()
"""Global hook registry shared across the application."""


def hook(event: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Decorator that registers a function as a lifecycle hook.

    Example::

        @hook("before_tool")
        def my_hook(tool_name, arguments):
            ...
    """

    def _decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        hooks.on(event, func)
        return func

    return _decorator
