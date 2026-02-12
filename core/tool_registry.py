"""
DevAgent — Tool Registry
=========================

Provides a `@tool` decorator and a singleton `ToolRegistry` so any Python
function can be exposed as an AI-callable tool with zero boilerplate.

Usage
-----
    from core.tool_registry import tool, registry

    @tool
    def greet(name: str) -> str:
        \"\"\"Say hello to someone.\"\"\"
        return f"Hello, {name}!"

    # The function is now registered in `registry` and can be listed / invoked
    # by the Agent loop.
"""

from __future__ import annotations

import inspect
import json
from typing import Any, Callable, get_type_hints

from pydantic import BaseModel, Field


# ── Pydantic models ──────────────────────────────────────────────────────

class ToolDefinition(BaseModel):
    """Schema that fully describes a registered tool."""

    name: str = Field(..., description="Unique tool name (function name).")
    description: str = Field(..., description="What the tool does (from docstring).")
    parameters: dict[str, Any] = Field(
        default_factory=dict,
        description="JSON-Schema style description of expected arguments.",
    )
    function: Callable[..., Any] = Field(
        ..., description="The actual callable to invoke.", exclude=True
    )
    requires_confirmation: bool = Field(
        default=False,
        description="If True, the agent should ask the user before executing.",
    )

    class Config:
        arbitrary_types_allowed = True


class ToolResult(BaseModel):
    """Standardised wrapper returned after executing a tool."""

    tool_name: str
    success: bool
    output: str = ""
    error: str | None = None


# ── Python-type → JSON-Schema mapping ───────────────────────────────────

_TYPE_MAP: dict[type, str] = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    list: "array",
    dict: "object",
}


def _python_type_to_json_schema(py_type: type) -> str:
    """Convert a basic Python type annotation to a JSON-Schema type string."""
    return _TYPE_MAP.get(py_type, "string")


# ── Tool Registry ───────────────────────────────────────────────────────

class ToolRegistry:
    """Central store for all registered tools.

    Acts as a singleton-like object — import `registry` from this module to
    share a single instance across the entire application.
    """

    def __init__(self) -> None:
        self._tools: dict[str, ToolDefinition] = {}

    # ── public API ───────────────────────────────────────────────────

    def register(
        self,
        func: Callable[..., Any],
        *,
        requires_confirmation: bool = False,
    ) -> Callable[..., Any]:
        """Register a callable as a tool.  Introspects its signature and
        docstring to build the JSON Schema automatically."""

        name = func.__name__
        description = (inspect.getdoc(func) or "").strip() or f"Tool: {name}"
        parameters = self._build_parameters_schema(func)

        self._tools[name] = ToolDefinition(
            name=name,
            description=description,
            parameters=parameters,
            function=func,
            requires_confirmation=requires_confirmation,
        )
        return func  # keep the original function usable as-is

    def get(self, name: str) -> ToolDefinition | None:
        """Look up a tool by name."""
        return self._tools.get(name)

    def list_tools(self) -> list[str]:
        """Return the names of all registered tools."""
        return list(self._tools.keys())

    def get_tools_schema(self) -> list[dict[str, Any]]:
        """Return a list of JSON-Schema dicts suitable for LLM function calling."""
        schemas: list[dict[str, Any]] = []
        for td in self._tools.values():
            schemas.append(
                {
                    "type": "function",
                    "function": {
                        "name": td.name,
                        "description": td.description,
                        "parameters": td.parameters,
                    },
                }
            )
        return schemas

    def execute(self, tool_name: str, arguments: dict[str, Any]) -> ToolResult:
        """Execute a registered tool by name with the given arguments."""
        td = self.get(tool_name)
        if td is None:
            return ToolResult(
                tool_name=tool_name,
                success=False,
                error=f"Tool '{tool_name}' is not registered.",
            )

        try:
            result = td.function(**arguments)
            return ToolResult(
                tool_name=tool_name,
                success=True,
                output=str(result),
            )
        except Exception as exc:
            return ToolResult(
                tool_name=tool_name,
                success=False,
                output="",
                error=f"{type(exc).__name__}: {exc}",
            )

    # ── internals ────────────────────────────────────────────────────

    @staticmethod
    def _build_parameters_schema(func: Callable[..., Any]) -> dict[str, Any]:
        """Build a JSON-Schema `parameters` object from function signature."""
        sig = inspect.signature(func)
        hints = get_type_hints(func)

        properties: dict[str, Any] = {}
        required: list[str] = []

        for param_name, param in sig.parameters.items():
            if param_name in ("self", "cls"):
                continue

            py_type = hints.get(param_name, str)
            json_type = _python_type_to_json_schema(py_type)

            properties[param_name] = {"type": json_type, "description": param_name}

            if param.default is inspect.Parameter.empty:
                required.append(param_name)

        schema: dict[str, Any] = {
            "type": "object",
            "properties": properties,
        }
        if required:
            schema["required"] = required

        return schema


# ── Module-level singleton & decorator ───────────────────────────────────

registry = ToolRegistry()
"""Global tool registry instance shared across the application."""


def tool(
    func: Callable[..., Any] | None = None,
    *,
    requires_confirmation: bool = False,
) -> Callable[..., Any]:
    """Decorator that registers a function as an AI-callable tool.

    Can be used with or without arguments::

        @tool
        def safe_tool(query: str) -> str: ...

        @tool(requires_confirmation=True)
        def dangerous_tool(cmd: str) -> str: ...
    """

    def _decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        registry.register(fn, requires_confirmation=requires_confirmation)
        return fn

    if func is not None:
        # Called as @tool without parentheses
        return _decorator(func)

    # Called as @tool(...) with arguments
    return _decorator
