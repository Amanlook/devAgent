"""
DevAgent — LLM Provider Abstraction
=====================================

Defines an abstract ``LLMProvider`` base class and concrete implementations
for **OpenAI**, **Anthropic**, and **Ollama** so the agent loop is completely
LLM-agnostic.

Usage
-----
    from core.llm_provider import get_provider
    llm = get_provider("openai")
    response = llm.chat(messages=[...], tools=[...])
"""

from __future__ import annotations

import json
import os
from abc import ABC, abstractmethod
from typing import Any

import httpx
from pydantic import BaseModel, Field


# ── Response models ──────────────────────────────────────────────────────

class ToolCall(BaseModel):
    """A single tool invocation requested by the LLM."""

    id: str = Field(default="", description="Provider-assigned tool call ID (needed for round-tripping).")
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class LLMResponse(BaseModel):
    """Unified response wrapper returned by every provider."""

    content: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)


# ── Abstract base ───────────────────────────────────────────────────────

class LLMProvider(ABC):
    """Abstract interface that every LLM backend must implement."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable provider name (e.g. 'openai')."""

    @abstractmethod
    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        """Send a conversation to the LLM and return a unified response."""


# ── OpenAI ───────────────────────────────────────────────────────────────

class OpenAIProvider(LLMProvider):
    """OpenAI Chat Completions with function-calling support."""

    def __init__(self, api_key: str | None = None, model: str | None = None) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError("Install the `openai` package: pip install openai") from exc

        self._api_key = api_key or os.getenv("OPENAI_API_KEY", "")
        self._model = model or os.getenv("OPENAI_MODEL", "gpt-4o")
        self._base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
        self._client = OpenAI(api_key=self._api_key, base_url=self._base_url)

    @property
    def name(self) -> str:
        return "openai"

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        kwargs: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        response = self._client.chat.completions.create(**kwargs)
        choice = response.choices[0]
        message = choice.message

        parsed_calls: list[ToolCall] = []
        if message.tool_calls:
            for tc in message.tool_calls:
                parsed_calls.append(
                    ToolCall(
                        id=tc.id,
                        tool_name=tc.function.name,
                        arguments=json.loads(tc.function.arguments),
                    )
                )

        return LLMResponse(
            content=message.content,
            tool_calls=parsed_calls,
        )


# ── Anthropic ────────────────────────────────────────────────────────────

class AnthropicProvider(LLMProvider):
    """Anthropic Messages API with tool-use support."""

    def __init__(self, api_key: str | None = None, model: str | None = None) -> None:
        try:
            import anthropic
        except ImportError as exc:
            raise ImportError(
                "Install the `anthropic` package: pip install anthropic"
            ) from exc

        self._api_key = api_key or os.getenv("ANTHROPIC_API_KEY", "")
        self._model = model or os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-20250514")
        self._client = anthropic.Anthropic(api_key=self._api_key)

    @property
    def name(self) -> str:
        return "anthropic"

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        # ── Separate system message ────────────────────────────────
        system_text = ""
        api_messages: list[dict[str, Any]] = []
        for msg in messages:
            if msg.get("role") == "system":
                system_text = msg["content"]
            else:
                api_messages.append(msg)

        # ── Map our generic tool schema → Anthropic format ─────────
        anthropic_tools: list[dict[str, Any]] = []
        if tools:
            for t in tools:
                fn = t["function"]
                anthropic_tools.append(
                    {
                        "name": fn["name"],
                        "description": fn["description"],
                        "input_schema": fn["parameters"],
                    }
                )

        kwargs: dict[str, Any] = {
            "model": self._model,
            "max_tokens": 4096,
            "messages": api_messages,
        }
        if system_text:
            kwargs["system"] = system_text
        if anthropic_tools:
            kwargs["tools"] = anthropic_tools

        response = self._client.messages.create(**kwargs)

        # ── Parse response ─────────────────────────────────────────
        content_text: str | None = None
        parsed_calls: list[ToolCall] = []

        for block in response.content:
            if block.type == "text":
                content_text = block.text
            elif block.type == "tool_use":
                parsed_calls.append(
                    ToolCall(
                        tool_name=block.name,
                        arguments=block.input if isinstance(block.input, dict) else {},
                    )
                )

        return LLMResponse(content=content_text, tool_calls=parsed_calls)


# ── Ollama (local) ───────────────────────────────────────────────────────

class OllamaProvider(LLMProvider):
    """Ollama local REST API with optional tool-calling support."""

    def __init__(
        self, base_url: str | None = None, model: str | None = None
    ) -> None:
        self._base_url = (
            base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        ).rstrip("/")
        self._model = model or os.getenv("OLLAMA_MODEL", "llama3")

    @property
    def name(self) -> str:
        return "ollama"

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "stream": False,
        }
        if tools:
            payload["tools"] = tools

        resp = httpx.post(
            f"{self._base_url}/api/chat",
            json=payload,
            timeout=120.0,
        )
        resp.raise_for_status()
        data = resp.json()

        message = data.get("message", {})
        content = message.get("content")

        parsed_calls: list[ToolCall] = []
        for tc in message.get("tool_calls", []):
            fn = tc.get("function", {})
            parsed_calls.append(
                ToolCall(
                    tool_name=fn.get("name", ""),
                    arguments=fn.get("arguments", {}),
                )
            )

        return LLMResponse(content=content, tool_calls=parsed_calls)


# ── Factory ──────────────────────────────────────────────────────────────

_PROVIDERS: dict[str, type[LLMProvider]] = {
    "openai": OpenAIProvider,
    "anthropic": AnthropicProvider,
    "ollama": OllamaProvider,
}


def get_provider(name: str | None = None) -> LLMProvider:
    """Instantiate the requested (or env-configured) LLM provider.

    Parameters
    ----------
    name : str, optional
        One of ``"openai"``, ``"anthropic"``, or ``"ollama"``.
        Falls back to the ``LLM_PROVIDER`` env var, then to ``"openai"``.
    """
    provider_name = (name or os.getenv("LLM_PROVIDER", "openai")).lower().strip()
    cls = _PROVIDERS.get(provider_name)
    if cls is None:
        available = ", ".join(sorted(_PROVIDERS.keys()))
        raise ValueError(
            f"Unknown LLM provider '{provider_name}'. Available: {available}"
        )
    return cls()
