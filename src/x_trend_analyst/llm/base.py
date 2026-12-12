"""The one interface the pipeline depends on."""

from __future__ import annotations

from typing import Protocol


class LLMConfigError(RuntimeError):
    """A real LLM provider was requested but is not configured."""


class LLMClient(Protocol):
    """Anything that can turn (system prompt, user prompt) into text."""

    name: str  # e.g. "mock", "openai:gpt-4o-mini", "ollama:llama3.1"
    is_mock: bool

    def complete(self, system: str, prompt: str) -> str: ...
