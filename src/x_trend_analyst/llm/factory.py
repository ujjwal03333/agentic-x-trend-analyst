"""Choose the provider. Mock unless the user explicitly configures a real one."""

from __future__ import annotations

import os

from x_trend_analyst.llm.base import LLMClient, LLMConfigError
from x_trend_analyst.llm.mock import MockLLM

PROVIDERS = ("mock", "openai", "ollama")


def get_llm(provider: str | None = None) -> LLMClient:
    """Return the LLM client for 'provider' (or LLM_PROVIDER, default 'mock')."""
    choice = (provider or os.environ.get("LLM_PROVIDER") or "mock").lower()
    if choice == "mock":
        return MockLLM()
    if choice == "openai":
        from x_trend_analyst.llm.openai_compat import OpenAICompatLLM

        return OpenAICompatLLM()
    if choice == "ollama":
        from x_trend_analyst.llm.ollama import OllamaLLM

        return OllamaLLM()
    raise LLMConfigError(f"unknown LLM provider {choice!r}; choose one of {PROVIDERS}")
