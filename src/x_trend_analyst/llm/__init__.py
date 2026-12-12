"""Pluggable LLM interface. The default provider is an offline deterministic mock."""

from x_trend_analyst.llm.base import LLMClient, LLMConfigError
from x_trend_analyst.llm.factory import get_llm

__all__ = ["LLMClient", "LLMConfigError", "get_llm"]
