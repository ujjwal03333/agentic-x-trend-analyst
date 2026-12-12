"""Optional adapter for any OpenAI-compatible chat-completions endpoint.

Off unless LLM_PROVIDER=openai and OPENAI_API_KEY is set. Works with OpenAI and with servers that
copy its API (set OPENAI_BASE_URL). The HTTP call is injectable for tests.
"""

from __future__ import annotations

import json
import os
import urllib.request
from collections.abc import Callable
from typing import Any

from x_trend_analyst.llm.base import LLMConfigError

Post = Callable[[str, dict[str, str], dict[str, Any]], dict[str, Any]]


def _http_post(url: str, headers: dict[str, str], body: dict[str, Any]) -> dict[str, Any]:
    request = urllib.request.Request(
        url, data=json.dumps(body).encode(), headers=headers, method="POST"
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        payload: dict[str, Any] = json.load(response)
    return payload


class OpenAICompatLLM:
    is_mock = False

    def __init__(self, post: Post = _http_post) -> None:
        key = os.environ.get("OPENAI_API_KEY")
        if not key:
            raise LLMConfigError("LLM_PROVIDER=openai needs OPENAI_API_KEY (see .env.example)")
        self._key = key
        self._base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        self._model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
        self._post = post
        self.name = f"openai:{self._model}"

    def complete(self, system: str, prompt: str) -> str:
        body = {
            "model": self._model,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
        }
        headers = {"Authorization": f"Bearer {self._key}", "Content-Type": "application/json"}
        payload = self._post(f"{self._base}/chat/completions", headers, body)
        return str(payload["choices"][0]["message"]["content"]).strip()
