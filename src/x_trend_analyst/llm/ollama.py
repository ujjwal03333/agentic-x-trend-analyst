"""Optional adapter for a local Ollama server. Off unless LLM_PROVIDER=ollama."""

from __future__ import annotations

import json
import os
import urllib.request
from collections.abc import Callable
from typing import Any

Post = Callable[[str, dict[str, Any]], dict[str, Any]]


def _http_post(url: str, body: dict[str, Any]) -> dict[str, Any]:
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=300) as response:
        payload: dict[str, Any] = json.load(response)
    return payload


class OllamaLLM:
    is_mock = False

    def __init__(self, post: Post = _http_post) -> None:
        self._host = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
        self._model = os.environ.get("OLLAMA_MODEL", "llama3.1")
        self._post = post
        self.name = f"ollama:{self._model}"

    def complete(self, system: str, prompt: str) -> str:
        body = {
            "model": self._model,
            "stream": False,
            "options": {"temperature": 0},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
        }
        payload = self._post(f"{self._host}/api/chat", body)
        return str(payload["message"]["content"]).strip()
