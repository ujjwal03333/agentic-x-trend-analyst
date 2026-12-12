import json

import pytest

from x_trend_analyst.llm import LLMConfigError, get_llm
from x_trend_analyst.llm.mock import FACTS_MARKER, MockLLM
from x_trend_analyst.llm.ollama import OllamaLLM
from x_trend_analyst.llm.openai_compat import OpenAICompatLLM
from x_trend_analyst.summarize import SYSTEM_PROMPT, build_prompt, ungrounded_numbers

FACTS = {
    "run": {"loaded": 1000, "kept": 900, "dropped": 100, "kept_pct": 90.0},
    "volume": {
        "days": 30,
        "first_day": "2019-01-01",
        "last_day": "2019-01-30",
        "recent_start": "2019-01-17",
        "recent_days": 14,
        "spikes": [{"day": "2019-01-10", "posts": 300, "baseline_median": 120.0, "robust_z": 4.2}],
    },
    "sentiment": {
        "overall": {
            "n": 900,
            "bullish": {"pct": 30.0},
            "neutral": {"pct": 50.0},
            "bearish": {"pct": 20.0},
            "net_pct_points": 10.0,
        },
        "most_bullish_ticker": {"ticker": "AAPL", "net": 15.0},
        "most_bearish_ticker": {"ticker": "TSLA", "net": -5.0},
        "recent_net": {"recent": 12.0, "baseline": 8.0},
    },
    "emerging_terms": [
        {"term": "recall", "z": 5.5, "example_engagement": 40, "example_post": "Tesla recall news"}
    ],
    "hashtags": [],
    "accounts": {
        "top": [
            {
                "author": "bob",
                "total_engagement": 500,
                "posts": 5,
                "share_of_all_engagement_pct": 4.0,
            }
        ],
        "top10_share_pct": 25.0,
    },
    "method": {"sentiment_macro_f1": 0.63},
}


def test_mock_llm_is_deterministic_labelled_and_grounded():
    prompt = build_prompt(FACTS)
    first = MockLLM().complete(SYSTEM_PROMPT, prompt)
    assert first == MockLLM().complete(SYSTEM_PROMPT, prompt)
    assert "Mock summariser" in first and "recall" in first
    assert ungrounded_numbers(first, FACTS) == []


def test_grounding_check_flags_invented_numbers():
    assert ungrounded_numbers("Volume rose 73% to 4,321 posts.", FACTS) == ["4321", "73"]
    assert ungrounded_numbers("Net sentiment is +10.0 points on 900 posts.", FACTS) == []


def test_factory_defaults_to_mock_and_rejects_unknown(monkeypatch):
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    assert get_llm().is_mock
    with pytest.raises(LLMConfigError, match="unknown"):
        get_llm("skynet")


def test_openai_adapter_is_off_without_a_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(LLMConfigError, match="OPENAI_API_KEY"):
        get_llm("openai")


def test_openai_adapter_builds_a_chat_request_without_touching_the_network(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://llm.local/v1/")
    seen = {}

    def fake_post(url, headers, body):
        seen.update(url=url, headers=headers, body=body)
        return {"choices": [{"message": {"content": " brief text "}}]}

    llm = OpenAICompatLLM(post=fake_post)
    assert llm.complete("sys", "user") == "brief text"
    assert seen["url"] == "http://llm.local/v1/chat/completions"
    assert seen["headers"]["Authorization"] == "Bearer test-key"
    assert seen["body"]["temperature"] == 0 and not llm.is_mock


def test_ollama_adapter_uses_local_chat_endpoint(monkeypatch):
    monkeypatch.setenv("OLLAMA_MODEL", "tiny")
    seen = {}

    def fake_post(url, body):
        seen.update(url=url, body=body)
        return {"message": {"content": "local brief"}}

    llm = OllamaLLM(post=fake_post)
    assert llm.complete("s", "p") == "local brief" and llm.name == "ollama:tiny"
    assert seen["url"].endswith("/api/chat") and seen["body"]["model"] == "tiny"


def test_prompt_carries_machine_readable_facts():
    prompt = build_prompt(FACTS)
    assert json.loads(prompt.split(FACTS_MARKER, 1)[1]) == FACTS
