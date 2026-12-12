"""Turn computed statistics into a brief, and check the brief against those statistics.

The model never sees raw posts and never computes anything. It receives a FACTS_JSON block built
from the analysis and is told to use only those numbers. grounding check afterwards flags any
number in the text that is not in the facts.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from x_trend_analyst.analysis import Analysis
from x_trend_analyst.llm.base import LLMClient
from x_trend_analyst.llm.mock import FACTS_MARKER

SYSTEM_PROMPT = (
    "You are a careful market-social-media analyst. Write a brief for a portfolio manager from "
    "the FACTS_JSON the user provides. Rules: use only numbers that appear in FACTS_JSON; do not "
    "invent causes or news events; say when evidence is thin; 5 bullet points maximum covering "
    "volume, sentiment, emerging topics, accounts and one caveat; quote an example post only "
    "if it is in the facts."
)

_NUMBER_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")


@dataclass(frozen=True, slots=True)
class Summary:
    text: str
    provider: str
    is_mock: bool


def build_facts(
    run: dict[str, int | float],
    analysis: Analysis,
    cfg_recent_days: int,
    sentiment_macro_f1: float | None,
) -> dict[str, Any]:
    """The compact, JSON-serialisable evidence handed to the language model."""
    by_ticker = analysis.sentiment["by_ticker"]
    nets = {t: d["net_pct_points"] for t, d in by_ticker.items() if d["n"] >= 100}
    best = max(nets, key=lambda t: nets[t])
    worst = min(nets, key=lambda t: nets[t])
    return {
        "run": run,
        "volume": {
            "days": analysis.windows["days"],
            "first_day": analysis.windows["first_day"],
            "last_day": analysis.windows["recent_end"],
            "recent_start": analysis.windows["recent_start"],
            "recent_days": cfg_recent_days,
            "spikes": analysis.spikes[:3],
        },
        "sentiment": {
            "overall": analysis.sentiment["overall"],
            "most_bullish_ticker": {"ticker": best, "net": nets[best]},
            "most_bearish_ticker": {"ticker": worst, "net": nets[worst]},
            "recent_net": {
                "recent": analysis.sentiment["recent"]["net_pct_points"],
                "baseline": analysis.sentiment["baseline"]["net_pct_points"],
            },
        },
        "emerging_terms": analysis.terms[:5],
        "hashtags": analysis.hashtags[:5],
        "accounts": {
            "top": analysis.accounts["ranked"][:3],
            "top10_share_pct": analysis.accounts["top10_share_pct"],
        },
        "method": {"sentiment_macro_f1": sentiment_macro_f1},
    }


def build_prompt(facts: dict[str, Any]) -> str:
    return (
        "Write the brief.\n\n" + FACTS_MARKER + "\n" + json.dumps(facts, indent=1, sort_keys=True)
    )


def summarize(llm: LLMClient, facts: dict[str, Any]) -> Summary:
    text = llm.complete(SYSTEM_PROMPT, build_prompt(facts))
    return Summary(text=text.strip(), provider=llm.name, is_mock=llm.is_mock)


def _numbers(text: str) -> set[str]:
    return {m.rstrip(",").replace(",", "").lstrip("0") or "0" for m in _NUMBER_RE.findall(text)}


def ungrounded_numbers(summary_text: str, facts: dict[str, Any]) -> list[str]:
    """Numbers in the brief that do not appear in the facts (small whole numbers are allowed)."""
    allowed = _numbers(json.dumps(facts))
    bad = []
    for num in sorted(_numbers(summary_text)):
        if num in allowed:
            continue
        if num.isdigit() and int(num) <= 10:
            continue
        bad.append(num)
    return bad
