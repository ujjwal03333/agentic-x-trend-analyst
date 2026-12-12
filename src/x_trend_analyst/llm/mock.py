"""Deterministic offline stand-in for a language model.

It does not call any model. It reads the FACTS_JSON block that the real prompt also carries and
fills a fixed template with those numbers and with real, quoted posts chosen by the analysis.
Same facts in, same text out, so CI can assert on it. Its output is always labelled as mock.
"""

from __future__ import annotations

import json
from typing import Any

FACTS_MARKER = "FACTS_JSON:"
MOCK_LABEL = "Mock summariser (deterministic template over computed facts, no language model)"


def extract_facts(prompt: str) -> dict[str, Any]:
    """Pull the JSON facts block out of a prompt."""
    start = prompt.index(FACTS_MARKER) + len(FACTS_MARKER)
    facts: dict[str, Any] = json.loads(prompt[start:].strip())
    return facts


def _fmt(n: float) -> str:
    return f"{n:,}" if isinstance(n, int) else f"{n:,.1f}"


class MockLLM:
    name = "mock"
    is_mock = True

    def complete(self, system: str, prompt: str) -> str:
        f = extract_facts(prompt)
        run, vol, sent = f["run"], f["volume"], f["sentiment"]
        lines = [f"_{MOCK_LABEL}._", ""]
        lines.append(
            f"- **Volume.** {_fmt(run['kept'])} of {_fmt(run['loaded'])} posts "
            f"({run['kept_pct']}%) passed the agent's filters, spread over {vol['days']} days "
            f"({vol['first_day']} to {vol['last_day']})."
        )
        if vol["spikes"]:
            top = vol["spikes"][0]
            lines[-1] += (
                f" The strongest spike was {top['day']} with {_fmt(top['posts'])} posts against a "
                f"trailing median of {top['baseline_median']} (robust z = {top['robust_z']})."
            )
        else:
            lines[-1] += " No day rose clearly above its trailing median."
        o = sent["overall"]
        lines.append(
            f"- **Sentiment.** {o['bullish']['pct']}% bullish, {o['neutral']['pct']}% neutral and "
            f"{o['bearish']['pct']}% bearish (net {o['net_pct_points']:+} points). "
            f"The most bullish ticker was {sent['most_bullish_ticker']['ticker']} "
            f"(net {sent['most_bullish_ticker']['net']:+}) and the most bearish was "
            f"{sent['most_bearish_ticker']['ticker']} (net {sent['most_bearish_ticker']['net']:+})."
        )
        rec = sent["recent_net"]
        lines[-1] += (
            f" In the last {vol['recent_days']} days net sentiment was {rec['recent']:+} points "
            f"against {rec['baseline']:+} before."
        )
        if f["emerging_terms"]:
            names = ", ".join(f"'{t['term']}' (z = {t['z']})" for t in f["emerging_terms"][:4])
            lines.append(
                f"- **Emerging topics.** Since {vol['recent_start']} the terms rising fastest "
                f"against the earlier baseline were {names}."
            )
            ex = f["emerging_terms"][0]
            lines.append(
                f"  - Most engaged post on '{ex['term']}' ({ex['example_engagement']} engagement): "
                f'"{ex["example_post"]}"'
            )
        else:
            lines.append("- **Emerging topics.** No term cleared the significance threshold.")
        acc = f["accounts"]
        if acc["top"]:
            lead = acc["top"][0]
            lines.append(
                f"- **Accounts.** @{lead['author']} led on engagement with "
                f"{_fmt(lead['total_engagement'])} across {lead['posts']} posts "
                f"({lead['share_of_all_engagement_pct']}% of all engagement). The ten most engaged "
                f"accounts together hold {acc['top10_share_pct']}% of it, so attention is "
                f"concentrated in a few voices."
            )
        lines.append(
            f"- **Caveat.** Filters removed {_fmt(run['dropped'])} posts; sentiment is a lexicon "
            f"baseline (macro-F1 {f['method']['sentiment_macro_f1']} on a labelled set), so treat "
            f"shares as indicative, not exact."
        )
        return "\n".join(lines)
