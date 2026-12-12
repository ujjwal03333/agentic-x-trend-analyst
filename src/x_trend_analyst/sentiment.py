"""Transparent lexicon sentiment for finance chatter.

Method (explainable in one minute):
  1. Tokenise the post (URLs, @mentions and cashtags removed).
  2. Sum the weights of known bullish (+) and bearish (-) words, phrases and emojis.
  3. A negation word in the previous three tokens flips a word and damps it (x -0.74).
     An intensifier directly before a word scales it (x1.35); a softener scales it (x0.6).
  4. Squash the sum into [-1, 1]:  compound = s / sqrt(s^2 + 15)   (the same squash VADER uses).
  5. Label: compound >= +T bullish, <= -T bearish, otherwise neutral. T = 0.15, picked
     on the training split of the labelled dataset (never on the validation split).

It is a baseline, not a model: it cannot read sarcasm or context. Its quality is measured on
a separate labelled set in reports/sentiment_validation.json (see README).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from x_trend_analyst.text import strip_noise

LABELS = ("bullish", "neutral", "bearish")
THRESHOLD = 0.15
_ALPHA = 15.0
_NEGATION_DAMP = -0.74
_NEGATION_WINDOW = 3

# fmt: off
POSITIVE: dict[str, float] = {
    "bullish": 2.0, "bull": 1.5, "bulls": 1.5, "buy": 1.5, "buying": 1.5, "bought": 1.0,
    "calls": 1.0, "upgrade": 2.0, "upgraded": 2.0, "upgrades": 2.0, "beat": 1.5, "beats": 1.5,
    "strong": 1.0, "stronger": 1.0, "strength": 1.0, "gain": 1.0, "gains": 1.0, "gained": 1.0,
    "higher": 0.7, "rally": 1.5, "rallies": 1.5, "rallying": 1.5, "surge": 2.0, "surges": 2.0,
    "surged": 2.0, "soar": 2.0, "soars": 2.0, "soared": 2.0, "jump": 1.5, "jumps": 1.5,
    "jumped": 1.5, "rise": 1.0, "rises": 1.0, "rising": 1.0, "rose": 1.0, "breakout": 1.5,
    "moon": 2.0, "mooning": 2.0, "rocket": 2.0, "winner": 1.5, "winners": 1.5, "win": 1.0,
    "winning": 1.5, "great": 1.5, "good": 1.0, "love": 1.5, "amazing": 2.0, "awesome": 2.0,
    "best": 1.5, "excellent": 2.0, "profit": 1.5, "profits": 1.5, "profitable": 1.5,
    "growth": 1.0, "growing": 1.0, "record": 1.0, "outperform": 2.0, "undervalued": 1.5,
    "cheap": 1.0, "opportunity": 1.0, "recovery": 1.0, "recover": 1.0, "bounce": 1.0,
    "upside": 1.5, "optimistic": 1.5, "confidence": 1.0, "boom": 1.5, "success": 1.5,
    "successful": 1.5, "solid": 1.0, "impressive": 1.5, "positive": 1.0, "nice": 1.0,
    "happy": 1.0, "hodl": 1.0, "ath": 1.5, "boost": 1.0, "boosts": 1.0, "accumulate": 1.0,
    "accumulating": 1.0, "breakouts": 1.5, "rebound": 1.0, "support": 0.4, "innovative": 1.0,
    "leading": 0.7, "leader": 0.8, "tremendous": 1.5, "fantastic": 2.0, "wow": 1.0,
    "#bullish": 2.0, "#buy": 1.5, "#long": 1.0, "#calls": 1.0, "up": 0.4, "green": 0.7,
    "climb": 1.5, "climbs": 1.5, "climbed": 1.5, "upbeat": 1.5, "overweight": 1.5, "lifted": 1.0,
    "highs": 1.2, "hopes": 1.0, "above": 0.5, "tops": 1.5, "optimism": 1.5, "squeeze": 0.5,
    "approved": 0.8, "approval": 0.8, "raises": 0.8, "raised": 0.8, "top": 0.4, "buyback": 1.0,
}
NEGATIVE: dict[str, float] = {
    "bearish": 2.0, "bear": 1.5, "bears": 1.5, "puts": 1.0, "sell": 1.5, "selling": 1.5,
    "sold": 0.5, "downgrade": 2.0, "downgraded": 2.0, "downgrades": 2.0, "miss": 1.5,
    "missed": 1.5, "misses": 1.5, "weak": 1.0, "weaker": 1.0, "weakness": 1.0, "loss": 1.5,
    "losses": 1.5, "lose": 1.5, "losing": 1.5, "lost": 1.2, "drop": 1.5, "drops": 1.5,
    "dropped": 1.5, "dropping": 1.5, "fall": 1.5, "falls": 1.5, "fell": 1.5, "falling": 1.5,
    "plunge": 2.5, "plunges": 2.5, "plunged": 2.5, "crash": 2.5, "crashes": 2.5,
    "crashed": 2.5, "tank": 2.0, "tanks": 2.0, "tanking": 2.0, "tanked": 2.0, "dump": 2.0,
    "dumps": 2.0, "dumped": 2.0, "dumping": 2.0, "decline": 1.5, "declines": 1.5,
    "declined": 1.5, "lower": 0.7, "down": 0.7, "slump": 2.0, "slumps": 2.0, "collapse": 2.5,
    "bankrupt": 3.0, "bankruptcy": 3.0, "fraud": 3.0, "scam": 3.0, "ponzi": 3.0,
    "lawsuit": 1.5, "sue": 1.0, "sued": 1.0, "suing": 1.0, "investigation": 1.5, "probe": 1.5,
    "recall": 1.5, "recalls": 1.5, "cut": 1.0, "cuts": 1.0, "layoffs": 1.5, "fired": 1.5,
    "warning": 1.5, "warns": 1.5, "warned": 1.5, "risk": 1.0, "risks": 1.0, "risky": 1.0,
    "overvalued": 1.5, "bubble": 1.5, "fear": 1.5, "worst": 2.0, "bad": 1.5, "terrible": 2.0,
    "awful": 2.0, "hate": 1.5, "disaster": 2.5, "trouble": 1.5, "problem": 1.0, "problems": 1.0,
    "concern": 1.0, "concerns": 1.0, "worried": 1.0, "worry": 1.0, "negative": 1.0,
    "disappointing": 1.5, "disappointed": 1.5, "disappoints": 1.5, "pain": 1.0, "stupid": 1.0,
    "garbage": 2.0, "junk": 1.5, "dead": 1.5, "death": 1.5, "dying": 1.5, "shortage": 1.0,
    "delay": 1.0, "delays": 1.0, "delayed": 1.0, "debt": 0.8, "red": 0.5, "#bearish": 2.0,
    "#sell": 1.5, "#short": 1.0, "#puts": 1.0, "#tslaq": 1.0, "liar": 2.0, "liars": 2.0,
    "lie": 1.5, "lies": 1.5, "lied": 1.5, "scandal": 2.0, "bleeding": 1.5, "slide": 1.0,
    "slides": 1.0, "sliding": 1.0, "sinking": 1.5, "sink": 1.5, "doomed": 2.0, "failure": 1.5,
    "fail": 1.5, "fails": 1.5, "failed": 1.5, "halt": 1.0, "halted": 1.0, "worse": 1.5,
    "tumble": 2.0, "tumbles": 2.0, "sinks": 2.0, "slip": 1.2, "slips": 1.2, "sues": 1.0,
    "downside": 1.2, "below": 0.5, "lowest": 1.5, "loses": 1.5, "lows": 1.0, "fears": 1.2,
    "crisis": 1.5, "recession": 1.5, "sucks": 1.5, "shorting": 0.8, "dip": 0.5, "dips": 0.5,
    "overbought": 1.0,
}
EMOJI: dict[str, float] = {
    "🚀": 2.0, "📈": 1.5, "💰": 1.0, "🔥": 1.0, "👍": 1.0, "🐂": 1.5, "🌙": 1.5, "💎": 1.0,
    "📉": -1.5, "🐻": -1.5, "💩": -1.5, "👎": -1.0, "😡": -1.0, "🔻": -1.0, "😭": -0.8,
}
PHRASES: dict[tuple[str, ...], float] = {
    ("all", "time", "high"): 2.0, ("to", "the", "moon"): 2.5, ("buy", "the", "dip"): 1.5,
    ("bull", "market"): 1.5, ("beat", "estimates"): 2.0, ("break", "out"): 1.5,
    ("breaking", "out"): 1.5, ("price", "target", "raised"): 2.0, ("going", "up"): 1.0,
    ("sell", "off"): -2.0, ("going", "down"): -1.5, ("bear", "market"): -1.5,
    ("missed", "estimates"): -2.0, ("break", "down"): -1.5, ("breaking", "down"): -1.5,
    ("price", "target", "cut"): -2.0, ("price", "target", "lowered"): -2.0,
    ("all", "time", "low"): -2.0, ("sell", "the", "news"): -1.0, ("short", "squeeze"): 1.0,
    ("go", "short"): -1.0, ("going", "short"): -1.0, ("go", "long"): 1.0, ("going", "long"): 1.0,
    ("pump", "and", "dump"): -2.5, ("stock", "split"): 0.5,
}
NEGATIONS = frozenset(
    {
        "not", "no", "never", "without", "hardly", "neither", "nor", "isn't", "aren't",
        "wasn't", "weren't", "don't", "doesn't", "didn't", "won't", "wouldn't", "can't",
        "cannot", "couldn't", "shouldn't", "dont", "cant", "wont", "isnt",
    }
)
INTENSIFIERS = frozenset(
    {"very", "really", "extremely", "super", "highly", "massively", "hugely", "incredibly",
     "totally", "absolutely"}
)
SOFTENERS = frozenset({"slightly", "somewhat", "barely", "kinda", "sorta", "little", "mildly"})
# fmt: on

_TOKEN_RE = re.compile(r"#?[a-z][a-z'+]*|[a-z]+[0-9]*|!|[\U0001F300-\U0001FAFF\u2600-\u27BF]")
_SUFFIXES = ("ing", "ed", "es", "s")


@dataclass(frozen=True, slots=True)
class SentimentResult:
    score: float  # raw weighted sum
    compound: float  # squashed to [-1, 1]
    label: str  # bullish | neutral | bearish


def _tokens(text: str) -> list[str]:
    cleaned = re.sub(r"\$[A-Za-z]{1,6}(?![A-Za-z])", " ", strip_noise(text))
    return _TOKEN_RE.findall(cleaned.lower())


def _word_weight(token: str) -> float:
    """Lexicon weight with a light stemmer (drops -s, -es, -ed, -ing) for unseen inflections."""
    if token in POSITIVE:
        return POSITIVE[token]
    if token in NEGATIVE:
        return -NEGATIVE[token]
    for suffix in _SUFFIXES:
        if token.endswith(suffix) and len(token) - len(suffix) >= 4:
            stem = token[: -len(suffix)]
            if stem in POSITIVE:
                return POSITIVE[stem]
            if stem in NEGATIVE:
                return -NEGATIVE[stem]
    return 0.0


def score_text(text: str, threshold: float = THRESHOLD) -> SentimentResult:
    """Score one post. See the module docstring for the exact method."""
    raw_upper = {w.lower() for w in re.findall(r"\b[A-Z]{4,}\b", strip_noise(text))}
    tokens = _tokens(text)
    total = 0.0
    i = 0
    while i < len(tokens):
        weight = 0.0
        step = 1
        for size in (3, 2):
            phrase = tuple(tokens[i : i + size])
            if len(phrase) == size and phrase in PHRASES:
                weight, step = PHRASES[phrase], size
                break
        else:
            tok = tokens[i]
            weight = EMOJI.get(tok, 0.0) if tok in EMOJI else _word_weight(tok)
            if weight and tok in raw_upper:
                weight *= 1.2  # shouting emphasises the word
        if weight:
            window = tokens[max(0, i - _NEGATION_WINDOW) : i]
            if any(t in NEGATIONS for t in window):
                weight *= _NEGATION_DAMP
            if i > 0 and tokens[i - 1] in INTENSIFIERS:
                weight *= 1.35
            elif i > 0 and tokens[i - 1] in SOFTENERS:
                weight *= 0.6
            total += weight
        i += step
    if total and tokens.count("!") and abs(total) >= 1.0:
        total *= 1.0 + 0.1 * min(tokens.count("!"), 3)
    compound = total / math.sqrt(total * total + _ALPHA)
    if compound >= threshold:
        label = "bullish"
    elif compound <= -threshold:
        label = "bearish"
    else:
        label = "neutral"
    return SentimentResult(round(total, 4), round(compound, 4), label)
