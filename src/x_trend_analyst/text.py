"""Small, dependency-free text helpers: cleaning, tokenising and shingling."""

from __future__ import annotations

import re
from itertools import pairwise

URL_RE = re.compile(r"https?://\S+|www\.\S+")
MENTION_RE = re.compile(r"@\w{1,15}")
CASHTAG_RE = re.compile(r"\$([A-Za-z]{1,6})(?![A-Za-z])")
HASHTAG_RE = re.compile(r"#([A-Za-z]\w{1,39})")
_WORD_RE = re.compile(r"#?[a-z0-9][a-z0-9'+]*")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)*")

# fmt: off
STOPWORDS: frozenset[str] = frozenset(
    """a about above after again all also am an and any are aren't as at be because been before
    being below between both but by can can't cannot could couldn't did didn't do does doesn't
    doing don't down during each few for from further get got had hadn't has hasn't have haven't
    having he her here hers him his how i i'd i'll i'm i've if in into is isn't it it's its just
    like me more most my myself no nor not now of off on once only or other our out over own rt
    same she should shouldn't so some such than that that's the their them then there these they
    this those through to too under until up us very was wasn't we were weren't what when where
    which while who whom why will with won't would wouldn't you your yours amp via one still
    even will going gonna much really see say says said new today day week time""".split()  # noqa: SIM905
)
# fmt: on


def strip_noise(text: str) -> str:
    """Remove URLs and @mentions; keep the words people actually wrote."""
    return MENTION_RE.sub(" ", URL_RE.sub(" ", text))


def cashtags(text: str) -> list[str]:
    """Upper-cased cashtags in order of appearance, e.g. ['TSLA', 'AAPL']."""
    return [c.upper() for c in CASHTAG_RE.findall(text)]


def hashtags(text: str) -> list[str]:
    """Lower-cased hashtags without the leading '#'."""
    return [h.lower() for h in HASHTAG_RE.findall(text)]


def tokenize(text: str) -> list[str]:
    """Lower-cased word tokens. URLs, mentions and cashtags are removed first.

    Hashtags survive as '#tag' tokens so they can be tracked as terms.
    """
    cleaned = CASHTAG_RE.sub(" ", strip_noise(text)).lower()
    return _WORD_RE.findall(cleaned)


def content_tokens(text: str) -> list[str]:
    """Informative tokens only: no stopwords, no pure numbers, no one-letter words."""
    return [t for t in tokenize(text) if t not in STOPWORDS and not t.isdigit() and len(t) > 1]


def normalize_for_dedup(text: str) -> str:
    """Canonical form used to compare posts: lower case, no URLs/mentions/RT marker."""
    lowered = strip_noise(text).lower()
    lowered = re.sub(r"^\s*rt\b", " ", lowered)
    return _NON_ALNUM_RE.sub(" ", lowered).strip()


def skeleton(text: str, words: int = 8) -> str:
    """Template fingerprint: numbers and cashtags masked, first few words only.

    Two posts that differ only in a price or a ticker share a skeleton.
    """
    masked = CASHTAG_RE.sub(" <c> ", strip_noise(text)).lower()
    masked = _NUMBER_RE.sub(" <n> ", masked)
    return " ".join(re.findall(r"<c>|<n>|[a-z']+", masked)[:words])


def shingles(tokens: list[str], size: int = 3) -> frozenset[str]:
    """Word n-gram shingles; a short post is one shingle made of all its words."""
    if len(tokens) <= size:
        return frozenset({" ".join(tokens)}) if tokens else frozenset()
    return frozenset(" ".join(tokens[i : i + size]) for i in range(len(tokens) - size + 1))


def jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def ascii_ratio(text: str) -> float:
    """Share of letters that are plain ASCII: a cheap English-vs-other-script proxy."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum(c.isascii() for c in letters) / len(letters)


def bigrams(tokens: list[str]) -> list[str]:
    """Adjacent word pairs where neither side is a stopword or a number."""
    out: list[str] = []
    for left, right in pairwise(tokens):
        if left in STOPWORDS or right in STOPWORDS:
            continue
        if len(left) < 2 and not left.isdigit():
            continue
        if len(right) < 2 and not right.isdigit():
            continue
        out.append(f"{left} {right}")
    return out
