from __future__ import annotations

import random
from datetime import datetime
from pathlib import Path

import pytest

from x_trend_analyst.models import Post

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data" / "sample_tweets.csv"
VOCAB = [
    "battery",
    "software",
    "margin",
    "delivery",
    "factory",
    "range",
    "update",
    "review",
    "price",
    "chart",
    "volume",
    "supply",
    "demand",
    "growth",
    "quarter",
    "report",
    "analyst",
    "forecast",
    "market",
    "rally",
    "pullback",
    "support",
    "breakout",
    "earnings",
    "guidance",
    "revenue",
    "launch",
    "recall",
    "lawsuit",
    "partner",
    "contract",
    "roadmap",
    "cloud",
    "phone",
    "store",
    "service",
    "stream",
    "device",
    "chip",
    "memory",
    "display",
    "camera",
    "design",
    "model",
    "engine",
    "charger",
    "network",
    "plan",
    "trend",
    "signal",
    "option",
    "strike",
    "expiry",
    "hedge",
    "fund",
    "index",
    "sector",
    "rotation",
    "yield",
]


def make_post(
    post_id: str = "1",
    text: str = "Tesla deliveries look strong this quarter $TSLA",
    author: str = "alice",
    day: str = "2019-02-01",
    likes: int = 0,
    retweets: int = 0,
    replies: int = 0,
    ticker: str | None = "TSLA",
) -> Post:
    return Post(
        post_id, author, datetime.fromisoformat(day), text, replies, retweets, likes, ticker
    )


def distinct_text(i: int, tail: str = "$TSLA") -> str:
    """Eight pseudo-random words so two posts never look like near-duplicates."""
    rng = random.Random(i)
    return " ".join(rng.sample(VOCAB, 8)) + " " + tail


@pytest.fixture
def make():
    return make_post


@pytest.fixture
def small_batch() -> list[Post]:
    """320 posts over 40 days: normal chatter plus a late-window burst about 'recall'."""
    posts = []
    for i in range(320):
        day = f"2019-02-{1 + i % 28:02d}" if i < 280 else f"2019-03-{1 + (i - 280) % 12:02d}"
        text = distinct_text(i)
        if i >= 280:
            text = f"Tesla recall news again {distinct_text(i, '')} $TSLA"
        posts.append(make_post(str(i), text, f"user{i % 40}", day, likes=i % 7, ticker="TSLA"))
    return posts
