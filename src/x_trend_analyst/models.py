"""Plain data containers shared by every module."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime

# Placeholder for posts whose author field is empty in the source data.
UNKNOWN_AUTHOR = "(unknown)"

# Engagement is a weighted sum. Replies cost the most effort and signal conversation,
# retweets spread a post, likes are the cheapest signal. The weights are a convention,
# not a measured quantity; they are documented in the README and used everywhere.
LIKE_WEIGHT = 1
RETWEET_WEIGHT = 2
REPLY_WEIGHT = 3


@dataclass(frozen=True, slots=True)
class Post:
    """One public post, normalised from any source (sample CSV or X API v2)."""

    post_id: str
    author: str
    created_at: datetime
    text: str
    replies: int = 0
    retweets: int = 0
    likes: int = 0
    ticker: str | None = None

    @property
    def day(self) -> date:
        return self.created_at.date()

    @property
    def engagement(self) -> int:
        return (
            self.likes * LIKE_WEIGHT + self.retweets * RETWEET_WEIGHT + self.replies * REPLY_WEIGHT
        )


@dataclass(frozen=True, slots=True)
class DropDecision:
    """Why a filter tool removed a post. Kept posts have no decision: absence means keep."""

    post_id: str
    tool: str
    reason: str
    score: float | None = None
    detail: str = ""
