"""Loading posts from the committed sample CSV."""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

from x_trend_analyst.models import UNKNOWN_AUTHOR, Post

SAMPLE_COLUMNS = ("post_id", "author", "date", "text", "replies", "retweets", "likes", "ticker")


class DataError(ValueError):
    """Raised when an input file does not look like the sample schema."""


def load_sample_csv(path: Path, max_posts: int | None = None) -> list[Post]:
    """Read the sample CSV (post_id, author, date, text, replies, retweets, likes, ticker)."""
    posts: list[Post] = []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        missing = set(SAMPLE_COLUMNS) - set(reader.fieldnames or [])
        if missing:
            raise DataError(f"{path} is missing columns: {sorted(missing)}")
        for row in reader:
            posts.append(
                Post(
                    post_id=row["post_id"],
                    author=row["author"].strip() or UNKNOWN_AUTHOR,
                    created_at=datetime.fromisoformat(row["date"]),
                    text=row["text"],
                    replies=int(row["replies"] or 0),
                    retweets=int(row["retweets"] or 0),
                    likes=int(row["likes"] or 0),
                    ticker=row["ticker"] or None,
                )
            )
            if max_posts is not None and len(posts) >= max_posts:
                break
    if not posts:
        raise DataError(f"{path} contains no posts")
    return posts
