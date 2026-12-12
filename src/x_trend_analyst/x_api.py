"""Optional live loader: X API v2 recent search.

Nothing in the default pipeline imports or calls this. It runs only when the user asks for
--source x-api and X_BEARER_TOKEN is set. The HTTP call is injected so tests never touch
the network.
"""

from __future__ import annotations

import json
import os
import urllib.parse
import urllib.request
from collections.abc import Callable
from datetime import datetime
from typing import Any

from x_trend_analyst.models import Post
from x_trend_analyst.text import cashtags

SEARCH_URL = "https://api.x.com/2/tweets/search/recent"
DEFAULT_QUERY = "($TSLA OR $AAPL OR $AMZN OR $GOOG OR $MSFT) lang:en -is:retweet"

Fetcher = Callable[[str, dict[str, str]], dict[str, Any]]


class XApiError(RuntimeError):
    """Missing token or a failed API call."""


def _http_get(url: str, headers: dict[str, str]) -> dict[str, Any]:
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=30) as response:
        payload: dict[str, Any] = json.load(response)
    return payload


def parse_response(payload: dict[str, Any]) -> list[Post]:
    """Turn one API page into Posts, joining authors through the 'includes' block."""
    users = {u["id"]: u["username"] for u in payload.get("includes", {}).get("users", [])}
    posts: list[Post] = []
    for item in payload.get("data", []):
        metrics = item.get("public_metrics", {})
        tags = cashtags(item["text"])
        posts.append(
            Post(
                post_id=str(item["id"]),
                author=users.get(item.get("author_id", ""), str(item.get("author_id", "unknown"))),
                created_at=datetime.fromisoformat(item["created_at"].replace("Z", "+00:00")),
                text=item["text"],
                replies=int(metrics.get("reply_count", 0)),
                retweets=int(metrics.get("retweet_count", 0)),
                likes=int(metrics.get("like_count", 0)),
                ticker=tags[0] if tags else None,
            )
        )
    return posts


def search_recent(
    query: str = DEFAULT_QUERY,
    max_posts: int = 100,
    token: str | None = None,
    fetch: Fetcher = _http_get,
) -> list[Post]:
    """Fetch up to max_posts recent posts. Requires X_BEARER_TOKEN (or an explicit token)."""
    bearer = token or os.environ.get("X_BEARER_TOKEN")
    if not bearer:
        raise XApiError("X_BEARER_TOKEN is not set; use --source sample or export a token")
    headers = {"Authorization": f"Bearer {bearer}"}
    posts: list[Post] = []
    next_token: str | None = None
    while len(posts) < max_posts:
        params = {
            "query": query,
            "max_results": str(min(100, max(10, max_posts - len(posts)))),
            "tweet.fields": "created_at,public_metrics,author_id",
            "expansions": "author_id",
            "user.fields": "username",
        }
        if next_token:
            params["next_token"] = next_token
        payload = fetch(SEARCH_URL + "?" + urllib.parse.urlencode(params), headers)
        posts.extend(parse_response(payload))
        next_token = payload.get("meta", {}).get("next_token")
        if not next_token:
            break
    return posts[:max_posts]
