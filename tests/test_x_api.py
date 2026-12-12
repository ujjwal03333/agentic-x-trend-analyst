import pytest

from x_trend_analyst.x_api import XApiError, parse_response, search_recent

PAGE_1 = {
    "data": [
        {
            "id": "1",
            "author_id": "10",
            "text": "Tesla up $TSLA",
            "created_at": "2024-05-01T12:30:00.000Z",
            "public_metrics": {"reply_count": 1, "retweet_count": 2, "like_count": 3},
        },
    ],
    "includes": {"users": [{"id": "10", "username": "alice"}]},
    "meta": {"next_token": "abc"},
}
PAGE_2 = {
    "data": [
        {
            "id": "2",
            "author_id": "11",
            "text": "Apple event $AAPL",
            "created_at": "2024-05-01T13:00:00.000Z",
            "public_metrics": {"reply_count": 0, "retweet_count": 0, "like_count": 9},
        },
    ],
    "includes": {"users": [{"id": "11", "username": "bob"}]},
    "meta": {},
}


def test_requires_a_token_and_never_calls_out_without_one(monkeypatch):
    monkeypatch.delenv("X_BEARER_TOKEN", raising=False)

    def boom(url, headers):
        raise AssertionError("network must not be touched")

    with pytest.raises(XApiError, match="X_BEARER_TOKEN"):
        search_recent(fetch=boom)


def test_parse_response_maps_fields_and_authors():
    post = parse_response(PAGE_1)[0]
    assert (post.author, post.likes, post.retweets, post.replies, post.ticker) == (
        "alice",
        3,
        2,
        1,
        "TSLA",
    )
    assert post.created_at.year == 2024 and post.engagement == 3 + 4 + 3


def test_search_follows_pagination_and_sends_bearer_header():
    calls = []

    def fake(url, headers):
        calls.append((url, headers))
        return PAGE_1 if len(calls) == 1 else PAGE_2

    posts = search_recent("q", max_posts=2, token="tok", fetch=fake)
    assert [p.post_id for p in posts] == ["1", "2"]
    assert calls[0][1]["Authorization"] == "Bearer tok"
    assert "next_token=abc" in calls[1][0]
