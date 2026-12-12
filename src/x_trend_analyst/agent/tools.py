"""Filter tools. Each tool takes the surviving posts and returns the ones it drops, with a reason.

A tool never mutates anything and never sees the report. That keeps each rule testable on its
own and makes the decision trail honest: every dropped post has exactly one first reason.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from x_trend_analyst.config import TICKER_ALIASES, AgentConfig
from x_trend_analyst.models import UNKNOWN_AUTHOR, DropDecision, Post
from x_trend_analyst.text import (
    URL_RE,
    ascii_ratio,
    cashtags,
    content_tokens,
    hashtags,
    jaccard,
    normalize_for_dedup,
    shingles,
    skeleton,
)

FilterFn = Callable[[Sequence[Post], AgentConfig], dict[str, DropDecision]]


@dataclass(frozen=True, slots=True)
class FilterTool:
    """A named filter plus a one-line description that is shown in the plan."""

    name: str
    description: str
    apply: FilterFn


# --------------------------------------------------------------------------- relevance
def _keyword_patterns(cfg: AgentConfig) -> list[re.Pattern[str]]:
    words = [w for kws in cfg.tracked.values() for w in kws]
    return [re.compile(r"\b" + re.escape(w) + r"\b", re.IGNORECASE) for w in words]


def relevance_filter(posts: Sequence[Post], cfg: AgentConfig) -> dict[str, DropDecision]:
    """Keep posts that are on-topic, in English, and say something."""
    tickers = set(cfg.tracked)
    patterns = _keyword_patterns(cfg)
    drops: dict[str, DropDecision] = {}
    for post in posts:
        tags = {TICKER_ALIASES.get(t, t) for t in cashtags(post.text)}
        on_topic = bool(tags & tickers) or any(p.search(post.text) for p in patterns)
        if not on_topic:
            reason = "no_tracked_entity"
        elif ascii_ratio(post.text) < cfg.min_ascii_ratio:
            reason = "non_english"
        elif len(content_tokens(post.text)) < cfg.min_content_tokens:
            reason = "too_short"
        else:
            continue
        drops[post.post_id] = DropDecision(post.post_id, "relevance", reason)
    return drops


# --------------------------------------------------------------------------------- spam
_PROMO_RE = re.compile(
    r"\b(free (trial|trade|signals?|alerts?|webinar)|join (us|now|our|the)|sign ?up"
    r"|click (here|the link)|link in bio|discord|telegram|whatsapp|vip"
    r"|premium (alerts?|members?|room)|guaranteed|dm (me|us)|giveaway|follow (me|us)"
    r"|subscribe|promo ?code|swing alerts?|trade ?ideas? (daily|room))\b",
    re.IGNORECASE,
)


def spam_score(text: str) -> tuple[float, list[str]]:
    """Additive rule score. Returns (score, names of the rules that fired)."""
    score = 0.0
    fired: list[str] = []
    distinct_cashtags = len(set(cashtags(text)))
    if distinct_cashtags >= 8:
        score += 3.0
        fired.append("cashtag_stuffing")
    elif distinct_cashtags >= 5:
        score += 2.0
        fired.append("cashtag_stuffing")
    urls = len(URL_RE.findall(text))
    if urls >= 3:
        score += 2.5
        fired.append("url_heavy")
    elif urls == 2:
        score += 1.5
        fired.append("url_heavy")
    if _PROMO_RE.search(text):
        score += 2.0
        fired.append("promo_phrase")
    if len(hashtags(text)) >= 5:
        score += 1.5
        fired.append("hashtag_stuffing")
    letters = [c for c in text if c.isalpha()]
    if len(letters) >= 20 and sum(c.isupper() for c in letters) / len(letters) > 0.7:
        score += 1.0
        fired.append("shouting")
    return score, fired


def spam_filter(posts: Sequence[Post], cfg: AgentConfig) -> dict[str, DropDecision]:
    """Drop posts whose spam score reaches the threshold."""
    drops: dict[str, DropDecision] = {}
    for post in posts:
        score, fired = spam_score(post.text)
        if score >= cfg.spam_threshold:
            drops[post.post_id] = DropDecision(
                post.post_id, "spam", "spam:" + "+".join(fired), score=score
            )
    return drops


# ---------------------------------------------------------------------------------- bots
def author_features(posts: Sequence[Post]) -> dict[str, float]:
    """Behaviour of one author inside the batch: rate, templating and link share."""
    days = len({p.day for p in posts})
    skeletons = Counter(skeleton(p.text) for p in posts)
    templated = sum(c for c in skeletons.values() if c >= 2) / len(posts)
    link_share = sum(bool(URL_RE.search(p.text)) for p in posts) / len(posts)
    return {
        "posts": float(len(posts)),
        "posts_per_active_day": len(posts) / days,
        "templated_share": templated,
        "link_share": link_share,
    }


def bot_score(features: dict[str, float], cfg: AgentConfig) -> tuple[float, list[str]]:
    """Score an author. Rules are deliberately few so each one can be explained."""
    score = 0.0
    fired: list[str] = []
    if features["posts_per_active_day"] >= cfg.bot_rate_per_day:
        score += 1.5
        fired.append("high_rate")
    if features["templated_share"] >= cfg.bot_template_ratio:
        score += 2.0
        fired.append("templated")
    if features["link_share"] >= 0.9:
        score += 1.5
        fired.append("link_only")
    return score, fired


def bot_filter(posts: Sequence[Post], cfg: AgentConfig) -> dict[str, DropDecision]:
    """Drop automated posts using two behavioural rules on this batch.

    1. Feed templates: one masked skeleton ("Average sentiment (Twitter 6H): $X: <n>...")
       posted many times, by anyone. This also catches feeds with no author in the data.
    2. Automated authors: an author with at least bot_min_posts posts whose score from
       author_features reaches bot_threshold.

    It is a heuristic on one batch, not account metadata (the sample has none).
    """
    drops: dict[str, DropDecision] = {}

    skeletons = {p.post_id: skeleton(p.text) for p in posts}
    counts = Counter(skeletons.values())
    for post in posts:
        sk = skeletons[post.post_id]
        if counts[sk] >= cfg.template_min_count and len(sk.split()) >= cfg.template_min_words:
            drops[post.post_id] = DropDecision(
                post.post_id,
                "bot",
                "bot:feed_template",
                score=float(counts[sk]),
                detail=f"skeleton='{sk}' seen {counts[sk]}x",
            )

    by_author: dict[str, list[Post]] = defaultdict(list)
    for post in posts:
        if post.author != UNKNOWN_AUTHOR and post.post_id not in drops:
            by_author[post.author].append(post)
    for author, items in by_author.items():
        if len(items) < cfg.bot_min_posts:
            continue
        features = author_features(items)
        score, fired = bot_score(features, cfg)
        if score >= cfg.bot_threshold:
            detail = (
                f"author={author} posts={len(items)} "
                f"per_day={features['posts_per_active_day']:.1f} "
                f"templated={features['templated_share']:.2f} links={features['link_share']:.2f}"
            )
            for post in items:
                drops[post.post_id] = DropDecision(
                    post.post_id, "bot", "bot:" + "+".join(fired), score=score, detail=detail
                )
    return drops


# ------------------------------------------------------------------------- duplicates
_MAX_POSTING = 300  # ignore shingles that occur in more posts than this (too generic to help)


def duplicate_filter(posts: Sequence[Post], cfg: AgentConfig) -> dict[str, DropDecision]:
    """Keep the earliest copy of each text; drop later exact or near-duplicates.

    Near-duplicate means the Jaccard similarity of word 3-gram shingles is at least
    dup_jaccard. An inverted index from shingle to earlier posts finds candidates without
    comparing every pair.
    """
    ordered = sorted(posts, key=lambda p: (p.created_at, p.post_id))
    index: dict[str, list[int]] = defaultdict(list)
    kept_shingles: list[frozenset[str]] = []
    kept_ids: list[str] = []
    exact: dict[str, str] = {}
    drops: dict[str, DropDecision] = {}
    for post in ordered:
        norm = normalize_for_dedup(post.text)
        tokens = norm.split()
        if norm in exact:
            drops[post.post_id] = DropDecision(
                post.post_id,
                "duplicate",
                "exact_duplicate",
                score=1.0,
                detail=f"copy_of={exact[norm]}",
            )
            continue
        sh = shingles(tokens)
        match: tuple[float, str] | None = None
        if len(tokens) >= cfg.dup_min_tokens:
            votes: Counter[int] = Counter()
            for s in sh:
                postings = index.get(s, ())
                if len(postings) <= _MAX_POSTING:
                    votes.update(postings)
            for cand, _ in votes.most_common(5):
                sim = jaccard(sh, kept_shingles[cand])
                if sim >= cfg.dup_jaccard:
                    match = (sim, kept_ids[cand])
                    break
        if match:
            drops[post.post_id] = DropDecision(
                post.post_id,
                "duplicate",
                "near_duplicate",
                score=round(match[0], 3),
                detail=f"copy_of={match[1]}",
            )
            continue
        exact[norm] = post.post_id
        idx = len(kept_ids)
        kept_ids.append(post.post_id)
        kept_shingles.append(sh)
        for s in sh:
            index[s].append(idx)
    return drops


FILTER_TOOLS: dict[str, FilterTool] = {
    "relevance": FilterTool(
        "relevance",
        "On-topic (tracked ticker or keyword), English, enough content words.",
        relevance_filter,
    ),
    "spam": FilterTool(
        "spam",
        "Additive rule score: cashtag stuffing, link spam, promo phrases, shouting.",
        spam_filter,
    ),
    "bot": FilterTool(
        "bot",
        "Author behaviour in the batch: posting rate, templated text, link-only posts.",
        bot_filter,
    ),
    "duplicate": FilterTool(
        "duplicate",
        "Earliest copy wins; exact and near duplicates (shingle Jaccard) are dropped.",
        duplicate_filter,
    ),
}
