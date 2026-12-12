"""Quantified insights over the posts that survived the agent's filters.

Everything here is plain pandas / Python so each statistic can be explained:
  * volume: daily counts, a trailing-median robust z-score for spikes
  * sentiment: label shares with Wilson 95% intervals, per ticker and recent-vs-baseline
  * emerging terms: log-odds ratio with an informative Dirichlet prior (Monroe et al., 2008)
  * accounts: engagement totals and concentration
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import pandas as pd

from x_trend_analyst.config import TICKER_ALIASES, AgentConfig
from x_trend_analyst.models import UNKNOWN_AUTHOR, Post
from x_trend_analyst.sentiment import LABELS, SentimentResult
from x_trend_analyst.text import bigrams, content_tokens, hashtags, tokenize

_PRIOR_STRENGTH = 500.0  # total pseudo-counts of the Dirichlet prior in the log-odds test


@dataclass(slots=True)
class Analysis:
    """All outputs of the analysis stage. 'daily' feeds the charts; the rest feeds the report."""

    daily: pd.DataFrame
    windows: dict[str, Any]
    spikes: list[dict[str, Any]]
    sentiment: dict[str, Any]
    terms: list[dict[str, Any]]
    hashtags: list[dict[str, Any]]
    accounts: dict[str, Any]
    tickers: list[dict[str, Any]]


# ------------------------------------------------------------------------------ frame
def build_frame(posts: Sequence[Post], sentiments: dict[str, SentimentResult]) -> pd.DataFrame:
    """One row per kept post, with its sentiment attached."""
    rows = []
    for p in posts:
        s = sentiments[p.post_id]
        ticker = TICKER_ALIASES.get(p.ticker or "", p.ticker) or "OTHER"
        rows.append(
            {
                "post_id": p.post_id,
                "author": p.author,
                "day": pd.Timestamp(p.day),
                "text": p.text,
                "ticker": ticker,
                "likes": p.likes,
                "retweets": p.retweets,
                "replies": p.replies,
                "engagement": p.engagement,
                "compound": s.compound,
                "label": s.label,
            }
        )
    return pd.DataFrame(rows)


def split_windows(frame: pd.DataFrame, recent_days: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Return (first day of the recent window, last day). Everything earlier is the baseline."""
    last = frame["day"].max()
    return last - pd.Timedelta(days=recent_days - 1), last


# ----------------------------------------------------------------------------- volume
def daily_volume(all_posts: Sequence[Post], frame: pd.DataFrame) -> pd.DataFrame:
    """Daily raw and kept counts plus a 7-day net sentiment, on a gap-free calendar."""
    days = pd.date_range(min(p.day for p in all_posts), max(p.day for p in all_posts), freq="D")
    raw = pd.Series([p.day for p in all_posts]).value_counts()
    raw.index = pd.to_datetime(raw.index)
    out = pd.DataFrame(index=days)
    out["raw"] = raw.reindex(days, fill_value=0)
    out["kept"] = frame.groupby("day").size().reindex(days, fill_value=0)
    out["kept_7d"] = out["kept"].rolling(7, min_periods=1).mean()
    bull = (frame["label"] == "bullish").groupby(frame["day"]).sum().reindex(days, fill_value=0)
    bear = (frame["label"] == "bearish").groupby(frame["day"]).sum().reindex(days, fill_value=0)
    total7 = out["kept"].rolling(7, min_periods=1).sum()
    out["net_sentiment_7d"] = (
        (bull.rolling(7, min_periods=1).sum() - bear.rolling(7, min_periods=1).sum())
        / total7.where(total7 > 0)
        * 100
    )
    out.index.name = "day"
    return out


def detect_spikes(kept: pd.Series, lookback: int, z_threshold: float) -> list[dict[str, Any]]:
    """Days whose volume sits far above the trailing median.

    z = (x - median(prev N days)) / (1.4826 * MAD(prev N days)), with the scale floored at 1.
    The first 7 days are used as warm-up, so the earliest days are judged on a shorter history.
    A spike also has to be at least 30% above that median, so quiet weeks do not trigger it.
    """
    values = kept.to_numpy(dtype=float)
    spikes: list[dict[str, Any]] = []
    for i in range(min(7, lookback), len(values)):
        prev = pd.Series(values[max(0, i - lookback) : i])
        median = float(prev.median())
        mad = float((prev - median).abs().median())
        scale = max(1.4826 * mad, 1.0)
        z = (values[i] - median) / scale
        if z >= z_threshold and values[i] >= 1.3 * median:
            spikes.append(
                {
                    "day": kept.index[i].strftime("%Y-%m-%d"),
                    "posts": int(values[i]),
                    "baseline_median": round(median, 1),
                    "robust_z": round(z, 2),
                }
            )
    return sorted(spikes, key=lambda s: -s["robust_z"])


# -------------------------------------------------------------------------- sentiment
def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion, in percent."""
    if n == 0:
        return 0.0, 0.0
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return round(100 * (centre - half), 1), round(100 * (centre + half), 1)


def _distribution(labels: pd.Series) -> dict[str, Any]:
    n = len(labels)
    out: dict[str, Any] = {"n": n}
    for label in LABELS:
        count = int((labels == label).sum())
        low, high = wilson_interval(count, n)
        out[label] = {
            "count": count,
            "pct": round(100 * count / n, 1) if n else 0.0,
            "ci95": [low, high],
        }
    out["net_pct_points"] = round(out["bullish"]["pct"] - out["bearish"]["pct"], 1)
    return out


def _two_proportion_z(k1: int, n1: int, k2: int, n2: int) -> float:
    if n1 == 0 or n2 == 0:
        return 0.0
    pooled = (k1 + k2) / (n1 + n2)
    se = math.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2))
    return 0.0 if se == 0 else (k1 / n1 - k2 / n2) / se


def sentiment_summary(frame: pd.DataFrame, recent_start: pd.Timestamp) -> dict[str, Any]:
    """Overall, per-ticker and recent-vs-baseline sentiment distributions."""
    recent = frame[frame["day"] >= recent_start]
    base = frame[frame["day"] < recent_start]
    bull_r, bull_b = (
        int((recent["label"] == "bullish").sum()),
        int((base["label"] == "bullish").sum()),
    )
    bear_r, bear_b = (
        int((recent["label"] == "bearish").sum()),
        int((base["label"] == "bearish").sum()),
    )
    return {
        "overall": _distribution(frame["label"]),
        "mean_compound": round(float(frame["compound"].mean()), 3),
        "by_ticker": {t: _distribution(g["label"]) for t, g in sorted(frame.groupby("ticker"))},
        "recent": _distribution(recent["label"]),
        "baseline": _distribution(base["label"]),
        "bullish_share_shift_z": round(
            _two_proportion_z(bull_r, len(recent), bull_b, len(base)), 2
        ),
        "bearish_share_shift_z": round(
            _two_proportion_z(bear_r, len(recent), bear_b, len(base)), 2
        ),
    }


# ------------------------------------------------------------------------------ terms
def _post_terms(text: str) -> set[str]:
    """Distinct content words, adjacent word pairs and hashtags of one post."""
    return set(content_tokens(text)) | set(bigrams(tokenize(text)))


def log_odds_z(y1: int, n1: int, y2: int, n2: int, prior: float, prior_total: float) -> float:
    """z-score of the log-odds ratio of one term between groups 1 and 2.

    Monroe, Colaresi & Quinn (2008) "Fightin' Words": the prior pseudo-count 'prior' is the term's
    share of a background corpus times 'prior_total'. It shrinks rare terms toward zero, so a
    term seen 3 times vs 0 cannot outrank a term seen 80 times vs 30.
    """
    a1 = y1 + prior
    a2 = y2 + prior
    delta = math.log(a1 / (n1 + prior_total - a1)) - math.log(a2 / (n2 + prior_total - a2))
    variance = 1.0 / a1 + 1.0 / a2
    return delta / math.sqrt(variance)


def emerging_terms(
    frame: pd.DataFrame, recent_start: pd.Timestamp, cfg: AgentConfig
) -> list[dict[str, Any]]:
    """Terms (words, bigrams, hashtags) over-represented in the recent window vs the baseline."""
    recent_counts: Counter[str] = Counter()
    base_counts: Counter[str] = Counter()
    per_post: list[tuple[int, set[str]]] = []
    is_recent = (frame["day"] >= recent_start).tolist()
    for idx, text in enumerate(frame["text"].tolist()):
        terms = _post_terms(text)
        per_post.append((idx, terms))
        (recent_counts if is_recent[idx] else base_counts).update(terms)
    n_recent_posts = sum(is_recent)
    n_base_posts = len(is_recent) - n_recent_posts
    if n_recent_posts == 0 or n_base_posts == 0:
        return []
    n1 = sum(recent_counts.values())
    n2 = sum(base_counts.values())
    total = n1 + n2

    scored: list[dict[str, Any]] = []
    for term, y1 in recent_counts.items():
        if y1 < cfg.emerging_min_count:
            continue
        y2 = base_counts.get(term, 0)
        prior = _PRIOR_STRENGTH * (y1 + y2) / total
        z = log_odds_z(y1, n1, y2, n2, prior, _PRIOR_STRENGTH)
        if z >= cfg.emerging_z:
            scored.append(
                {
                    "term": term,
                    "z": round(z, 2),
                    "recent_count": y1,
                    "baseline_count": y2,
                    "recent_per_1k_posts": round(1000 * y1 / n_recent_posts, 1),
                    "baseline_per_1k_posts": round(1000 * y2 / n_base_posts, 1),
                }
            )
    scored.sort(key=lambda r: -r["z"])
    # Drop a single word when a listed bigram already contains it with a higher z.
    chosen: list[dict[str, Any]] = []
    for row in scored:
        word = row["term"]
        if " " not in word and any(word in c["term"].split() for c in chosen):
            continue
        chosen.append(row)
        if len(chosen) >= cfg.top_k:
            break
    # Attach the most engaged recent post that contains each term, as grounding evidence.
    for row in chosen:
        best_idx, best_eng = -1, -1
        for idx, terms in per_post:
            if is_recent[idx] and row["term"] in terms and frame["engagement"].iat[idx] > best_eng:
                best_idx, best_eng = idx, int(frame["engagement"].iat[idx])
        row["example_post"] = " ".join(str(frame["text"].iat[best_idx]).split())[:220]
        row["example_engagement"] = best_eng
    return chosen


def hashtag_trends(
    frame: pd.DataFrame, recent_start: pd.Timestamp, top_k: int
) -> list[dict[str, Any]]:
    """Most used hashtags, with how often they appear per 1,000 posts recently vs before."""
    recent_mask = (frame["day"] >= recent_start).tolist()
    counts: Counter[str] = Counter()
    recent: Counter[str] = Counter()
    for text, is_recent in zip(frame["text"].tolist(), recent_mask, strict=True):
        tags = set(hashtags(text))
        counts.update(tags)
        if is_recent:
            recent.update(tags)
    n_recent = sum(recent_mask)
    n_base = len(recent_mask) - n_recent
    rows = []
    for tag, total in counts.most_common(top_k):
        r = recent.get(tag, 0)
        rows.append(
            {
                "hashtag": "#" + tag,
                "posts": total,
                "recent_per_1k_posts": round(1000 * r / n_recent, 1) if n_recent else 0.0,
                "baseline_per_1k_posts": round(1000 * (total - r) / n_base, 1) if n_base else 0.0,
            }
        )
    return rows


# --------------------------------------------------------------------------- accounts
def top_accounts(frame: pd.DataFrame, cfg: AgentConfig) -> dict[str, Any]:
    """Accounts ranked by total engagement (likes + 2*retweets + 3*replies) on kept posts."""
    known = frame[frame["author"] != UNKNOWN_AUTHOR]
    grouped = known.groupby("author").agg(
        posts=("post_id", "size"),
        engagement=("engagement", "sum"),
        best_post=("engagement", "max"),
    )
    grouped["per_post"] = grouped["engagement"] / grouped["posts"]
    total = float(known["engagement"].sum())
    eligible = grouped[grouped["posts"] >= cfg.top_accounts_min_posts]
    ranked = eligible.sort_values("engagement", ascending=False).head(cfg.top_k)
    rows = [
        {
            "author": author,
            "posts": int(r.posts),
            "total_engagement": int(r.engagement),
            "engagement_per_post": round(float(r.per_post), 1),
            "best_post_engagement": int(r.best_post),
            "share_of_all_engagement_pct": round(100 * r.engagement / total, 2) if total else 0.0,
        }
        for author, r in ranked.iterrows()
    ]
    top10_share = (
        grouped["engagement"].sort_values(ascending=False).head(10).sum() / total * 100
        if total
        else 0.0
    )
    return {
        "ranked": rows,
        "accounts": len(grouped),
        "total_engagement": int(total),
        "top10_share_pct": round(float(top10_share), 1),
        "min_posts_for_ranking": cfg.top_accounts_min_posts,
    }


def ticker_breakdown(frame: pd.DataFrame, recent_start: pd.Timestamp) -> list[dict[str, Any]]:
    """Post counts per ticker, overall and in the recent window."""
    total = len(frame)
    recent = frame[frame["day"] >= recent_start]
    rows = []
    for ticker, group in frame.groupby("ticker"):
        rows.append(
            {
                "ticker": ticker,
                "posts": len(group),
                "share_pct": round(100 * len(group) / total, 1),
                "recent_posts": int((recent["ticker"] == ticker).sum()),
                "engagement": int(group["engagement"].sum()),
            }
        )
    return sorted(rows, key=lambda r: -r["posts"])


def run_analysis(all_posts: Sequence[Post], frame: pd.DataFrame, cfg: AgentConfig) -> Analysis:
    """Run every analysis tool and bundle the results."""
    recent_start, last = split_windows(frame, cfg.recent_days)
    daily = daily_volume(all_posts, frame)
    return Analysis(
        daily=daily,
        windows={
            "recent_start": recent_start.strftime("%Y-%m-%d"),
            "recent_end": last.strftime("%Y-%m-%d"),
            "recent_posts": int((frame["day"] >= recent_start).sum()),
            "baseline_posts": int((frame["day"] < recent_start).sum()),
            "first_day": daily.index.min().strftime("%Y-%m-%d"),
            "days": len(daily),
        },
        spikes=detect_spikes(daily["kept"], cfg.spike_lookback_days, cfg.spike_z),
        sentiment=sentiment_summary(frame, recent_start),
        terms=emerging_terms(frame, recent_start, cfg),
        hashtags=hashtag_trends(frame, recent_start, cfg.top_k),
        accounts=top_accounts(frame, cfg),
        tickers=ticker_breakdown(frame, recent_start),
    )
