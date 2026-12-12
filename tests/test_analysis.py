import pandas as pd

from tests.conftest import make_post
from x_trend_analyst.analysis import (
    build_frame,
    daily_volume,
    detect_spikes,
    emerging_terms,
    log_odds_z,
    top_accounts,
    wilson_interval,
)
from x_trend_analyst.config import AgentConfig
from x_trend_analyst.models import UNKNOWN_AUTHOR
from x_trend_analyst.sentiment import score_text

CFG = AgentConfig()


def _frame(posts):
    return build_frame(posts, {p.post_id: score_text(p.text) for p in posts})


def test_wilson_interval_contains_estimate_and_narrows_with_n():
    low, high = wilson_interval(30, 100)
    assert low < 30 < high
    narrow = wilson_interval(3000, 10000)
    assert (narrow[1] - narrow[0]) < (high - low)
    assert wilson_interval(0, 0) == (0.0, 0.0)


def test_log_odds_prefers_well_supported_terms_over_rare_flukes():
    prior_total = 500
    common = log_odds_z(80, 3000, 30, 12000, prior=1.0, prior_total=prior_total)
    fluke = log_odds_z(3, 3000, 0, 12000, prior=0.05, prior_total=prior_total)
    assert common > fluke > 0
    assert log_odds_z(30, 3000, 80, 3000, prior=1.0, prior_total=prior_total) < 0


def test_emerging_terms_finds_the_planted_burst(small_batch):
    frame = _frame(small_batch)
    start = frame["day"].max() - pd.Timedelta(days=11)
    terms = emerging_terms(frame, start, CFG)
    names = [t["term"] for t in terms]
    assert "recall" in names or "recall news" in names
    top = terms[0]
    assert top["recent_count"] >= CFG.emerging_min_count and top["z"] >= CFG.emerging_z
    assert top["example_post"]


def test_detect_spikes_flags_one_day_and_ignores_normal_wobble():
    days = pd.date_range("2019-02-01", periods=30, freq="D")
    volume = pd.Series([100 + (i % 5) * 3 for i in range(30)], index=days, dtype=float)
    assert detect_spikes(volume, 14, 3.5) == []
    volume.iloc[22] = 400
    spikes = detect_spikes(volume, 14, 3.5)
    assert [s["day"] for s in spikes] == ["2019-02-23"]
    assert spikes[0]["posts"] == 400


def test_daily_volume_has_no_gaps_and_counts_raw_vs_kept():
    posts = [
        make_post("1", day="2019-02-01"),
        make_post("2", day="2019-02-04"),
        make_post("3", day="2019-02-04"),
    ]
    frame = _frame(posts[:2])
    daily = daily_volume(posts, frame)
    assert len(daily) == 4
    assert daily["raw"].tolist() == [1, 0, 0, 2]
    assert daily["kept"].tolist() == [1, 0, 0, 1]


def test_top_accounts_rank_by_total_engagement_and_skip_unknown_authors():
    posts = [
        make_post("1", author="big", likes=100, retweets=10, replies=5),
        make_post("2", author="big", likes=10),
        make_post("3", author="big", likes=1),
        make_post("4", author="small", likes=5),
        make_post("5", author="small", likes=5),
        make_post("6", author="small", likes=5),
        make_post("7", author=UNKNOWN_AUTHOR, likes=10_000),
    ]
    result = top_accounts(_frame(posts), CFG)
    assert [r["author"] for r in result["ranked"]] == ["big", "small"]
    assert result["ranked"][0]["total_engagement"] == 100 + 20 + 15 + 10 + 1
    assert result["accounts"] == 2  # the unknown-author post is excluded
