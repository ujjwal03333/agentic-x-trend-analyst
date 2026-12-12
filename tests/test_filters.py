from dataclasses import replace

from tests.conftest import distinct_text, make_post
from x_trend_analyst.agent.tools import (
    author_features,
    bot_filter,
    duplicate_filter,
    relevance_filter,
    spam_filter,
    spam_score,
)
from x_trend_analyst.config import AgentConfig
from x_trend_analyst.models import UNKNOWN_AUTHOR

CFG = AgentConfig()


def test_relevance_keeps_on_topic_and_explains_each_drop():
    posts = [
        make_post("ok", "Tesla deliveries look strong this quarter $TSLA"),
        make_post("off", "Great weather and coffee this morning in Berlin today"),
        make_post("short", "$TSLA up"),
        make_post("alias", "Shorts are getting squeezed hard today $TSLAQ", ticker=None),
        make_post("kw", "Apple unveils a new streaming service tonight"),
    ]
    drops = relevance_filter(posts, CFG)
    assert drops["off"].reason == "no_tracked_entity"
    assert drops["short"].reason == "too_short"
    assert set(drops) == {"off", "short"}  # TSLAQ alias and plain keyword stay


def test_relevance_drops_non_english():
    post = make_post("ru", "Tesla акции растут сегодня очень сильно рынок падает $TSLA")
    assert relevance_filter([post], CFG)["ru"].reason == "non_english"


def test_spam_score_rules_are_additive_and_named():
    stuffing = "Watching these names for entries " + " ".join(f"$T{c}" for c in "ABCDEFGHI")
    score, fired = spam_score(stuffing)
    assert fired == ["cashtag_stuffing"] and score == 3.0
    promo, fired = spam_score("Join our VIP room, free trial! https://a.co https://b.co $TSLA")
    assert {"promo_phrase", "url_heavy"} <= set(fired) and promo >= 3.5


def test_spam_filter_uses_threshold_and_keeps_normal_posts():
    spam = make_post("s", "BUY NOW free trial join us VIP https://a.co https://b.co $TSLA")
    ham = make_post("h", "Tesla margins are interesting this quarter $TSLA https://a.co")
    drops = spam_filter([spam, ham], CFG)
    assert list(drops) == ["s"] and drops["s"].reason.startswith("spam:")


def test_bot_filter_flags_templated_author_but_not_a_varied_one():
    # Two templates, six posts each: no single skeleton reaches the feed-template count, so
    # only the author-level "templated" rule can catch this account.
    bot = [
        make_post(
            f"b{i}",
            f"{'Wondering about risks of' if i % 2 else 'Heads up on volatility for'} $TSLA "
            f"the number is {i}.5% today",
            author="botty",
            day=f"2019-02-{1 + i % 5:02d}",
        )
        for i in range(12)
    ]
    human = [
        make_post(f"h{i}", distinct_text(i), author="human", day=f"2019-02-{1 + i % 5:02d}")
        for i in range(12)
    ]
    drops = bot_filter(bot + human, CFG)
    assert {p.post_id for p in bot} == set(drops)
    assert drops["b0"].reason == "bot:templated"
    assert "author=botty" in drops["b0"].detail


def test_bot_filter_catches_authorless_feed_templates_and_spares_unknown_humans():
    feed = [
        make_post(
            f"f{i}",
            f"Average sentiment (Twitter 6H): $AMD: 0.{i}(8) $GOOG: 0.4({i}) $FB",
            author=UNKNOWN_AUTHOR,
        )
        for i in range(12)
    ]
    humans = [make_post(f"u{i}", distinct_text(i), author=UNKNOWN_AUTHOR) for i in range(12)]
    drops = bot_filter(feed + humans, CFG)
    assert {p.post_id for p in feed} == set(drops)
    assert all(d.reason == "bot:feed_template" for d in drops.values())


def test_bot_needs_enough_posts_to_judge_an_author():
    few = [
        make_post(f"x{i}", f"same words every time number {i}", author="quiet") for i in range(4)
    ]
    assert bot_filter(few, CFG) == {}
    # The same posts are flagged once the evidence requirement is lowered.
    assert len(bot_filter(few, replace(CFG, bot_min_posts=3))) == 4
    assert author_features(few)["templated_share"] == 1.0


def test_duplicate_filter_keeps_earliest_and_links_to_it():
    original = make_post(
        "a", "Apple announces streaming service and a credit card today $AAPL", day="2019-03-25"
    )
    copy = make_post(
        "b",
        "RT @x: Apple announces streaming service and a credit card today! $AAPL",
        day="2019-03-26",
        author="bob",
    )
    near = make_post(
        "c",
        "Apple announces streaming service and a credit card today $AAPL wow",
        day="2019-03-27",
        author="carol",
    )
    other = make_post("d", distinct_text(5), day="2019-03-27")
    drops = duplicate_filter([copy, other, near, original], CFG)  # input order is irrelevant
    assert set(drops) == {"b", "c"}
    assert drops["b"].reason == "exact_duplicate" and "copy_of=a" in drops["b"].detail
    assert drops["c"].reason == "near_duplicate" and drops["c"].score >= CFG.dup_jaccard
