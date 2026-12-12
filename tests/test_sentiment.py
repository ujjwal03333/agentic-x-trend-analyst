import math

from tests.conftest import ROOT
from x_trend_analyst.evaluate import evaluate
from x_trend_analyst.sentiment import score_text


def test_bullish_and_bearish_words_set_the_label():
    assert score_text("Great quarter, strong growth, bullish $TSLA").label == "bullish"
    assert score_text("Terrible guidance, shares plunge, bearish $TSLA").label == "bearish"


def test_plain_text_is_neutral():
    assert score_text("Tesla reports earnings on Wednesday afternoon").label == "neutral"


def test_negation_flips_and_damps():
    plain = score_text("this is good")
    negated = score_text("this is not good")
    assert plain.score > 0 > negated.score
    assert abs(negated.score) < abs(plain.score)


def test_intensifier_increases_and_softener_decreases():
    base = score_text("good results").score
    assert score_text("very good results").score > base
    assert score_text("slightly good results").score < base


def test_phrases_and_emojis_count():
    assert score_text("this goes to the moon").label == "bullish"
    assert score_text("big sell off today 📉").label == "bearish"


def test_compound_is_bounded_and_monotonic():
    strong = score_text("bullish bullish bullish amazing fantastic record surge soar rocket")
    weak = score_text("good")
    assert -1 <= weak.compound < strong.compound < 1
    assert math.isclose(score_text("").compound, 0.0)


def test_cashtags_do_not_leak_into_sentiment():
    # "$LOSS" must be ignored as a ticker, not read as the word 'loss'.
    assert score_text("$LOSS $DROP").label == "neutral"


def test_evaluate_reports_metrics_on_labelled_file(tmp_path):
    path = tmp_path / "labels.csv"
    path.write_text(
        "text,label\nstrong rally bullish,1\nplunge and crash,0\nreports on monday,2\n"
        "weak miss downgrade,0\nupgrade beat surge,1\n",
        encoding="utf-8",
    )
    result = evaluate(path)
    assert result["n"] == 5 and result["accuracy"] == 1.0 and result["macro_f1"] == 1.0
    assert result["majority_baseline"]["accuracy"] == 0.4


def test_committed_validation_set_beats_majority_baseline():
    result = evaluate(ROOT / "data" / "sentiment_validation.csv")
    assert result["accuracy"] > result["majority_baseline"]["accuracy"]
    assert result["macro_f1"] > 0.5
