from x_trend_analyst.text import (
    bigrams,
    cashtags,
    content_tokens,
    hashtags,
    jaccard,
    normalize_for_dedup,
    shingles,
    skeleton,
    tokenize,
)


def test_cashtags_and_hashtags_are_extracted_even_when_glued():
    text = "Which pig squeals louder today?$TSLA$TSLAQ$FB #Tesla #model3"
    assert cashtags(text) == ["TSLA", "TSLAQ", "FB"]
    assert hashtags(text) == ["tesla", "model3"]


def test_tokenize_drops_urls_mentions_and_cashtags_but_keeps_hashtags():
    tokens = tokenize("@elon Great news $TSLA https://t.co/x #Autopilot works")
    assert tokens == ["great", "news", "#autopilot", "works"]


def test_content_tokens_remove_stopwords_and_numbers():
    assert content_tokens("This is the 300 price of the stock") == ["price", "stock"]


def test_normalize_for_dedup_ignores_rt_urls_and_punctuation():
    a = normalize_for_dedup("RT @bob: Big NEWS!!! https://t.co/a")
    b = normalize_for_dedup("big news")
    assert a == b == "big news"


def test_skeleton_masks_numbers_and_tickers():
    one = skeleton("$AAPL price 310.5 up 1.2%")
    two = skeleton("$TSLA price 99 up 7%")
    assert one == two


def test_shingles_and_jaccard():
    a = shingles(["one", "two", "three", "four", "five"])
    b = shingles(["one", "two", "three", "four", "six"])
    assert jaccard(a, a) == 1.0
    assert 0 < jaccard(a, b) < 1
    assert jaccard(frozenset(), a) == 0.0


def test_bigrams_skip_stopwords():
    assert bigrams(["apple", "tv", "is", "new"]) == ["apple tv"]
