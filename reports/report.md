# X trend analysis report

Source: **sample CSV (sample_tweets.csv)** | posts loaded: **20,000** | kept: **17,771** (88.9%) | window: 2019-01-01 to 2019-03-31 | brief written by: **mock** (mock, no language model)

## Brief

_Mock summariser (deterministic template over computed facts, no language model)._

- **Volume.** 17,771 of 20,000 posts (88.9%) passed the agent's filters, spread over 90 days (2019-01-01 to 2019-03-31). The strongest spike was 2019-01-30 with 541 posts against a trailing median of 172.5 (robust z = 4.01).
- **Sentiment.** 23.0% bullish, 55.9% neutral and 21.1% bearish (net +1.9 points). The most bullish ticker was MSFT (net +25.6) and the most bearish was TSLA (net -4.0). In the last 14 days net sentiment was +6.4 points against +0.9 before.
- **Emerging topics.** Since 2019-03-18 the terms rising fastest against the earlier baseline were 'card' (z = 7.94), 'judge' (z = 7.4), 'tv' (z = 6.38), 'credit card' (z = 5.7).
  - Most engaged post on 'card' (48 engagement): "A new kind of credit card??? Created by #Apple and not a bank??? It literally says issued by Goldman Sachs Bank... $AAPL #AppleEvent"
- **Accounts.** @TESLAcharts led on engagement with 13,356 across 144 posts (6.33% of all engagement). The ten most engaged accounts together hold 28.9% of it, so attention is concentrated in a few voices.
- **Caveat.** Filters removed 2,229 posts; sentiment is a lexicon baseline (macro-F1 0.633 on a labelled set), so treat shares as indicative, not exact.

## What the agent filtered

| stage | dropped | remaining |
|---|---|---|
| loaded | - | 20,000 |
| relevance | 883 | 19,117 |
| spam | 1,185 | 17,932 |
| bot | 124 | 17,808 |
| duplicate | 37 | 17,771 |

Top drop reasons: spam:cashtag_stuffing (686), too_short (632), spam:cashtag_stuffing+shouting (280), no_tracked_entity (250), spam:cashtag_stuffing+hashtag_stuffing (182), bot:feed_template (95)

![funnel](filter_funnel.png)

## Volume over time

| spike day | posts | trailing median | robust z |
|---|---|---|---|
| 2019-01-30 | 541 | 172.5 | 4.01 |

![volume](volume_sentiment.png)

## Sentiment

Overall: 23.0% bullish (95% CI 22.3-23.6), 55.9% neutral, 21.1% bearish (95% CI 20.5-21.7). Recent window net +6.4 pts vs baseline +0.9 pts.

| ticker | posts | bullish % | neutral % | bearish % | net pts |
|---|---|---|---|---|---|
| AAPL | 3,686 | 26.9 | 52.5 | 20.6 | +6.3 |
| AMZN | 2,397 | 28.2 | 53.8 | 17.9 | +10.3 |
| GOOG | 987 | 28.3 | 58.1 | 13.7 | +14.6 |
| MSFT | 442 | 36.9 | 51.8 | 11.3 | +25.6 |
| TSLA | 10,259 | 19.2 | 57.7 | 23.2 | -4.0 |

![sentiment](sentiment_distribution.png)

## Emerging terms

Recent window: 2019-03-18 to 2019-03-31 (2,951 posts) vs 14,820 earlier posts.

| term | z | recent posts | baseline posts | per 1k recent | per 1k baseline |
|---|---|---|---|---|---|
| card | 7.94 | 34 | 14 | 11.5 | 0.9 |
| judge | 7.4 | 33 | 22 | 11.2 | 1.5 |
| tv | 6.38 | 32 | 34 | 10.8 | 2.3 |
| credit card | 5.7 | 18 | 9 | 6.1 | 0.6 |
| q1 | 5.54 | 52 | 104 | 17.6 | 7.0 |
| nathan | 5.33 | 20 | 2 | 6.8 | 0.1 |
| streaming | 5.24 | 26 | 34 | 8.8 | 2.3 |
| contempt | 5.15 | 22 | 25 | 7.5 | 1.7 |
| deliver | 4.93 | 23 | 30 | 7.8 | 2.0 |
| google | 4.84 | 54 | 126 | 18.3 | 8.5 |

![terms](emerging_terms.png)

## Hashtags

| hashtag | posts | per 1k recent | per 1k baseline |
|---|---|---|---|
| #tesla | 461 | 33.2 | 24.5 |
| #stocks | 149 | 6.8 | 8.7 |
| #apple | 138 | 7.1 | 7.9 |
| #model3 | 101 | 6.1 | 5.6 |
| #elliottwave | 94 | 4.4 | 5.5 |
| #amazon | 67 | 1.4 | 4.3 |
| #china | 65 | 4.7 | 3.4 |
| #stockmarket | 54 | 1.4 | 3.4 |
| #trading | 51 | 3.0 | 2.8 |
| #modely | 50 | 2.7 | 2.8 |

## Top accounts by engagement

Engagement = likes + 2 x retweets + 3 x replies. 4,548 accounts; the ten most engaged hold 28.9% of 211,068 total engagement. Ranked accounts have at least 3 kept posts.

| account | posts | total engagement | per post | best post | share % |
|---|---|---|---|---|---|
| TESLAcharts | 144 | 13,356 | 92.8 | 544 | 6.33 |
| GerberKawasaki | 59 | 10,899 | 184.7 | 878 | 5.16 |
| vincent13031925 | 39 | 7,916 | 203.0 | 1289 | 3.75 |
| PlugInFUD | 223 | 7,234 | 32.4 | 321 | 3.43 |
| Polixenes13 | 153 | 4,401 | 28.8 | 194 | 2.09 |
| evdefender | 185 | 3,883 | 21.0 | 216 | 1.84 |
| QTRResearch | 22 | 3,568 | 162.2 | 490 | 1.69 |
| orthereaboot | 84 | 3,482 | 41.5 | 491 | 1.65 |
| ValueAnalyst1 | 66 | 3,330 | 50.5 | 369 | 1.58 |
| markbspiegel | 54 | 2,983 | 55.2 | 250 | 1.41 |

## Checks

| check | result | detail |
|---|---|---|
| accounting | pass | loaded 20000 = kept 17771 + dropped 2229 |
| retention_band | pass | retention 88.9% is inside [30%, 97%] |
| minimum_posts | pass | 17771 kept posts, need at least 200 for trend statistics |
| calendar_gaps | pass | no empty days in the window |
| summary_grounding | pass | every number in the template brief appears in the facts |

Re-planned during the run: no. Step-by-step log: run_trace.json. Every dropped post: decisions.csv.
