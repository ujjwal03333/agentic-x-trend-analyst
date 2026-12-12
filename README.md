# agentic-x-trend-analyst

[![CI](https://github.com/ujjwal03333/agentic-x-trend-analyst/actions/workflows/ci.yml/badge.svg)](https://github.com/ujjwal03333/agentic-x-trend-analyst/actions/workflows/ci.yml)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)
![License MIT](https://img.shields.io/badge/license-MIT-green)

An explicit, readable **agent** that takes a batch of public X (Twitter) posts, **filters out the noise** (off-topic, spam, bots, duplicates) while logging a decision for every post it drops, then measures **what is trending, how people feel and who drives it**, and hands the numbers to a pluggable **LLM** to write a short analyst brief.

It runs end to end with **no API keys and no network** (a deterministic mock writes the brief). A real model, or live X data, can be switched on with environment variables.

## The problem

Raw social data is mostly noise. In the 20,000-post sample used here, **11.1% of posts were not usable**: lists of 8+ cashtags posted for reach, price-bot feeds that repeat one template hundreds of times, one-word posts, near-copies of the same take. If you count words or sentiment on that, you are mostly measuring the bots. A trend report is only as good as the filter in front of it, and a filter you cannot audit is not worth trusting. So this project makes the filter an agent with a plan, tools, checks and a trace.

## Results from a real run

Everything below comes from running `python -m x_trend_analyst run --out reports` on the committed sample (full output in [`reports/`](reports/)).

| | |
|---|---|
| Posts loaded / kept | **20,000 / 17,771** (88.9%) |
| Dropped by relevance / spam / bot / duplicate | **883 / 1,185 / 124 / 37** |
| Window | 2019-01-01 to 2019-03-31 (90 days), tickers TSLA, AAPL, AMZN, GOOG, MSFT |
| Sentiment (kept posts) | **23.0% bullish**, 55.9% neutral, **21.1% bearish** (net +1.9 pts) |
| Most bullish / most bearish ticker | MSFT (net +25.6) / TSLA (net -4.0) |
| Volume spike | **2019-01-30**: 541 posts vs a trailing median of 172.5 (robust z = 4.01) |
| Top emerging terms (last 14 days) | **card** z=7.94, **judge** z=7.4, **tv** z=6.38, **credit card** z=5.70, **nathan** z=5.33 |
| Engagement concentration | the 10 most engaged accounts hold **28.9%** of all engagement (4,548 accounts) |
| Checks | 5 of 5 passed, no re-plan needed |

![Volume and sentiment over time](reports/volume_sentiment.png)

The one spike is 30 January 2019. Other days with large volume (for example 3 January) fall inside the 7-day warm-up the spike detector needs, so they are not scored. Public news from that date (Tesla's Q4 2018 earnings) fits the spike, but that link is context I am adding from outside the data; the pipeline itself does not know why a day spiked.

![Emerging terms](reports/emerging_terms.png)

The emerging-term list picks up real late-March stories without being told about them. "card", "tv", "credit card" and "streaming" come from Apple's 25 March event. "judge", "nathan" and "contempt" come from the SEC's contempt motion against Elon Musk and Judge Nathan. Each term in [`reports/report.md`](reports/report.md) carries the most-engaged post that contains it, so you can check the term against real text. Two examples from the run:

- *card*: "A new kind of credit card??? Created by #Apple and not a bank??? It literally says issued by Goldman Sachs Bank... $AAPL #AppleEvent"
- *nathan*: "$TSLA rallying on news that Judge Nathan could skewer Musk's nuts and roast them on an open fire by week's end"

![Sentiment by ticker](reports/sentiment_distribution.png)

Sentiment moved up late in the window: net +6.4 points in the last 14 days against +0.9 before. The drop in the bearish share (two-proportion z = -5.58) is the significant part; the rise in the bullish share is not (z = 1.04).

![Filter funnel](reports/filter_funnel.png)

### The brief (mock output, not from a language model)

This is an excerpt of what the default mock writes for this run (the full text is [`reports/report.md`](reports/report.md)). It is a template filled with computed numbers and real quoted posts, and it is labelled as mock in every output.

> _Mock summariser (deterministic template over computed facts, no language model)._
> - **Volume.** 17,771 of 20,000 posts (88.9%) passed the agent's filters, spread over 90 days (2019-01-01 to 2019-03-31). The strongest spike was 2019-01-30 with 541 posts against a trailing median of 172.5 (robust z = 4.01).
> - **Sentiment.** 23.0% bullish, 55.9% neutral and 21.1% bearish (net +1.9 points). The most bullish ticker was MSFT (net +25.6) and the most bearish was TSLA (net -4.0). In the last 14 days net sentiment was +6.4 points against +0.9 before.
> - **Emerging topics.** Since 2019-03-18 the terms rising fastest against the earlier baseline were 'card' (z = 7.94), 'judge' (z = 7.4), 'tv' (z = 6.38), 'credit card' (z = 5.7).
> - **Accounts.** @TESLAcharts led on engagement with 13,356 across 144 posts (6.33% of all engagement). The ten most engaged accounts together hold 28.9% of it, so attention is concentrated in a few voices.

No output from a real language model is shown anywhere in this repository, because none was produced during development. The OpenAI-compatible and Ollama adapters are tested only against fake HTTP transports.

## Architecture

```mermaid
flowchart TD
    SRC[("Sample CSV (default)<br/>or X API v2 recent search")] --> LOAD[load_posts]
    LOAD --> F1[filter_relevance]
    F1 --> F2[filter_spam]
    F2 --> F3[filter_bot]
    F3 --> F4[filter_duplicate]
    F1 -. every drop .-> LOG[(decisions.csv)]
    F2 -. every drop .-> LOG
    F3 -. every drop .-> LOG
    F4 -. every drop .-> LOG
    F4 --> CHK{check_filters<br/>accounting, retention band,<br/>minimum posts}
    CHK -- "kept below 30%" --> RELAX[relax thresholds once] --> F1
    CHK -- ok --> SENT[score_sentiment<br/>lexicon]
    SENT --> TRENDS[analyze_trends<br/>volume, terms, hashtags, accounts]
    TRENDS --> BRIEF[write_brief<br/>LLM interface]
    BRIEF --> CG{check_brief<br/>numbers grounded in facts?}
    CG --> REPORT[write_report<br/>report.md and .json, 4 charts, run_trace.json]
    LLM1[Mock - default] -.-> BRIEF
    LLM2[OpenAI-compatible - optional] -.-> BRIEF
    LLM3[Ollama - optional] -.-> BRIEF
```

The plan is a tuple of typed `Step` objects ([`agent/runner.py`](src/x_trend_analyst/agent/runner.py)); print it with `python -m x_trend_analyst plan`. There is no framework and no model choosing the next step. The agent's only branch is the re-plan rule, which keeps behaviour reproducible. The language model has one job: writing the brief.

## How it works, step by step

1. **load_posts.** Reads the sample CSV (or X API v2 when asked) into a typed `Post` record.
2. **filter_relevance.** Keeps posts that mention a tracked cashtag (`$TSLAQ` counts as Tesla, `$GOOGL` as Google) or a keyword such as "iphone" or "autopilot", are mostly English and have at least two content words. Drops: 632 too short, 250 no tracked entity, 1 non-English.
3. **filter_spam.** An additive rule score: 8+ distinct cashtags = 3.0 (5+ = 2.0), 3+ links = 2.5, promo phrases ("join", "free trial", "VIP"...) = 2.0, 5+ hashtags = 1.5, shouting = 1.0. A score of 3.0 or more drops the post and the fired rules are written into the reason. In this sample 1,185 posts were dropped, nearly all for cashtag stuffing.
4. **filter_bot.** Two behavioural rules on the batch. A *feed template* is the same masked 8-word skeleton (numbers and tickers replaced) posted 10 or more times by anyone; it also catches feeds with no author in the data (95 posts, for example "Average sentiment (Twitter 6H): $AMD: 0.43(18)..."). An *automated author* has 10+ posts and a templated share of 50% or more (29 posts). This is a heuristic on one batch, not account metadata.
5. **filter_duplicate.** Earliest copy wins. Exact matches after normalising (case, links, @mentions, "RT") and near matches (Jaccard similarity of word 3-gram shingles of at least 0.8, found through an inverted index) are dropped, with the original's id logged. 3 exact and 34 near duplicates.
6. **check_filters.** Verifies that loaded = kept + dropped, that retention is inside 30–97%, and that at least 200 posts remain. If retention falls below 30% the agent relaxes its thresholds once and re-runs the filters (this path is covered by a test with planted data; it did not trigger on the real sample).
7. **score_sentiment.** The method below.
8. **analyze_trends.** Daily volume with spike detection, sentiment shares with Wilson intervals, emerging terms, hashtags, top accounts.
9. **write_brief.** The facts are serialised to JSON and given to the LLM interface with an instruction to use only those numbers.
10. **check_brief.** Every number in the brief must appear in the facts (small whole numbers are allowed). A miss is recorded as a warning in the report.
11. **write_report.** `report.md`, `report.json` (deterministic), `decisions.csv`, four charts and `run_trace.json` (step timings; varies per run).

## Statistics, and why these ones

| Insight | Method | Why |
|---|---|---|
| Spike days | Robust z-score of daily volume against the median and MAD of the previous 14 days (at least 7), floor on the scale, and at least 30% above the median | Volume is skewed and has a weekly cycle; a mean and standard deviation would be dragged by earlier spikes |
| Sentiment shares | Share of kept posts per label with a 95% Wilson interval; recent vs baseline compared with a two-proportion z-test | Honest uncertainty on a proportion; Wilson behaves at small n |
| Emerging terms | Log-odds ratio with an informative Dirichlet prior (Monroe, Colaresi and Quinn, 2008), counted once per post, words plus bigrams plus hashtags, minimum 8 recent posts, z of at least 3.0 | Plain frequency ratios reward rare words seen 3 times against 0; the prior shrinks them so a term seen 54 vs 126 times cannot be outranked by a fluke |
| Top accounts | Engagement = likes + 2 x retweets + 3 x replies, summed over kept posts, at least 3 posts to be ranked, plus the top-10 share | The weights are a convention, not a measurement. The concentration figure matters more than the ranking |

### Sentiment method

A transparent lexicon score, not a model. Known bullish and bearish words, phrases ("all time high", "sell off") and emojis carry weights; a negation word in the previous three tokens flips and damps a word (x -0.74); intensifiers scale by 1.35, softeners by 0.6; the sum is squashed with s / sqrt(s^2 + 15); the label threshold is ±0.15. The threshold and some terms were chosen using the **training** split of a labelled finance-tweet dataset, never the validation split.

Checked on the validation split of [zeroshot/twitter-financial-news-sentiment](https://huggingface.co/datasets/zeroshot/twitter-financial-news-sentiment) (MIT, 2,388 labelled tweets), see [`reports/sentiment_validation.json`](reports/sentiment_validation.json):

| | Accuracy | Macro-F1 |
|---|---|---|
| This lexicon | **0.702** | **0.633** |
| Always predict "neutral" | 0.656 | 0.264 (derived: neutral F1 only) |

Per class F1: bullish 0.594, neutral 0.781, bearish 0.525. That is a modest baseline. Those labelled tweets are finance *news* posts, a different register from retail-investor chatter, so the score is a sanity check on the method and not a guarantee for the sample analysed above. No labelled set exists for the sample itself.

## Data source and license

| Role | Dataset | License |
|---|---|---|
| Posts analysed | [mjw/stock_market_tweets](https://huggingface.co/datasets/mjw/stock_market_tweets) on Hugging Face: 1.7M public tweets about AAPL, AMZN, GOOG, MSFT, TSLA from 2015 to 2019 | **Apache-2.0** (as declared on the dataset card) |
| Sentiment validation | [zeroshot/twitter-financial-news-sentiment](https://huggingface.co/datasets/zeroshot/twitter-financial-news-sentiment) | **MIT** |

`data/sample_tweets.csv` is **20,000 posts drawn uniformly at random (seed 20190101) from the 144,157 tweets dated 2019-01-01 to 2019-03-31**, unedited (text, handle, date and counts as published). A uniform draw keeps the real mix of normal users, heavy posters and spam, which is what the agent has to handle. Rebuild it with `python scripts/build_sample.py` (downloads about 300 MB once). Dates are day-level only, so volume is analysed per day.

Two things to know. The dataset's license is the one its uploader declared; the posts themselves are public content from X and remain subject to X's terms, so this sample is a small research and demonstration extract, not a licence over the underlying posts. Handles are public, but if you are an author and want a post removed, open an issue and it will be deleted. Four hundred and one posts have no author in the source data; they are kept for volume and sentiment and excluded from account rankings.

## Optional: live X data

There is no X API key in this repo and none is needed. If you have one with recent-search access:

```bash
export X_BEARER_TOKEN=...            # never commit this
python -m x_trend_analyst run --source x-api --max-posts 300 --out outputs/live
```

[`x_api.py`](src/x_trend_analyst/x_api.py) calls `GET /2/tweets/search/recent`, follows pagination and maps the response to the same `Post` type. It is only used with `--source x-api`, fails with a clear message when the token is missing, and is covered by tests that inject a fake HTTP function. I have not run it against the live API.

## Pluggable LLM

`LLMClient` is a one-method protocol (`complete(system, prompt) -> str`). Choose with `--llm` or `LLM_PROVIDER`:

| Provider | Needs | Notes |
|---|---|---|
| `mock` (default) | nothing | Deterministic template over the facts; labelled "Mock summariser" everywhere |
| `openai` | `OPENAI_API_KEY`, optional `OPENAI_BASE_URL`, `OPENAI_MODEL` | Any OpenAI-compatible chat-completions server; temperature 0 |
| `ollama` | a local Ollama server, optional `OLLAMA_MODEL` | Calls `/api/chat` on `OLLAMA_HOST` |

Whatever the provider, the model only sees the computed FACTS_JSON, never raw posts, and the grounding check flags any number it adds.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt && pip install -e . --no-deps

python -m x_trend_analyst plan            # print the agent's plan
python -m x_trend_analyst run             # offline run, writes outputs/
python -m x_trend_analyst eval-sentiment  # accuracy / macro-F1 on labelled tweets
make all                                  # ruff, pytest, and a pipeline run
make report                               # regenerate the committed reports/
```

The pipeline takes a few seconds on 20,000 posts. Copy [`.env.example`](.env.example) to `.env` and export it only if you want a real LLM or live data.

### What is in reports/

| File | Contents |
|---|---|
| `report.md` / `report.json` | The brief, tables and checks; the JSON has no timestamps and is identical across runs |
| `decisions.csv` | One row per dropped post: tool, reason, score, detail and a text excerpt (2,229 rows) |
| `run_trace.json` | The plan and every step with status, timing and details |
| `*.png` | The four charts shown above |
| `sentiment_validation.json` | Validation metrics for the sentiment method |

## Layout

```
src/x_trend_analyst/
  agent/       tools.py (filters)  checks.py  runner.py (plan, steps, re-plan)  trace.py
  llm/         base.py  mock.py  openai_compat.py  ollama.py  factory.py
  analysis.py  sentiment.py  summarize.py  report.py  evaluate.py  x_api.py  data.py  cli.py
tests/         51 tests: filters, sentiment, statistics, agent, LLM adapters, X API, CLI, docs
data/          sample_tweets.csv  sentiment_validation.csv  README.md
reports/       committed output of a real run
scripts/       build_sample.py
```

## Talking points

- **Why an agent and not one script?** The plan is data, every tool has one job and one logged reason, and a check can send the run back. I can print the plan, show the trace and defend each drop.
- **Why log decisions instead of just filtering?** Because the filter is a modelling choice. `decisions.csv` lets a reviewer sample 50 drops and measure the false-positive rate themselves.
- **Why log-odds with a prior rather than "top words"?** Counts are dominated by common words and by rare flukes. The prior shrinks flukes; the z-score says how surprising a term is, not just how big.
- **Why does the LLM not compute anything?** Language models are unreliable with arithmetic. They get facts and a grounding check; the statistics are ordinary, testable code.
- **How do you know the sentiment is any good?** I do not claim it is. It beats the majority baseline on labelled data (0.702 vs 0.656 accuracy, macro-F1 0.633), it is explainable, and the interface leaves room for a real classifier.
- **What would change in production?** Stream instead of batch, an account-level feature store for bots (age, followers), a labelled sample to measure filter precision, and a real model behind the same interface.

## Limitations

- **Historical data.** The sample is Q1 2019, not live. The pipeline is the point, not the 2019 conclusions.
- **Not a representative sample of X.** The posts were collected by searching cashtags of five large companies, and Tesla is 57.7% of what is kept.
- **Sentiment is a lexicon baseline.** It misreads sarcasm and negation beyond three tokens (for example "fear not" scores as bearish), and validation is on a different kind of tweet.
- **Bot detection is behavioural and in-batch.** There is no account age, follower graph or posting-time data in the source. Heavy but human posters are kept on purpose. The thresholds (a templated share of 50%, 10 repeats of one skeleton) were set by inspecting this sample, so they are not validated elsewhere.
- **Filter precision is unmeasured.** I did not hand-label drops; only the counts and reasons are reported. The cashtag-stuffing rule also removes some genuine watchlist posts.
- **Day-level time resolution** in this sample. Engagement counts are a snapshot taken when the dataset was collected, not at posting time.
- **The re-plan path never triggered on real data**; it is exercised by a synthetic test.
- **No real LLM output** is included, and the live X loader has not been run against the live API.

## Built with an AI assistant

This project was built with the help of an AI coding assistant. Treat the code as you would any contribution: read it, run the tests and question the thresholds. The data sources, licenses and all numbers above come from the committed run and can be reproduced with the commands in "Run it".

## License

[MIT](LICENSE) © 2026 Ujjwal Singh. Data licenses are listed above and in [`data/README.md`](data/README.md).
