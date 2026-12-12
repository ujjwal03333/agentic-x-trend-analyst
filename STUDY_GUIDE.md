# Study guide

Read this before an interview. Everything here is about this repository; the numbers are from the committed run in `reports/`.

## The 60-second explanation

I built an agent that cleans a batch of public X posts and then tells you what is trending. It has a fixed plan: load the posts, run four filters (off-topic, spam, bots, duplicates), check its own work, score sentiment, compute statistics, ask a language model to write a short brief from those statistics, and check that the brief only uses real numbers. Every dropped post gets a logged reason. On 20,000 posts from Q1 2019 it kept 17,771 and dropped 2,229. Sentiment came out 23.0% bullish and 21.1% bearish. The fastest-rising terms in the last two weeks of March were Apple's event ("card", "tv") and the SEC's court fight with Elon Musk ("judge", "nathan"), and one day, 30 January, stood out in volume.

## Read the code in this order

1. `agent/runner.py`: the plan (a list of Step objects), the loop that runs it, and the one re-plan rule.
2. `agent/tools.py`: the four filters. Each takes posts and returns the ones it drops with a reason.
3. `agent/checks.py`: what the agent verifies about its own work.
4. `sentiment.py`: the lexicon method (short, one function does the work).
5. `analysis.py`: spike detection, log-odds terms, accounts.
6. `summarize.py` and `llm/`: how facts become a brief and how the model is swapped.
7. `tests/`: the tests are the best executable description of intended behaviour.

## Plain-words glossary

- **Agent.** A program that follows a plan, uses tools, checks results and can change course. Here the plan is fixed and the only change of course is "relax the filters once". No model decides the steps.
- **Decision trail.** For every dropped post: which tool, which reason, which score. Kept posts have no row, so loaded = kept + dropped can be checked.
- **Cashtag stuffing.** Posts like "$AAPL $MSFT $NFLX ... " with eight or more tickers, written to show up in many searches.
- **Feed template.** A bot posting the same sentence with different numbers, e.g. "Average sentiment (Twitter 6H): $AMD: 0.43(18)...". I replace numbers and tickers with placeholders and count repeats.
- **Jaccard similarity.** Overlap of two sets divided by their union. I compare sets of three-word chunks ("shingles"); 0.8 or more means near-duplicate.
- **Robust z-score.** How many "typical wobbles" a value sits above normal, where normal is the median and wobble is the median absolute deviation. Unlike mean and standard deviation, a past spike does not distort it.
- **Log-odds with a prior.** Compare how likely a word is in the recent window against the baseline, but start every word with a small pseudo-count proportional to its overall frequency. Rare words get shrunk toward "no difference" unless the evidence is strong.
- **Wilson interval.** A confidence interval for a percentage that behaves well even with small counts.
- **Grounding check.** Every number in the brief must exist in the facts the model was given.

## Likely questions and answers

**1. Why is this an agent rather than a script?**
The steps are explicit objects with one job each, every action is traced, and a check can change what happens next (relax the filters once if too much was removed). I did not use a framework or let a model pick tools, because for a fixed analysis that adds unpredictability without adding value. I would reach for a framework when the next step genuinely depends on what a model sees.

**2. How do you decide a post is spam?**
Additive rules with named reasons: eight or more cashtags (3.0), three or more links (2.5), promo phrases (2.0), five or more hashtags (1.5), shouting (1.0). A score of 3.0 or more is dropped. Eight cashtags alone is enough; one promo phrase alone is not. Of the 1,185 spam drops, nearly all were cashtag stuffing.

**3. How do you detect bots with no account metadata?**
From behaviour in the batch: a template repeated ten or more times by anyone, or an author with ten or more posts where at least half repeat a template. It caught 124 posts, including a price-sentiment feed with no author. It cannot see account age or followers, and it deliberately spares heavy human posters such as accounts with 200+ varied posts.

**4. What is the weakest part?**
The sentiment method and the unmeasured filter precision. The lexicon scores 0.702 accuracy and 0.633 macro-F1 on labelled finance tweets against 0.656 accuracy for always guessing neutral, so it is a baseline. I did not hand-label the drops, so I can report what was dropped and why, but not how many were wrongly dropped.

**5. Why log-odds with a prior and not simple counts?**
Raw counts are dominated by common words, and ratios of tiny counts are noisy: a word seen 3 times against 0 would look huge. The prior shrinks such words, and the z-score says how surprising a term is, so I can rank by evidence, not size.

**6. How do you know the emerging terms are real?**
Each term comes with the most engaged recent post that contains it, so it can be read. In this run "card/tv/credit card" trace to Apple's 25 March event and "judge/nathan/contempt" to the SEC dispute with Musk. That check was by reading, which is not a statistical test. With thousands of terms tested, a z of 3.0 still lets a few false positives through.

**7. What does the spike detector do and what does it miss?**
It compares each day with the median of the previous 14 days (at least 7) using a robust z-score, and also requires the day to be 30% above that median. It found one spike, 30 January (541 posts vs a median of 172.5). It skips the first week as warm-up, so 3 January, which had 693 kept posts, is not scored. It does not explain why a day spiked.

**8. What is the LLM actually doing, and what stops it making things up?**
It writes a five-bullet brief from a JSON block of computed facts. It never sees raw posts and never computes anything. A grounding check scans the brief for numbers that are not in the facts and records a warning. That catches invented numbers, not wrong interpretations.

**9. Is the brief in the README from a real model?**
No. It is the deterministic mock, which fills a template with the computed numbers. It is labelled as mock in the report and README. The OpenAI-compatible and Ollama adapters exist and are tested with fake transports; I never ran them against a real model, so I will not show output from one.

**10. Why is the sentiment threshold 0.15?**
I picked it by comparing macro-F1 across thresholds on the training split of a labelled dataset and left the validation split for the final score, to avoid grading my own tuning. Several lexicon terms came from looking at that training split too.

**11. Why not use a transformer for sentiment?**
It would probably score higher. The goal was a method that runs offline in CI, is explainable word by word and has a measured baseline. The sentiment module sits behind one function, so a classifier can replace it and be compared with the same `eval-sentiment` command.

**12. What are the data and license issues?**
The posts come from the Hugging Face dataset mjw/stock_market_tweets, declared Apache-2.0 by its uploader. The posts are public content from X and still subject to X's terms, so I committed a 20,000-post research sample, not the full dataset, and offered removal on request. The sentiment validation data is MIT.

**13. How would you take this to production?**
Stream instead of batch, add account-level features (age, followers, posting-time patterns) for bot detection, hand-label a sample of drops to measure precision and recall, store the decision trail, schedule runs, and put a real classifier and model behind the existing interfaces.

**14. How is it tested?**
51 tests: each filter rule on constructed posts, the statistics on planted bursts and spikes, the agent's trace, accounting identity and the re-plan path, report determinism (two runs give identical JSON), the LLM adapters with fake HTTP, and the X API loader with fake responses. CI also runs the offline pipeline.

**15. What would you do next?**
Hand-label 200 drops and 200 kept posts to get filter precision and recall; compare the lexicon with a small fine-tuned classifier on the same validation set; add a time-of-day resolution source so spikes can be located within a day.

## Numbers worth remembering

- 20,000 posts loaded, 17,771 kept (88.9%); drops: 883 relevance, 1,185 spam, 124 bot, 37 duplicate.
- Sentiment: 23.0% bullish, 55.9% neutral, 21.1% bearish.
- Sentiment method on labelled data: accuracy 0.702, macro-F1 0.633 (always-neutral: 0.656 accuracy).
- Spike: 2019-01-30, 541 posts, trailing median 172.5, robust z 4.01.
- Top 10 accounts hold 28.9% of engagement across 4,548 accounts.
