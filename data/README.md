# Data

| File | What it is | Source and license |
|---|---|---|
| `sample_tweets.csv` | 20,000 public tweets about AAPL, AMZN, GOOG, MSFT and TSLA dated 2019-01-01 to 2019-03-31 | Uniform random sample (seed 20190101) of 144,157 tweets from [mjw/stock_market_tweets](https://huggingface.co/datasets/mjw/stock_market_tweets), declared **Apache-2.0** on its dataset card |
| `sentiment_validation.csv` | 2,388 finance tweets with human sentiment labels (0 bearish, 1 bullish, 2 neutral) | Validation split of [zeroshot/twitter-financial-news-sentiment](https://huggingface.co/datasets/zeroshot/twitter-financial-news-sentiment), **MIT** |

Columns of `sample_tweets.csv`: `post_id`, `author` (public handle; empty in 401 rows because the source has no author), `date` (day only, source has no time of day), `text`, `replies`, `retweets`, `likes`, `ticker` (the cashtag the post was collected under).

Rows are unedited. `scripts/build_sample.py` rebuilds the sample from the source dataset.

The posts are public content from X. The Apache-2.0 license is the one declared by the dataset's uploader; this repository does not claim any rights over the underlying posts, and they remain subject to X's terms. They are included as a small research and demonstration extract. If you wrote one of these posts and want it removed, open an issue and it will be deleted.
