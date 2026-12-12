"""Rebuild data/sample_tweets.csv from the public Hugging Face dataset.

Source:  https://huggingface.co/datasets/mjw/stock_market_tweets  (license: apache-2.0)
Content: 1.7M public tweets about AAPL, AMZN, GOOG, MSFT, TSLA, 2015-01-01 .. 2019-12-31.

The sample is a uniform random draw (fixed seed) of tweets posted in one quarter. A uniform
draw keeps the real mix of normal users, heavy posters and spam, which is what the agent
has to deal with. Nothing is edited: text and counts are exactly as published.

Usage:  python scripts/build_sample.py            # downloads ~300 MB once into data/raw/
"""

from __future__ import annotations

import csv
import random
import urllib.request
from pathlib import Path

URL = "https://huggingface.co/datasets/mjw/stock_market_tweets/resolve/main/stock_market_tweets.csv"
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "stock_market_tweets.csv"
OUT = ROOT / "data" / "sample_tweets.csv"

START, END = "2019-01-01", "2019-03-31"  # inclusive window, ISO dates compare as strings
SAMPLE_SIZE = 20_000
SEED = 20190101


def download() -> None:
    if RAW.exists():
        return
    RAW.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {URL}")
    urllib.request.urlretrieve(URL, RAW)


def main() -> None:
    download()
    with RAW.open(newline="", encoding="utf-8") as handle:
        rows = [r for r in csv.DictReader(handle) if START <= r["post_date"] <= END]
    print(f"{len(rows):,} tweets in {START}..{END}")
    chosen = random.Random(SEED).sample(rows, SAMPLE_SIZE)
    chosen.sort(key=lambda r: (r["post_date"], int(r["tweet_id"])))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["post_id", "author", "date", "text", "replies", "retweets", "likes", "ticker"]
        )
        for r in chosen:
            writer.writerow(
                [
                    r["tweet_id"],
                    r["writer"],
                    r["post_date"],
                    r["body"],
                    r["comment_num"],
                    r["retweet_num"],
                    r["like_num"],
                    r["ticker_symbol"],
                ]
            )
    print(f"wrote {len(chosen):,} rows to {OUT}")


if __name__ == "__main__":
    main()
