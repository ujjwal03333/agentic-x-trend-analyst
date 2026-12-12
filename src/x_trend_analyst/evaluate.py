"""Check the sentiment baseline against human labels it was not built from.

Data: data/sentiment_validation.csv = the validation split of
zeroshot/twitter-financial-news-sentiment (MIT license), labels 0 bearish, 1 bullish, 2 neutral.
Those are finance-news tweets, a different register from retail-investor chatter, so the score
below is a sanity check on the method, not a guarantee about the sample used in the report.
"""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path
from typing import Any

from x_trend_analyst.sentiment import LABELS, score_text

_LABEL_MAP = {"0": "bearish", "1": "bullish", "2": "neutral"}


def load_labelled(path: Path) -> list[tuple[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return [(row["text"], _LABEL_MAP[row["label"]]) for row in csv.DictReader(handle)]


def evaluate(path: Path, threshold: float | None = None) -> dict[str, Any]:
    """Accuracy, per-class precision/recall/F1, macro-F1 and the majority-class baseline."""
    data = load_labelled(path)
    kwargs = {} if threshold is None else {"threshold": threshold}
    predicted = [score_text(text, **kwargs).label for text, _ in data]
    gold = [label for _, label in data]
    per_class: dict[str, dict[str, float]] = {}
    for label in LABELS:
        tp = sum(p == label and g == label for p, g in zip(predicted, gold, strict=True))
        fp = sum(p == label and g != label for p, g in zip(predicted, gold, strict=True))
        fn = sum(p != label and g == label for p, g in zip(predicted, gold, strict=True))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {
            "precision": round(precision, 3),
            "recall": round(recall, 3),
            "f1": round(f1, 3),
            "support": float(gold.count(label)),
        }
    majority_label, majority_n = Counter(gold).most_common(1)[0]
    return {
        "n": len(data),
        "accuracy": round(sum(p == g for p, g in zip(predicted, gold, strict=True)) / len(data), 3),
        "macro_f1": round(sum(c["f1"] for c in per_class.values()) / len(per_class), 3),
        "majority_baseline": {
            "label": majority_label,
            "accuracy": round(majority_n / len(data), 3),
        },
        "per_class": per_class,
    }
