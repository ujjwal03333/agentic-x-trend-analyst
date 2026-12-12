"""Every threshold the agent uses lives here so a run is explainable and reproducible."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

# Ticker -> plain-language keywords that also make a post on-topic without a cashtag.
DEFAULT_TRACKED: dict[str, tuple[str, ...]] = {
    "TSLA": (
        "tesla",
        "model 3",
        "model s",
        "model y",
        "model x",
        "elon",
        "musk",
        "gigafactory",
        "autopilot",
        "cybertruck",
    ),
    "AAPL": ("apple", "iphone", "ipad", "macbook", "tim cook", "app store", "airpods"),
    "AMZN": ("amazon", "aws", "bezos", "prime"),
    "GOOG": ("google", "alphabet", "youtube", "android", "waymo", "pichai"),
    "MSFT": ("microsoft", "azure", "nadella", "xbox", "office 365"),
}

# Cashtag aliases that point at the same company.
# TSLAQ is the cashtag used by Tesla short-sellers, so it is still a Tesla post.
TICKER_ALIASES: dict[str, str] = {"GOOGL": "GOOG", "TSLAQ": "TSLA"}


@dataclass(frozen=True, slots=True)
class AgentConfig:
    """Thresholds for filters, checks and analysis."""

    tracked: dict[str, tuple[str, ...]] = field(default_factory=lambda: dict(DEFAULT_TRACKED))

    # relevance
    min_content_tokens: int = 2
    min_ascii_ratio: float = 0.85

    # spam: additive rule score, drop at or above the threshold
    spam_threshold: float = 3.0

    # bot: author-level behaviour inside the batch. The rate is in-sample posts per active
    # day, so it reads low when the batch is a sample of a bigger stream.
    bot_min_posts: int = 10
    bot_rate_per_day: float = 5.0
    bot_template_ratio: float = 0.5
    bot_threshold: float = 2.0
    # feed templates: the same masked 8-word skeleton posted this many times by anyone
    template_min_count: int = 10
    template_min_words: int = 5

    # duplicates: Jaccard similarity of word 3-gram shingles
    dup_jaccard: float = 0.8
    dup_min_tokens: int = 5

    # checks
    retention_band: tuple[float, float] = (0.30, 0.97)
    min_kept_posts: int = 200

    # analysis
    recent_days: int = 14
    spike_z: float = 3.5
    spike_lookback_days: int = 14
    emerging_min_count: int = 8
    emerging_z: float = 3.0
    top_k: int = 10
    top_accounts_min_posts: int = 3

    def relaxed(self) -> AgentConfig:
        """Looser filters, used when the integrity check says the agent dropped too much."""
        return replace(
            self,
            spam_threshold=self.spam_threshold + 1.0,
            bot_rate_per_day=self.bot_rate_per_day * 2,
            bot_threshold=self.bot_threshold + 1.0,
            template_min_count=self.template_min_count * 2,
            dup_jaccard=min(0.95, self.dup_jaccard + 0.1),
        )
