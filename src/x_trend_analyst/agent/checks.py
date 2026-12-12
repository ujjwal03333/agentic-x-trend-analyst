"""Checks the agent runs on its own work. A failed 'error' check stops or re-plans the run."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from x_trend_analyst.config import AgentConfig
from x_trend_analyst.models import DropDecision


@dataclass(frozen=True, slots=True)
class CheckResult:
    name: str
    passed: bool
    severity: str  # "error" stops or re-plans the run, "warn" is recorded in the report
    message: str


def check_accounting(total: int, kept: int, drops: dict[str, DropDecision]) -> CheckResult:
    """Every loaded post is either kept or has exactly one logged drop decision."""
    ok = kept + len(drops) == total
    return CheckResult(
        "accounting",
        ok,
        "error",
        f"loaded {total} = kept {kept} + dropped {len(drops)}"
        if ok
        else f"loaded {total} but kept {kept} + dropped {len(drops)}",
    )


def check_retention(total: int, kept: int, cfg: AgentConfig) -> CheckResult:
    """Filters should neither erase the data nor wave everything through."""
    low, high = cfg.retention_band
    share = kept / total if total else 0.0
    ok = low <= share <= high
    severity = "error" if share < low else "warn"
    return CheckResult(
        "retention_band",
        ok,
        severity,
        f"retention {share:.1%} is inside [{low:.0%}, {high:.0%}]"
        if ok
        else f"retention {share:.1%} is outside [{low:.0%}, {high:.0%}]",
    )


def check_minimum_posts(kept: int, cfg: AgentConfig) -> CheckResult:
    ok = kept >= cfg.min_kept_posts
    return CheckResult(
        "minimum_posts",
        ok,
        "error",
        f"{kept} kept posts, need at least {cfg.min_kept_posts} for trend statistics",
    )


def check_calendar(daily: pd.DataFrame) -> CheckResult:
    """Days with no kept posts make trend lines misleading, so say so."""
    empty = int((daily["kept"] == 0).sum())
    return CheckResult(
        "calendar_gaps",
        empty == 0,
        "warn",
        "no empty days in the window" if empty == 0 else f"{empty} days have no kept posts",
    )


def check_grounding(bad_numbers: list[str], is_mock: bool) -> CheckResult:
    """Numbers in the generated brief must come from the computed facts."""
    ok = not bad_numbers
    who = "template" if is_mock else "language model"
    return CheckResult(
        "summary_grounding",
        ok,
        "warn",
        f"every number in the {who} brief appears in the facts"
        if ok
        else f"numbers not found in the facts: {', '.join(bad_numbers)}",
    )
