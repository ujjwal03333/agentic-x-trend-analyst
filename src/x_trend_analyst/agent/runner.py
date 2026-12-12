"""The agent: a typed plan, executed step by step, with a trace of everything it did.

Shape of a run:  PLAN -> TOOLS (load, filter x4) -> CHECK (maybe RE-PLAN) -> TOOLS (analyse)
                 -> GENERATE (LLM brief) -> CHECK (grounding) -> REPORT.

There is no framework and no model deciding what to do next: the plan is a list of Step objects
and the only branch is the re-plan rule in check_filters. That keeps behaviour reproducible and
easy to explain; the language model is used for one thing, writing the brief.
"""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

import pandas as pd

from x_trend_analyst.agent import checks
from x_trend_analyst.agent.tools import FILTER_TOOLS
from x_trend_analyst.agent.trace import write_trace
from x_trend_analyst.analysis import Analysis, build_frame, run_analysis
from x_trend_analyst.config import AgentConfig
from x_trend_analyst.llm.base import LLMClient
from x_trend_analyst.models import DropDecision, Post
from x_trend_analyst.sentiment import SentimentResult, score_text
from x_trend_analyst.summarize import Summary, build_facts, summarize, ungrounded_numbers


class PipelineError(RuntimeError):
    """An error-severity check failed and the agent could not recover."""


class StepKind(StrEnum):
    LOAD = "load"
    FILTER = "filter"
    CHECK = "check"
    ANALYZE = "analyze"
    GENERATE = "generate"
    REPORT = "report"


@dataclass(frozen=True, slots=True)
class Step:
    id: str
    kind: StepKind
    description: str


@dataclass(frozen=True, slots=True)
class Plan:
    goal: str
    steps: tuple[Step, ...]


def default_plan() -> Plan:
    """The fixed plan. It is data, so it can be printed, traced and tested."""
    return Plan(
        goal="Find what is trending in a batch of public posts, how people feel and who drives it.",
        steps=(
            Step("load_posts", StepKind.LOAD, "Read posts from the chosen source."),
            *(
                Step(f"filter_{name}", StepKind.FILTER, tool.description)
                for name, tool in FILTER_TOOLS.items()
            ),
            Step(
                "check_filters",
                StepKind.CHECK,
                "Verify accounting and retention; relax filters once if too much was dropped.",
            ),
            Step("score_sentiment", StepKind.ANALYZE, "Lexicon sentiment for each kept post."),
            Step(
                "analyze_trends",
                StepKind.ANALYZE,
                "Volume and spikes, sentiment shares, emerging terms, hashtags, top accounts.",
            ),
            Step("write_brief", StepKind.GENERATE, "LLM (or mock) writes the brief from facts."),
            Step("check_brief", StepKind.CHECK, "Flag any number in the brief that is not a fact."),
            Step("write_report", StepKind.REPORT, "Write report, charts, decision trail, trace."),
        ),
    )


@dataclass(slots=True)
class StepTrace:
    """One line of the run log."""

    step: str
    kind: str
    status: str  # ok | warn | replanned
    started_at: str
    duration_ms: float
    attempt: int
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class RunResult:
    cfg: AgentConfig
    plan: Plan
    source: str
    loaded: list[Post]
    kept: list[Post]
    drops: dict[str, DropDecision]
    funnel: list[dict[str, Any]]
    sentiments: dict[str, SentimentResult]
    frame: pd.DataFrame
    analysis: Analysis
    facts: dict[str, Any]
    summary: Summary
    checks: list[checks.CheckResult]
    trace: list[StepTrace]
    replanned: bool
    out_dir: Path | None = None


class _Replan(Exception):  # noqa: N818 - control flow, not an error
    """Raised by check_filters to restart from the first filter with relaxed settings."""


class Agent:
    """Executes default_plan() over a list of posts."""

    def __init__(
        self,
        cfg: AgentConfig,
        llm: LLMClient,
        source: str = "sample",
        sentiment_macro_f1: float | None = None,
        writer: Callable[[RunResult, Path], None] | None = None,
    ) -> None:
        self.cfg = cfg
        self.llm = llm
        self.source = source
        self.sentiment_macro_f1 = sentiment_macro_f1
        self.writer = writer
        self.plan = default_plan()

    # ------------------------------------------------------------------ public API
    def run(self, posts: Sequence[Post], out_dir: Path | None = None) -> RunResult:
        self._posts = list(posts)
        self._survivors = list(posts)
        self._drops: dict[str, DropDecision] = {}
        self._funnel: list[dict[str, Any]] = []
        self._checks: list[checks.CheckResult] = []
        self._trace: list[StepTrace] = []
        self._attempt = 1
        self._replanned = False
        self._out_dir = out_dir

        handlers = self._handlers()
        steps = self.plan.steps
        i = 0
        while i < len(steps):
            step = steps[i]
            started = time.perf_counter()
            stamp = datetime.now(UTC).isoformat(timespec="seconds")
            try:
                status, detail = handlers[step.id]()
            except _Replan:
                self._trace.append(
                    self._entry(
                        step,
                        "replanned",
                        stamp,
                        started,
                        {
                            "action": "relax filters and restart from the first filter",
                            "relaxed_spam_threshold": self.cfg.relaxed().spam_threshold,
                        },
                    )
                )
                self.cfg = self.cfg.relaxed()
                self._attempt += 1
                self._replanned = True
                self._survivors, self._drops, self._funnel = list(self._posts), {}, []
                i = next(n for n, s in enumerate(steps) if s.kind is StepKind.FILTER)
                continue
            self._trace.append(self._entry(step, status, stamp, started, detail))
            i += 1
        result = self._result()
        if out_dir is not None:
            write_trace(result, out_dir)
        return result

    # ------------------------------------------------------------------- internals
    def _entry(
        self, step: Step, status: str, stamp: str, started: float, detail: dict[str, Any]
    ) -> StepTrace:
        return StepTrace(
            step.id,
            step.kind.value,
            status,
            stamp,
            round((time.perf_counter() - started) * 1000, 1),
            self._attempt,
            detail,
        )

    def _handlers(self) -> dict[str, Callable[[], tuple[str, dict[str, Any]]]]:
        table: dict[str, Callable[[], tuple[str, dict[str, Any]]]] = {
            "load_posts": self._load,
            "check_filters": self._check_filters,
            "score_sentiment": self._score,
            "analyze_trends": self._analyze,
            "write_brief": self._brief,
            "check_brief": self._check_brief,
            "write_report": self._report,
        }
        for name in FILTER_TOOLS:
            table[f"filter_{name}"] = self._make_filter(name)
        return table

    def _load(self) -> tuple[str, dict[str, Any]]:
        days = {p.day for p in self._posts}
        self._funnel.append({"stage": "loaded", "remaining": len(self._posts)})
        return "ok", {
            "source": self.source,
            "posts": len(self._posts),
            "first_day": min(days).isoformat(),
            "last_day": max(days).isoformat(),
        }

    def _make_filter(self, name: str) -> Callable[[], tuple[str, dict[str, Any]]]:
        def run_filter() -> tuple[str, dict[str, Any]]:
            before = len(self._survivors)
            drops = FILTER_TOOLS[name].apply(self._survivors, self.cfg)
            self._drops.update(drops)
            self._survivors = [p for p in self._survivors if p.post_id not in drops]
            self._funnel.append(
                {"stage": name, "dropped": len(drops), "remaining": len(self._survivors)}
            )
            reasons = Counter(d.reason for d in drops.values())
            return "ok", {
                "in": before,
                "dropped": len(drops),
                "out": len(self._survivors),
                "top_reasons": dict(reasons.most_common(3)),
            }

        return run_filter

    def _check_filters(self) -> tuple[str, dict[str, Any]]:
        total, kept = len(self._posts), len(self._survivors)
        results = [
            checks.check_accounting(total, kept, self._drops),
            checks.check_retention(total, kept, self.cfg),
            checks.check_minimum_posts(kept, self.cfg),
        ]
        retention = next(r for r in results if r.name == "retention_band")
        if not retention.passed and retention.severity == "error" and not self._replanned:
            raise _Replan
        self._checks.extend(results)
        failed = [r for r in results if not r.passed and r.severity == "error"]
        if failed:
            raise PipelineError("; ".join(r.message for r in failed))
        status = "ok" if all(r.passed for r in results) else "warn"
        return status, {"checks": {r.name: r.message for r in results}}

    def _score(self) -> tuple[str, dict[str, Any]]:
        self._sentiments = {p.post_id: score_text(p.text) for p in self._survivors}
        counts = Counter(s.label for s in self._sentiments.values())
        return "ok", {"scored": len(self._sentiments), "labels": dict(counts)}

    def _analyze(self) -> tuple[str, dict[str, Any]]:
        self._frame = build_frame(self._survivors, self._sentiments)
        self._analysis = run_analysis(self._posts, self._frame, self.cfg)
        calendar = checks.check_calendar(self._analysis.daily)
        self._checks.append(calendar)
        return ("ok" if calendar.passed else "warn"), {
            "days": len(self._analysis.daily),
            "spikes": len(self._analysis.spikes),
            "emerging_terms": len(self._analysis.terms),
            "calendar": calendar.message,
        }

    def _brief(self) -> tuple[str, dict[str, Any]]:
        run_stats = {
            "loaded": len(self._posts),
            "kept": len(self._survivors),
            "dropped": len(self._drops),
            "kept_pct": round(100 * len(self._survivors) / len(self._posts), 1),
        }
        self._facts = build_facts(
            run_stats, self._analysis, self.cfg.recent_days, self.sentiment_macro_f1
        )
        self._summary = summarize(self.llm, self._facts)
        return "ok", {
            "provider": self._summary.provider,
            "is_mock": self._summary.is_mock,
            "chars": len(self._summary.text),
        }

    def _check_brief(self) -> tuple[str, dict[str, Any]]:
        bad = ungrounded_numbers(self._summary.text, self._facts)
        result = checks.check_grounding(bad, self._summary.is_mock)
        self._checks.append(result)
        return ("ok" if result.passed else "warn"), {"ungrounded_numbers": bad}

    def _report(self) -> tuple[str, dict[str, Any]]:
        if self._out_dir is None or self.writer is None:
            return "ok", {"written": False}
        self._out_dir.mkdir(parents=True, exist_ok=True)
        self.writer(self._result(), self._out_dir)
        return "ok", {"written": True, "out_dir": str(self._out_dir)}

    def _result(self) -> RunResult:
        return RunResult(
            cfg=self.cfg,
            plan=self.plan,
            source=self.source,
            loaded=self._posts,
            kept=self._survivors,
            drops=self._drops,
            funnel=self._funnel,
            sentiments=self._sentiments,
            frame=self._frame,
            analysis=self._analysis,
            facts=self._facts,
            summary=self._summary,
            checks=self._checks,
            trace=self._trace,
            replanned=self._replanned,
            out_dir=self._out_dir,
        )
