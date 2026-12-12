import json
from dataclasses import replace

import pytest

from tests.conftest import SAMPLE, distinct_text, make_post
from x_trend_analyst.agent.runner import Agent, PipelineError, StepKind, default_plan
from x_trend_analyst.config import AgentConfig
from x_trend_analyst.data import load_sample_csv
from x_trend_analyst.llm.mock import MockLLM
from x_trend_analyst.report import write_outputs


def _agent(**kw):
    return Agent(AgentConfig(), MockLLM(), "test", 0.6, writer=write_outputs, **kw)


def test_plan_is_typed_ordered_and_covers_plan_then_tools_then_checks_then_report():
    plan = default_plan()
    kinds = [s.kind for s in plan.steps]
    assert kinds[0] is StepKind.LOAD and kinds[-1] is StepKind.REPORT
    assert kinds.count(StepKind.FILTER) == 4
    assert [s.id for s in plan.steps if s.kind is StepKind.CHECK] == [
        "check_filters",
        "check_brief",
    ]
    assert len({s.id for s in plan.steps}) == len(plan.steps)


def test_run_traces_every_step_and_accounts_for_every_post(small_batch, tmp_path):
    result = _agent().run(small_batch, tmp_path)
    assert [t.step for t in result.trace] == [s.id for s in result.plan.steps]
    assert len(result.kept) + len(result.drops) == len(small_batch)
    trace = json.loads((tmp_path / "run_trace.json").read_text())
    assert trace["replanned"] is False and len(trace["steps"]) == len(result.plan.steps)
    assert all(c["passed"] or c["severity"] == "warn" for c in trace["checks"])


def test_outputs_are_written(small_batch, tmp_path):
    _agent().run(small_batch, tmp_path)
    names = {p.name for p in tmp_path.iterdir()}
    assert {"report.md", "report.json", "decisions.csv", "run_trace.json"} <= names
    assert len([n for n in names if n.endswith(".png")]) == 4
    assert "Mock summariser" in (tmp_path / "report.md").read_text()


def test_report_json_is_deterministic(small_batch, tmp_path):
    _agent().run(small_batch, tmp_path / "a")
    _agent().run(small_batch, tmp_path / "b")
    assert (tmp_path / "a" / "report.json").read_text() == (
        tmp_path / "b" / "report.json"
    ).read_text()


def _stuffed(i: int):
    """Spam with a score of exactly 3.0: dropped at the default threshold, kept once relaxed."""
    tags = " ".join(f"$X{c}" for c in "ABCDEFGH")
    return make_post(f"s{i}", distinct_text(i, "$TSLA " + tags), author=f"u{i}", day="2019-02-05")


def test_agent_replans_once_when_filters_drop_too_much(tmp_path):
    posts = [_stuffed(i) for i in range(240)]
    posts += [make_post(f"n{i}", distinct_text(1000 + i), author=f"v{i}") for i in range(60)]
    result = _agent().run(posts, tmp_path)
    assert result.replanned is True
    assert any(t.status == "replanned" for t in result.trace)
    assert result.cfg.spam_threshold == AgentConfig().spam_threshold + 1.0
    assert len(result.kept) == 300  # relaxed filters let the borderline posts through
    assert {t.attempt for t in result.trace} == {1, 2}


def test_agent_fails_loudly_when_too_few_posts_survive():
    posts = [
        make_post(str(i), distinct_text(i), day=f"2019-02-{1 + i % 20:02d}") for i in range(60)
    ]
    with pytest.raises(PipelineError, match="kept posts"):
        _agent().run(posts)


def test_agent_on_committed_sample_subset_passes_all_checks(tmp_path):
    posts = load_sample_csv(SAMPLE, max_posts=4000)
    result = _agent().run(posts, tmp_path)
    assert all(c.passed for c in result.checks)
    reasons = {d.tool for d in result.drops.values()}
    assert {"relevance", "spam"} <= reasons
    assert replace(result.cfg) == result.cfg
