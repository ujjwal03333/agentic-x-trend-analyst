"""Command line: python -m x_trend_analyst {run,plan,eval-sentiment}."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from x_trend_analyst.agent.runner import Agent, PipelineError, default_plan
from x_trend_analyst.config import AgentConfig
from x_trend_analyst.data import DataError, load_sample_csv
from x_trend_analyst.evaluate import evaluate
from x_trend_analyst.llm import LLMConfigError, get_llm
from x_trend_analyst.models import Post
from x_trend_analyst.report import write_outputs
from x_trend_analyst.x_api import DEFAULT_QUERY, XApiError, search_recent

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SAMPLE = ROOT / "data" / "sample_tweets.csv"
VALIDATION = ROOT / "data" / "sentiment_validation.csv"


def _load(args: argparse.Namespace) -> tuple[list[Post], str]:
    if args.source == "x-api":
        return search_recent(args.query, args.max_posts), "X API v2 recent search"
    path = Path(args.input)
    return load_sample_csv(path, args.max_posts), f"sample CSV ({path.name})"


def _cmd_run(args: argparse.Namespace) -> int:
    try:
        posts, label = _load(args)
        llm = get_llm(args.llm)
        macro_f1 = evaluate(VALIDATION)["macro_f1"] if VALIDATION.exists() else None
        agent = Agent(AgentConfig(), llm, label, macro_f1, writer=write_outputs)
        result = agent.run(posts, Path(args.out))
    except (DataError, XApiError, LLMConfigError, PipelineError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    run = result.facts["run"]
    print(f"source:   {label}")
    print(
        f"posts:    {run['loaded']:,} loaded, {run['kept']:,} kept ({run['kept_pct']}%), "
        f"{run['dropped']:,} dropped"
    )
    for stage in result.funnel[1:]:
        print(f"  filter {stage['stage']:<10} -{stage['dropped']:,}")
    print(
        f"brief by: {result.summary.provider}"
        f"{' (offline mock, no model call)' if result.summary.is_mock else ''}"
    )
    print(
        f"checks:   {sum(c.passed for c in result.checks)}/{len(result.checks)} passed"
        f"{' (re-planned once)' if result.replanned else ''}"
    )
    print(f"outputs:  {Path(args.out)}/")
    return 0


def _cmd_plan(_: argparse.Namespace) -> int:
    plan = default_plan()
    print(f"goal: {plan.goal}")
    for i, step in enumerate(plan.steps, 1):
        print(f"{i:>2}. [{step.kind.value:<8}] {step.id:<18} {step.description}")
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    import json

    result = evaluate(Path(args.input))
    print(json.dumps(result, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="x_trend_analyst", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run the agent end to end")
    run.add_argument(
        "--source",
        choices=("sample", "x-api"),
        default="sample",
        help="sample CSV (default, offline) or live X API v2 (needs X_BEARER_TOKEN)",
    )
    run.add_argument("--input", default=str(DEFAULT_SAMPLE), help="sample CSV path")
    run.add_argument("--query", default=DEFAULT_QUERY, help="X API search query")
    run.add_argument("--max-posts", type=int, default=None, help="limit posts loaded")
    run.add_argument(
        "--llm",
        choices=("mock", "openai", "ollama"),
        default=None,
        help="brief writer; default mock, or LLM_PROVIDER",
    )
    run.add_argument("--out", default="outputs", help="output directory (default: outputs)")
    run.set_defaults(func=_cmd_run)

    plan = sub.add_parser("plan", help="print the agent's plan")
    plan.set_defaults(func=_cmd_plan)

    ev = sub.add_parser("eval-sentiment", help="score the sentiment method on labelled tweets")
    ev.add_argument("--input", default=str(VALIDATION))
    ev.add_argument("--out", default=None, help="write the metrics JSON here")
    ev.set_defaults(func=_cmd_eval)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    code: int = args.func(args)
    return code
