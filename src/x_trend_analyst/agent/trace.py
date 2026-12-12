"""Save the run log: the plan, every step with timing and detail, and the checks."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from x_trend_analyst.agent.runner import RunResult

TRACE_NAME = "run_trace.json"


def write_trace(result: RunResult, out_dir: Path) -> Path:
    """Write run_trace.json. Unlike report.json it holds wall-clock times, so it varies per run."""
    payload = {
        "goal": result.plan.goal,
        "source": result.source,
        "replanned": result.replanned,
        "plan": [
            {"id": s.id, "kind": s.kind.value, "description": s.description}
            for s in result.plan.steps
        ],
        "steps": [asdict(t) for t in result.trace],
        "checks": [asdict(c) for c in result.checks],
    }
    path = out_dir / TRACE_NAME
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path
