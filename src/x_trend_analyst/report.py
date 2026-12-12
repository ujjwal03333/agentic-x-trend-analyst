"""Write the committed outputs: report.md, report.json, decisions.csv and four charts."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

from x_trend_analyst import __version__
from x_trend_analyst.sentiment import LABELS

if TYPE_CHECKING:
    from x_trend_analyst.agent.runner import RunResult

COLORS = {"bullish": "#2e8b57", "neutral": "#9aa5b1", "bearish": "#c0392b"}
BLUE = "#2c6fbb"


# ---------------------------------------------------------------------------- JSON
def build_report_json(r: RunResult) -> dict[str, Any]:
    """Everything numeric, with no timestamps, so two runs on the same data are identical."""
    a = r.analysis
    reasons = Counter(d.reason for d in r.drops.values())
    by_tool = Counter(d.tool for d in r.drops.values())
    return {
        "tool_version": __version__,
        "source": r.source,
        "llm_provider": r.summary.provider,
        "llm_is_mock": r.summary.is_mock,
        "replanned": r.replanned,
        "run": r.facts["run"],
        "funnel": r.funnel,
        "drops_by_tool": dict(sorted(by_tool.items())),
        "drops_by_reason": dict(reasons.most_common()),
        "windows": a.windows,
        "volume_daily": [
            {"day": d.strftime("%Y-%m-%d"), "raw": int(row.raw), "kept": int(row.kept)}
            for d, row in a.daily.iterrows()
        ],
        "spikes": a.spikes,
        "sentiment": a.sentiment,
        "emerging_terms": a.terms,
        "hashtags": a.hashtags,
        "accounts": a.accounts,
        "tickers": a.tickers,
        "checks": [
            {"name": c.name, "passed": c.passed, "severity": c.severity, "message": c.message}
            for c in r.checks
        ],
        "brief": {
            "provider": r.summary.provider,
            "is_mock": r.summary.is_mock,
            "text": r.summary.text,
        },
    }


# ------------------------------------------------------------------------- decisions
def write_decisions(r: RunResult, path: Path) -> None:
    """The decision trail: one row per dropped post, with the tool, reason and score."""
    by_id = {p.post_id: p for p in r.loaded}
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["post_id", "author", "tool", "reason", "score", "detail", "text_excerpt"])
        order = {"relevance": 0, "spam": 1, "bot": 2, "duplicate": 3}
        for d in sorted(r.drops.values(), key=lambda x: (order.get(x.tool, 9), x.post_id)):
            post = by_id[d.post_id]
            writer.writerow(
                [
                    d.post_id,
                    post.author,
                    d.tool,
                    d.reason,
                    "" if d.score is None else d.score,
                    d.detail,
                    " ".join(post.text.split())[:140],
                ]
            )


# --------------------------------------------------------------------------- charts
def _style(ax: Any) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)


def chart_volume(r: RunResult, path: Path) -> None:
    daily = r.analysis.daily
    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(10, 6.2), sharex=True, gridspec_kw={"height_ratios": [3, 2]}
    )
    top.fill_between(daily.index, daily["raw"], color="#d5dbe1", label="all loaded posts")
    top.plot(daily.index, daily["kept"], color=BLUE, lw=1.2, label="kept after agent filters")
    top.plot(daily.index, daily["kept_7d"], color="black", lw=1.8, label="kept, 7-day mean")
    for s in r.analysis.spikes[:4]:
        day = daily.index[daily.index.strftime("%Y-%m-%d") == s["day"]][0]
        top.scatter([day], [s["posts"]], color="#c0392b", zorder=5)
        top.annotate(
            s["day"][5:],
            (day, s["posts"]),
            textcoords="offset points",
            xytext=(0, 7),
            ha="center",
            fontsize=8,
            color="#c0392b",
        )
    top.set_ylabel("posts per day")
    top.set_title(f"Post volume per day, with spike days (robust z >= {r.cfg.spike_z})")
    top.legend(frameon=False, fontsize=8, loc="upper left")
    _style(top)
    net = daily["net_sentiment_7d"]
    bottom.plot(daily.index, net, color="#2c3e50", lw=1.6)
    bottom.axhline(0, color="gray", lw=0.8)
    bottom.fill_between(daily.index, net, 0, where=net >= 0, color=COLORS["bullish"], alpha=0.25)
    bottom.fill_between(daily.index, net, 0, where=net < 0, color=COLORS["bearish"], alpha=0.25)
    bottom.set_ylabel("net sentiment (pts)")
    bottom.set_title("7-day net sentiment = % bullish - % bearish")
    _style(bottom)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def chart_sentiment(r: RunResult, path: Path) -> None:
    rows = [("ALL", r.analysis.sentiment["overall"]), *r.analysis.sentiment["by_ticker"].items()]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    left = [0.0] * len(rows)
    labels = [f"{name} (n={d['n']:,})" for name, d in rows]
    for label in LABELS:
        vals = [d[label]["pct"] for _, d in rows]
        ax.barh(labels, vals, left=left, color=COLORS[label], label=label)
        for i, v in enumerate(vals):
            if v >= 6:
                ax.text(
                    left[i] + v / 2,
                    i,
                    f"{v:.0f}%",
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=8,
                )
        left = [a + b for a, b in zip(left, vals, strict=True)]
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of kept posts")
    ax.set_title("Sentiment distribution (lexicon method) overall and per ticker")
    ax.legend(ncol=3, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.32))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def chart_terms(r: RunResult, path: Path) -> None:
    terms = r.analysis.terms[:12]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    names = [f"{t['term']}  ({t['recent_count']} vs {t['baseline_count']})" for t in terms]
    ax.barh(names, [t["z"] for t in terms], color=BLUE)
    ax.invert_yaxis()
    ax.set_xlabel("log-odds z-score (recent window vs baseline)")
    w = r.analysis.windows
    ax.set_title(
        f"Emerging terms: {w['recent_start']} to {w['recent_end']} vs earlier\n"
        "label = term (posts in recent window vs baseline posts)",
        fontsize=10,
    )
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def chart_funnel(r: RunResult, path: Path) -> None:
    labels = ["loaded"]
    values = [r.funnel[0]["remaining"]]
    for stage in r.funnel[1:]:
        labels.append(f"after {stage['stage']}\n(-{stage['dropped']:,})")
        values.append(stage["remaining"])
    fig, ax = plt.subplots(figsize=(9, 3.6))
    bars = ax.bar(labels, values, color=[BLUE] + ["#5b8fc9"] * (len(values) - 1))
    for bar, v in zip(bars, values, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2, v, f"{v:,}", ha="center", va="bottom", fontsize=9
        )
    ax.set_ylim(0, max(values) * 1.12)
    ax.set_ylabel("posts remaining")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{int(v):,}"))
    ax.set_title("Agent filter funnel: posts remaining after each tool")
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ------------------------------------------------------------------------- markdown
def _table(headers: list[str], rows: list[list[Any]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(out)


def render_markdown(r: RunResult) -> str:
    a, run, s = r.analysis, r.facts["run"], r.analysis.sentiment
    w = a.windows
    o = s["overall"]
    parts = [
        "# X trend analysis report",
        f"Source: **{r.source}** | posts loaded: **{run['loaded']:,}** | kept: "
        f"**{run['kept']:,}** ({run['kept_pct']}%) | window: {w['first_day']} to "
        f"{w['recent_end']} | "
        f"brief written by: **{r.summary.provider}**"
        + (" (mock, no language model)" if r.summary.is_mock else ""),
        "## Brief",
        r.summary.text,
        "## What the agent filtered",
        _table(
            ["stage", "dropped", "remaining"],
            [
                [f["stage"], f"{f['dropped']:,}" if "dropped" in f else "-", f"{f['remaining']:,}"]
                for f in r.funnel
            ],
        ),
        "Top drop reasons: "
        + ", ".join(
            f"{k} ({v:,})" for k, v in Counter(d.reason for d in r.drops.values()).most_common(6)
        ),
        "![funnel](filter_funnel.png)",
        "## Volume over time",
        _table(
            ["spike day", "posts", "trailing median", "robust z"],
            [[x["day"], x["posts"], x["baseline_median"], x["robust_z"]] for x in a.spikes[:6]]
            or [["none", "-", "-", "-"]],
        ),
        "![volume](volume_sentiment.png)",
        "## Sentiment",
        f"Overall: {o['bullish']['pct']}% bullish (95% CI {o['bullish']['ci95'][0]}-"
        f"{o['bullish']['ci95'][1]}), {o['neutral']['pct']}% neutral, {o['bearish']['pct']}% "
        f"bearish (95% CI {o['bearish']['ci95'][0]}-{o['bearish']['ci95'][1]}). "
        f"Recent window net {s['recent']['net_pct_points']:+} pts vs baseline "
        f"{s['baseline']['net_pct_points']:+} pts.",
        _table(
            ["ticker", "posts", "bullish %", "neutral %", "bearish %", "net pts"],
            [
                [
                    t,
                    f"{d['n']:,}",
                    d["bullish"]["pct"],
                    d["neutral"]["pct"],
                    d["bearish"]["pct"],
                    f"{d['net_pct_points']:+}",
                ]
                for t, d in s["by_ticker"].items()
            ],
        ),
        "![sentiment](sentiment_distribution.png)",
        "## Emerging terms",
        f"Recent window: {w['recent_start']} to {w['recent_end']} ({w['recent_posts']:,} posts) vs "
        f"{w['baseline_posts']:,} earlier posts.",
        _table(
            ["term", "z", "recent posts", "baseline posts", "per 1k recent", "per 1k baseline"],
            [
                [
                    t["term"],
                    t["z"],
                    t["recent_count"],
                    t["baseline_count"],
                    t["recent_per_1k_posts"],
                    t["baseline_per_1k_posts"],
                ]
                for t in a.terms
            ],
        ),
        "![terms](emerging_terms.png)",
        "## Hashtags",
        _table(
            ["hashtag", "posts", "per 1k recent", "per 1k baseline"],
            [
                [h["hashtag"], h["posts"], h["recent_per_1k_posts"], h["baseline_per_1k_posts"]]
                for h in a.hashtags
            ],
        ),
        "## Top accounts by engagement",
        f"Engagement = likes + 2 x retweets + 3 x replies. {a.accounts['accounts']:,} accounts; "
        f"the ten most engaged hold {a.accounts['top10_share_pct']}% of "
        f"{a.accounts['total_engagement']:,} total engagement. Ranked accounts have at least "
        f"{a.accounts['min_posts_for_ranking']} kept posts.",
        _table(
            ["account", "posts", "total engagement", "per post", "best post", "share %"],
            [
                [
                    x["author"],
                    x["posts"],
                    f"{x['total_engagement']:,}",
                    x["engagement_per_post"],
                    x["best_post_engagement"],
                    x["share_of_all_engagement_pct"],
                ]
                for x in a.accounts["ranked"]
            ],
        ),
        "## Checks",
        _table(
            ["check", "result", "detail"],
            [[c.name, "pass" if c.passed else f"FAIL ({c.severity})", c.message] for c in r.checks],
        ),
        "Re-planned during the run: "
        + ("yes" if r.replanned else "no")
        + ". Step-by-step log: run_trace.json. Every dropped post: decisions.csv.",
    ]
    return "\n\n".join(parts) + "\n"


# ----------------------------------------------------------------------------- entry
def write_outputs(r: RunResult, out_dir: Path) -> None:
    """Write all report artefacts into out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(
        json.dumps(build_report_json(r), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out_dir / "report.md").write_text(render_markdown(r), encoding="utf-8")
    write_decisions(r, out_dir / "decisions.csv")
    chart_volume(r, out_dir / "volume_sentiment.png")
    chart_sentiment(r, out_dir / "sentiment_distribution.png")
    chart_terms(r, out_dir / "emerging_terms.png")
    chart_funnel(r, out_dir / "filter_funnel.png")
