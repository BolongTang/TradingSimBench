"""Aggregate a results JSONL into a markdown report (design_bible sec. 8)."""
from __future__ import annotations

import json
from collections import defaultdict

import numpy as np

BASELINE_PREFIX = "baseline:"


def load(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def summarize(records: list[dict]) -> str:
    ok = [r for r in records if r.get("status") == "ok"]
    bad = [r for r in records if r.get("status") != "ok"]
    by = defaultdict(list)
    for r in ok:
        by[(r["env_name"], r["case"], r["agent"])].append(r)
    groups = sorted({(e, c) for (e, c, _) in by}, key=lambda x: (x[0], int(x[1]) if x[1].isdigit() else 0, x[1]))
    lines = ["# TradingSimBench results", ""]
    for env_name, case in groups:
        rows = [(a, rs) for (e, c, a), rs in by.items() if (e, c) == (env_name, case)]
        title = rows[0][1][0].get("title", "")
        init = rows[0][1][0]["env"]["initial_cash"]
        days = rows[0][1][0]["env"]["total_days"]
        base_best = max((np.mean([r["score"] for r in rs]) for a, rs in rows if a.startswith(BASELINE_PREFIX)),
                        default=None)
        lines += [f"## Env {env_name} / case {case}: {title}  (start ${init:g}, {days} days)", "",
                  "| agent | n | mean score | sd | return | vs best baseline | max DD | invalid (retry/fallback) | margin calls | fees | $ |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for a, rs in sorted(rows, key=lambda x: -np.mean([r["score"] for r in x[1]])):
            sc = np.array([r["score"] for r in rs])
            sd = f"{sc.std(ddof=1):.2f}" if len(sc) > 1 else "n/a (n=1)"
            vs = f"{sc.mean() - base_best:+.2f}" if base_best is not None else "-"
            usd = sum(r.get("usage", {}).get("usd", 0.0) for r in rs)
            lines.append(
                f"| {a} | {len(rs)} | {sc.mean():.2f} | {sd} | {sc.mean() / init - 1:+.1%} | {vs} | "
                f"{np.mean([r['max_drawdown'] for r in rs]):.1%} | "
                f"{np.mean([r['n_invalid_retries'] for r in rs]):.1f}/{np.mean([r['n_invalid_fallbacks'] for r in rs]):.1f} | "
                f"{np.mean([r['margin_calls'] for r in rs]):.1f} | {np.mean([r['fees_paid'] for r in rs]):.2f} | {usd:.2f} |")
        ruined = sum(r["ruined"] for _, rs in rows for r in rs)
        if ruined:
            lines.append(f"\n{ruined} run(s) ended in ruin (score floored at 0).")
        lines.append("")
    if bad:
        lines += ["## Incomplete / failed runs", ""]
        lines += [f"- {r['key']}: {r['status']} {r.get('error', '')}" for r in bad]
    return "\n".join(lines)
