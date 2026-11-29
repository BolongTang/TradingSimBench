"""Aggregate a results JSONL into a markdown report (design_bible sec. 8)."""
from __future__ import annotations

import json
from collections import defaultdict

import numpy as np

BASELINE_PREFIX = "baseline:"


def recorded_spend(records: list[dict]) -> float:
    """Sum spend once per run. `run_usd_total` is the whole run, including days paid before a resume."""
    by: dict = defaultdict(list)
    for rec in records:
        by[rec.get("key")].append(rec)
    total = 0.0
    for rows in by.values():
        totals = [r["run_usd_total"] for r in rows if "run_usd_total" in r]
        total += max(totals) if totals else sum(r.get("run_usd", 0.0) for r in rows)
    return float(total)


def load(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def result_line(rec: dict) -> str:
    """'<agent> made $X by the end of N days on <title>' (N = day of ruin if ruined, bible 8.4)."""
    n = rec["days_played"]
    if rec["ruined"]:
        return f"{rec['agent']} was ruined on day {n} of {rec['env']['total_days']} (final score $0.00) on {rec['title']}"
    return f"{rec['agent']} made ${rec['score'] - rec['env']['initial_cash']:+,.2f} (final ${rec['score']:,.2f}) by the end of {n} days on {rec['title']}"


def _case_sort(c: str):
    return (0, int(c[1:])) if c[:1] == "M" and c[1:].isdigit() else (1, int(c)) if c.isdigit() else (2, 0)


def summarize(records: list[dict]) -> str:
    ok = [r for r in records if r.get("status") == "ok"]
    ok_keys = {r.get("key") for r in ok}
    # A later ok line supersedes an earlier incomplete line for the same run.
    bad = [r for r in records if r.get("status") != "ok" and r.get("key") not in ok_keys]
    by = defaultdict(list)
    for r in ok:
        by[(r["env_name"], r["case"], r.get("days", r["env"]["total_days"]), r["agent"])].append(r)
    groups = sorted({k[:3] for k in by}, key=lambda x: (x[0], _case_sort(x[1]), x[2]))
    lines = ["# TradingSimBench results", "",
             "Scores are final net worth floored at 0. Compare models only within the same (IC, market, days) table; "
             "n is the number of market seeds, and sd is across seeds (n/a for n=1).", ""]
    for env_name, case, days in groups:
        rows = [(k[3], rs) for k, rs in by.items() if k[:3] == (env_name, case, days)]
        title = rows[0][1][0].get("title", "")
        init = rows[0][1][0]["env"]["initial_cash"]
        base_best = max((np.mean([r["score"] for r in rs]) for a, rs in rows if a.startswith(BASELINE_PREFIX)),
                        default=None)
        lines += [f"## {env_name} / {case}: {title} (start ${init:g}, {days} days)", "",
                  "| agent | n | mean score | sd | return | vs best baseline | max DD | ruined (mean day) | invalid retry/fallback | margin calls | fees | $ |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for a, rs in sorted(rows, key=lambda x: -np.mean([r["score"] for r in x[1]])):
            sc = np.array([r["score"] for r in rs])
            sd = f"{sc.std(ddof=1):.2f}" if len(sc) > 1 else "n/a"
            vs = f"{sc.mean() - base_best:+.2f}" if base_best is not None else "-"
            ruin = [r["ruin_day"] if r.get("ruin_day") is not None else r["days_played"] for r in rs if r["ruined"]]
            ruin_s = f"{len(ruin)}/{len(rs)} (day {np.mean(ruin):.0f})" if ruin else "0"
            usd = sum(r["run_usd_total"] if "run_usd_total" in r else r.get("run_usd", 0.0) for r in rs)
            lines.append(
                f"| {a} | {len(rs)} | {sc.mean():.2f} | {sd} | {sc.mean() / init - 1:+.1%} | {vs} | "
                f"{np.mean([r['max_drawdown'] for r in rs]):.1%} | {ruin_s} | "
                f"{np.mean([r['n_invalid_retries'] for r in rs]):.1f}/{np.mean([r['n_invalid_fallbacks'] for r in rs]):.1f} | "
                f"{np.mean([r['margin_calls'] for r in rs]):.1f} | {np.mean([r['fees_paid'] for r in rs]):.2f} | {usd:.2f} |")
        lines.append("")
    lines += [f"Total API spend recorded: ${recorded_spend(records):.2f}", ""]
    if bad:
        lines += ["## Incomplete / failed runs", ""]
        lines += [f"- {r['key']}: {r['status']} {r.get('error', '')}" for r in bad]
    return "\n".join(lines)
