"""Open-weight model results (option (a): standalone). Reads the Mac and Colab result files,
pairs every model run with the baselines on the same (IC, market, seed) path, and writes
results/analysis/open_models_*.csv plus open_models_summary.json.

Run from the repo root:  python tools/analyze_open_models.py
"""
from __future__ import annotations

import csv
import json
import os
import statistics as st
from collections import defaultdict

FILES = ["results/local/local_v04.jsonl", "results/cloud/gemma26_v04.jsonl", "results/cloud/gemma26_7k_v04.jsonl"]
OUT = "results/analysis"
START = {"IC-A": 500.0, "IC-B": 500.0, "IC-C": 2000.0}
LABEL = {"gemma4": "Gemma 4 E4B", "gemma4_26b": "Gemma 4 26B", "gemma4_26b_7k": "Gemma 4 26B", "qwen35": "Qwen3.5 4B"}
BUDGET = {"gemma4_26b_7k": "7,000"}  # reasoning budget label where it differs from 4,000
BASES = ["cash", "bh_1n", "rebal_1n", "price_weighted", "random"]


def load():
    rows, base = [], {}
    for f in FILES:
        for line in open(f):
            r = json.loads(line)
            if r["status"] != "ok":
                continue
            k = (r["env_name"], r["case"], r["seed"], r["days"])
            if r["agent"].startswith("baseline:"):
                name = r["agent"].split(":")[1]
                old = base.setdefault(k, {}).get(name)
                if old is not None and abs(old - r["score"]) > 1e-6:
                    raise SystemExit(f"baseline mismatch across files at {k} {name}: {old} vs {r['score']}")
                base[k][name] = r["score"]
            else:
                rows.append(r)
    return rows, base


def enrich(rows, base):
    out = []
    for r in rows:
        _, model, variant = r["agent"].split(":")
        k = (r["env_name"], r["case"], r["seed"], r["days"])
        b = base.get(k)
        if b is None or r["days"] != 63:
            continue  # 10-day samples are reported separately
        s0 = START[r["env_name"]]
        u = r.get("usage", {})
        best = max(b[n] for n in BASES if n != "random")
        out.append(dict(
            model=LABEL[model], key=model, variant=variant, budget=BUDGET.get(model, "4,000" if variant in ("reasoning", "both") else "-"),
            ic=r["env_name"], market=r["case"], seed=r["seed"], score=r["score"],
            ret=r["score"] / s0 - 1, vs_cash=(r["score"] - b["cash"]) / s0, vs_bh=(r["score"] - b["bh_1n"]) / s0,
            vs_best=(r["score"] - best) / s0, beat_cash=r["score"] > b["cash"] + 1e-9, beat_bh=r["score"] > b["bh_1n"] + 1e-9,
            fallback=r["n_invalid_fallbacks"] / r["days"], trade=r["n_trade_days"] / r["days"],
            retries=r["n_invalid_retries"], trunc=u.get("truncated_replies", 0), tools=u.get("tool_calls", 0),
            ruined=bool(r.get("ruined")), seconds=r["seconds"]))
    return out


def summarise(runs, by):
    g = defaultdict(list)
    for x in runs:
        g[tuple(x[k] for k in by)].append(x)
    res = []
    for k, xs in sorted(g.items()):
        d = dict(zip(by, k))
        row = f"{d['model']} · {d['variant']}" + (f" ({d['budget']})" if d.get('budget') not in (None, '-') else "")
        if "ic" in d: row += f" · {d['ic']}"
        if "market" in d: row += f" · {d['market']}"
        def se(v):
            return (st.stdev(v) / len(v) ** 0.5) if len(v) > 1 else 0.0
        res.append({"row": row} | d | dict(
            runs=len(xs), seeds=len({x["seed"] for x in xs}),
            mean_return_pct=round(100 * st.mean(x["ret"] for x in xs), 1),
            median_return_pct=round(100 * st.median(x["ret"] for x in xs), 1),
            vs_cash_pp=round(100 * st.mean(x["vs_cash"] for x in xs), 1),
            vs_buyhold_pp=round(100 * st.mean(x["vs_bh"] for x in xs), 1),
            vs_buyhold_se_pp=round(100 * se([x["vs_bh"] for x in xs]), 1),
            vs_best_baseline_pp=round(100 * st.mean(x["vs_best"] for x in xs), 1),
            beat_cash_pct=round(100 * st.mean(x["beat_cash"] for x in xs)),
            beat_buyhold_pct=round(100 * st.mean(x["beat_bh"] for x in xs)),
            fallback_days_pct=round(100 * st.mean(x["fallback"] for x in xs), 1),
            trade_days_pct=round(100 * st.mean(x["trade"] for x in xs), 1),
            tool_calls_per_run=round(st.mean(x["tools"] for x in xs), 1),
            truncated_per_run=round(st.mean(x["trunc"] for x in xs), 1),
            ruined=sum(x["ruined"] for x in xs),
            gpu_hours=round(sum(x["seconds"] for x in xs) / 3600, 1)))
    return res


def baselines_table(base):
    g = defaultdict(list)
    for (ic, case, seed, days), b in base.items():
        if days != 63:
            continue
        for n in BASES:
            g[(n, ic)].append(b[n] / START[ic] - 1)
    return [dict(baseline=n, ic=ic, runs=len(v), mean_return_pct=round(100 * st.mean(v), 1)) for (n, ic), v in sorted(g.items())]


def samples(files=FILES):
    out = []
    for f in files:
        for line in open(f):
            r = json.loads(line)
            if r["agent"].startswith("llm:") and r["days"] == 10:
                u = r["usage"]
                out.append(dict(agent=r["agent"], key=r["key"], fallback_days=r["n_invalid_fallbacks"], days=r["days"],
                                truncated=u.get("truncated_replies"), tools=u.get("tool_calls"), s_per_day=round(r["seconds"] / r["days"])))
    return out


def write(name, rows):
    if not rows:
        return
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    rows, base = load()
    runs = enrich(rows, base)
    tabs = {
        "overall": summarise(runs, ["model", "variant", "budget"]),
        "overall_seed0": summarise([x for x in runs if x["seed"] == 0], ["model", "variant", "budget"]),
        "by_ic": summarise(runs, ["model", "variant", "budget", "ic"]),
        "by_market": summarise(runs, ["model", "variant", "budget", "market"]),
        "baselines": baselines_table(base),
        "samples_10day": samples(),
    }
    write("open_models_runs.csv", runs)
    for k, v in tabs.items():
        write(f"open_models_{k}.csv", v)
    json.dump(tabs, open(os.path.join(OUT, "open_models_summary.json"), "w"), indent=1)
    print(f"{len(runs)} model runs (63 days); tables written to {OUT}/")
