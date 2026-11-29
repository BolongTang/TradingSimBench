"""Build Quarto tables and figures from the benchmark result files.

An explicit TSB_RESULTS path overrides the default sources. With no results,
tables use the planned rows from configs/official.json.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = Path(os.environ.get("TSB_RESULTS", ROOT / "results" / "official" / "official.jsonl"))
NANO_RESULTS = (
    ROOT / "results" / "nano_low" / "nano_63_low.jsonl",
    ROOT / "results" / "nano" / "nano_756.jsonl",
)
SPEC = json.loads((ROOT / "configs" / "official.json").read_text())
MODELS = {k: v for k, v in json.loads((ROOT / "configs" / "models.json").read_text()).items() if not k.startswith("_")}
ICS = ["IC-A", "IC-B", "IC-C"]
CORE = ["M1", "M2", "M3", "M4", "M5"]
MODEL_ORDER = ["qwen35", "gemma4", "nano", "haiku", "opus"]
VARIANTS = ["plain", "reasoning", "tools", "both"]
BASE_ORDER = ["cash", "bh_1n", "rebal_1n", "price_weighted", "random"]
DASH = "—"


# ---------------------------------------------------------------- loading
def label(agent: str) -> str:
    kind, _, rest = agent.partition(":")
    if kind == "baseline":
        return f"baseline · {rest}"
    model, _, variant = rest.rpartition(":")
    return f"{model} · {variant}"


def _order_key(lab: str):
    kind, _, rest = lab.partition(" · ")
    if kind == "baseline":
        return (0, BASE_ORDER.index(rest) if rest in BASE_ORDER else 99, 0)
    return (1, MODEL_ORDER.index(kind) if kind in MODEL_ORDER else 99, VARIANTS.index(rest) if rest in VARIANTS else 99)


def expected_rows(days: int | None = None) -> list[str]:
    """Agent labels the official plan runs (at `days` if given), in display order."""
    labs = set()
    for st in SPEC["stages"]:
        if days is None or st.get("total_days") == days:
            labs |= {label(a) for a in st["agents"]}
    return sorted(labs, key=_order_key)


def rows_for(days: int, o: pd.DataFrame) -> list[str]:
    """Planned rows for this horizon; if the plan has none (custom data), the labels present in the data."""
    return expected_rows(days) or sorted(set(o["label"]) if len(o) else [], key=_order_key)


def plan_horizons() -> list[int]:
    return sorted({st["total_days"] for st in SPEC["stages"]})


def plan_common_days() -> int:
    """Shortest horizon that every LLM model in the plan runs (a short sample stage for one model is ignored)."""
    per: dict[str, set] = {}
    for st in SPEC["stages"]:
        for a in st["agents"]:
            if a.startswith("llm:"):
                per.setdefault(a.split(":")[1], set()).add(st["total_days"])
    inter = set.intersection(*per.values()) if per else set()
    return min(inter) if inter else min(plan_horizons())


def result_sources() -> tuple[Path, ...]:
    if "TSB_RESULTS" in os.environ:
        return (RESULTS,)
    return (RESULTS, *NANO_RESULTS)


def load() -> pd.DataFrame:
    cols = ["label", "model", "variant", "ic", "market", "seed", "days", "status", "score", "ret", "ruined",
            "ruin_day", "days_played", "max_dd", "fees", "retries", "fallbacks", "margin_calls", "usd", "nw"]
    rows = []
    for source in result_sources():
        if not source.exists():
            continue
        for line in source.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            ok = r.get("status") == "ok"
            init = r["env"]["initial_cash"] if ok else np.nan
            kind, _, rest = r["agent"].partition(":")
            model, variant = ("baseline", rest) if kind == "baseline" else (rest.rpartition(":")[0], rest.rpartition(":")[2])
            rows.append(dict(
                label=label(r["agent"]), model=model, variant=variant, ic=r["env_name"], market=r["case"],
                seed=r["seed"], days=r.get("days", r.get("env", {}).get("total_days")), status=r.get("status"),
                score=r.get("score", np.nan), ret=(r["score"] / init - 1) if ok else np.nan,
                ruined=bool(r.get("ruined", False)), ruin_day=r.get("ruin_day"), days_played=r.get("days_played", np.nan),
                max_dd=r.get("max_drawdown", np.nan), fees=r.get("fees_paid", np.nan),
                retries=r.get("n_invalid_retries", np.nan), fallbacks=r.get("n_invalid_fallbacks", np.nan),
                margin_calls=r.get("margin_calls", np.nan), usd=r.get("run_usd", 0.0), nw=r.get("nw_history")))
    df = pd.DataFrame(rows, columns=cols)
    if len(result_sources()) == 1:
        return df
    completed = df["status"].eq("ok")
    run_key = ["label", "ic", "market", "seed", "days"]
    duplicates = df[completed].duplicated(run_key, keep="last")
    return df.drop(index=duplicates[duplicates].index)


def ok(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["status"] == "ok"] if len(df) else df


def has_data(df: pd.DataFrame) -> bool:
    return len(ok(df)) > 0


def banner(df: pd.DataFrame) -> str:
    sources = result_sources()
    names = ", ".join(f"`{source.name}`" for source in sources if source.exists())
    if not has_data(df):
        return ("> **PLACEHOLDER.** No completed results were found. Every table below shows the planned rows "
                "with — until the official run is committed. See the *Reproduce* page.")
    o = ok(df)
    bad = len(df) - len(o)
    return (f"> Loaded **{len(o):,}** completed runs from {names} ({o['label'].nunique()} agents, "
            f"{o['market'].nunique()} markets, horizons {[int(x) for x in sorted(o['days'].dropna().astype(int).unique())]})"
            + (f"; **{bad}** incomplete/failed attempts excluded from performance tables." if bad else "."))


# ---------------------------------------------------------------- horizons
def common_days(df: pd.DataFrame) -> tuple[int, str]:
    """Shortest horizon that EVERY model with results ran (baselines excluded)."""
    o = ok(df)
    o = o[o["model"] != "baseline"] if len(o) else o
    if not len(o):
        return plan_common_days(), "plan (no results yet)"
    sets = [set(g["days"].astype(int)) for _, g in o.groupby("model")]
    inter = set.intersection(*sets)
    if inter:
        return min(inter), "shortest horizon run by every model"
    return int(min(o["days"])), "no horizon shared by all models; using the shortest horizon run by any model"


def full_days(df: pd.DataFrame) -> int:
    o = ok(df)
    o = o[o["model"] != "baseline"] if len(o) else o
    return int(o["days"].max()) if len(o) else max(plan_horizons())


# ---------------------------------------------------------------- tables
def _md(df: pd.DataFrame):
    from IPython.display import Markdown
    return Markdown(df.to_markdown())


def _sel(df, days, markets=CORE):
    o = ok(df)
    return o[(o["days"] == days) & (o["market"].isin(markets))] if len(o) else o


def perf_table(df: pd.DataFrame, days: int):
    """Rows: agents planned at this horizon. Columns: ICs. Cell: mean final net worth (mean return) n=runs.
    Pooled over the five core markets and all seeds."""
    o = _sel(df, days)
    rows = rows_for(days, o)
    out = pd.DataFrame(DASH, index=pd.Index(rows, name="agent"), columns=ICS)
    if len(o):
        for (lab, ic), g in o.groupby(["label", "ic"]):
            if lab in out.index:
                out.loc[lab, ic] = f"${g['score'].mean():,.0f} ({g['ret'].mean():+.0%}) n={len(g)}"
    return _md(out)


def ruin_table(df: pd.DataFrame, days: int):
    o = _sel(df, days)
    rows = rows_for(days, o)
    out = pd.DataFrame(DASH, index=pd.Index(rows, name="agent"), columns=ICS)
    if len(o):
        for (lab, ic), g in o.groupby(["label", "ic"]):
            if lab in out.index:
                r = g[g["ruined"]]
                out.loc[lab, ic] = f"{len(r)}/{len(g)}" + (f" (mean day {r['ruin_day'].mean():.0f})" if len(r) else "")
    return _md(out)


def market_table(df: pd.DataFrame, days: int, ic: str):
    o = _sel(df, days)
    o = o[o["ic"] == ic] if len(o) else o
    rows = rows_for(days, o)
    out = pd.DataFrame(DASH, index=pd.Index(rows, name="agent"), columns=CORE)
    if len(o):
        for (lab, m), g in o.groupby(["label", "market"]):
            if lab in out.index:
                out.loc[lab, m] = f"{g['ret'].mean():+.0%}"
    return _md(out)


def beat_table(df: pd.DataFrame, days: int):
    """Share of (IC, market, seed) cells in which the agent's score beats the best baseline of that cell."""
    o = _sel(df, days)
    rows = [r for r in rows_for(days, o) if not r.startswith("baseline")]
    out = pd.DataFrame(DASH, index=pd.Index(rows, name="agent"), columns=ICS)
    if len(o):
        key = ["ic", "market", "seed"]
        best = o[o["model"] == "baseline"].groupby(key)["score"].max().rename("best")
        a = o[o["model"] != "baseline"].join(best, on=key).dropna(subset=["best"])
        a["win"] = a["score"] > a["best"]
        for (lab, ic), g in a.groupby(["label", "ic"]):
            if lab in out.index:
                out.loc[lab, ic] = f"{int(g['win'].sum())}/{len(g)}"
    return _md(out)


def variant_table(df: pd.DataFrame, days: int):
    """Mean return per model and variant, pooled over ICs/markets, and the change from plain."""
    o = _sel(df, days)
    o = o[o["model"] != "baseline"] if len(o) else o
    out = pd.DataFrame(DASH, index=pd.Index([m for m in MODEL_ORDER], name="model"), columns=VARIANTS)
    if len(o):
        for (m, v), g in o.groupby(["model", "variant"]):
            out.loc[m, v] = f"{g['ret'].mean():+.1%} (n={len(g)})"
    return _md(out)


def reliability_table(df: pd.DataFrame, days: int):
    o = _sel(df, days)
    o = o[o["model"] != "baseline"] if len(o) else o
    rows = [r for r in rows_for(days, o) if not r.startswith("baseline")]
    out = pd.DataFrame(DASH, index=pd.Index(rows, name="agent"),
                       columns=["fallback days per 100", "retries per 100 days", "margin calls per run", "max drawdown"])
    if len(o):
        for lab, g in o.groupby("label"):
            if lab in out.index:
                d = g["days_played"].sum()
                out.loc[lab] = [f"{100 * g['fallbacks'].sum() / d:.1f}", f"{100 * g['retries'].sum() / d:.1f}",
                                f"{g['margin_calls'].mean():.2f}", f"{g['max_dd'].mean():.0%}"]
    return _md(out)


def seed_sd_table(df: pd.DataFrame, days: int):
    """Std. dev. of return across seeds (pooled over (IC, market) cells that have >=2 seeds)."""
    o = _sel(df, days)
    rows = rows_for(days, o)
    out = pd.DataFrame(DASH, index=pd.Index(rows, name="agent"), columns=["sd of return across seeds", "cells with >=2 seeds", "n seeds (max)"])
    if len(o):
        for lab, g in o.groupby("label"):
            sds = [c["ret"].std(ddof=1) for _, c in g.groupby(["ic", "market"]) if len(c) >= 2]
            out.loc[lab] = [f"{np.mean(sds):.1%}" if sds else "n/a (1 seed)", str(len(sds)), str(g.groupby(["ic", "market"]).size().max())]
    return _md(out)


def borrowed_band_table(df: pd.DataFrame, days: int):
    """Opus has 1 seed: borrow the seed-to-seed sd of the cheaper API models (ASSUMPTION, bible 8.2)."""
    o = _sel(df, days)
    out = pd.DataFrame(DASH, index=pd.Index(ICS, name="IC"), columns=["borrowed sd of return (nano+haiku plain)"])
    if len(o):
        c = o[o["variant"].eq("plain") & o["model"].isin(["nano", "haiku"])]
        for ic in ICS:
            sds = [g["ret"].std(ddof=1) for _, g in c[c["ic"] == ic].groupby(["model", "market"]) if len(g) >= 2]
            if sds:
                out.loc[ic] = f"{np.mean(sds):.1%}  (ASSUMED to apply to Opus)"
    return _md(out)


def cost_table(df: pd.DataFrame):
    rows = [m for m in MODEL_ORDER]
    out = pd.DataFrame(DASH, index=pd.Index(rows, name="model"),
                       columns=["runs", "actual USD", "planned USD (est.)", "cap USD"])
    plan = _planned_usd()
    for m in rows:
        out.loc[m, "planned USD (est.)"] = f"{plan.get(m, 0):.2f}" if plan else DASH
        out.loc[m, "cap USD"] = str(MODELS[m].get("budget_usd", "free"))
    if len(df):
        for m, g in df[df["model"] != "baseline"].groupby("model"):
            out.loc[m, "runs"] = str(len(g))
            out.loc[m, "actual USD"] = f"{g['usd'].sum():.2f}"
    return _md(out)


def _planned_usd() -> dict:
    try:
        import sys
        sys.path.insert(0, str(ROOT))
        from tradingsimbench.budget import plan
        from tradingsimbench.agents.clients import load_models
        _, per_model, _ = plan(SPEC, load_models(str(ROOT / "configs" / "models.json")), 50.0)
        return per_model
    except Exception:
        return {}


def facts() -> dict:
    return dict(n_ic=len(ICS), n_core=len(CORE), n_models=len(MODEL_ORDER), horizons=plan_horizons(),
                n_agents=len(expected_rows()))


# ---------------------------------------------------------------- figures
def _placeholder_fig(msg: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.text(0.5, 0.5, f"PLACEHOLDER\n{msg}", ha="center", va="center", fontsize=12, color="gray")
    ax.set_axis_off()
    return fig


def fig_returns(df: pd.DataFrame, days: int):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    o = _sel(df, days)
    if not len(o):
        return _placeholder_fig(f"mean return by agent and IC at {days} days")
    labs = [l for l in rows_for(days, o) if l in set(o["label"])]
    x = np.arange(len(labs))
    fig, ax = plt.subplots(figsize=(max(7, 0.55 * len(labs) + 2), 4))
    for i, ic in enumerate(ICS):
        vals = [o[(o["label"] == l) & (o["ic"] == ic)]["ret"].mean() for l in labs]
        ax.bar(x + (i - 1) * 0.27, vals, 0.27, label=ic)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labs, rotation=60, ha="right")
    ax.set_ylabel("mean return")
    ax.set_title(f"Mean return by agent and initial condition ({days} days, core markets)")
    ax.legend()
    fig.tight_layout()
    return fig


def fig_survival(df: pd.DataFrame, days: int):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    o = _sel(df, days)
    if not len(o):
        return _placeholder_fig(f"share of accounts still alive by day ({days} days)")
    fig, ax = plt.subplots(figsize=(7, 4))
    grid = np.arange(0, days + 1)
    for lab, g in o.groupby("label"):
        end = np.where(g["ruined"], g["ruin_day"].fillna(days), np.inf)
        ax.step(grid, [np.mean(end > d) for d in grid], where="post", label=lab)
    ax.set_xlabel("day")
    ax.set_ylabel("fraction not ruined")
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=6, ncol=2)
    ax.set_title(f"Survival ({days} days, all ICs, core markets)")
    fig.tight_layout()
    return fig


def fig_equity(df: pd.DataFrame, days: int, ic: str, market: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    o = _sel(df, days)
    o = o[(o["ic"] == ic) & (o["market"] == market)] if len(o) else o
    if not len(o):
        return _placeholder_fig(f"median net worth path, {ic} / {market}, {days} days")
    fig, ax = plt.subplots(figsize=(7, 4))
    for lab, g in o.groupby("label"):
        paths = [np.pad(np.array(p, float), (0, days + 1 - len(p)), constant_values=0.0)[: days + 1] for p in g["nw"] if p]
        if paths:
            ax.plot(np.median(paths, axis=0), label=lab, lw=1)
    ax.set_xlabel("day")
    ax.set_ylabel("net worth ($)")
    ax.set_title(f"Median net worth, {ic} / {market} ({days} days)")
    ax.legend(fontsize=6, ncol=2)
    fig.tight_layout()
    return fig
