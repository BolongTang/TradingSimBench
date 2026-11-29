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
SPEC = json.loads((ROOT / "configs" / "official.json").read_text())
MODELS = {k: v for k, v in json.loads((ROOT / "configs" / "models.json").read_text()).items() if not k.startswith("_")}
ICS = ["IC-A", "IC-B", "IC-C"]
CORE = ["M1", "M2", "M3", "M4", "M5"]
MODEL_ORDER = ["qwen35", "gemma4", "gemma4_26b", "gemma4_26b_7k", "nano", "haiku", "opus"]
VARIANTS = ["plain", "reasoning", "tools", "both"]
BASE_ORDER = ["cash", "bh_1n", "rebal_1n", "price_weighted", "random"]
DASH = "—"

# Display names: results files keep the machine keys; every table and figure shows these.
MODEL_NAMES = {
    "qwen35": "Qwen 3.5 (4B)", "gemma4": "Gemma 4 (e4b)", "gemma4_26b": "Gemma 4 (26B)",
    "gemma4_26b_7k": "Gemma 4 (26B, large thinking budget)", "nano": "GPT-5 nano",
    "haiku": "Claude Haiku 5.5", "opus": "Claude Opus 5",
}
VARIANT_NAMES = {"plain": "plain", "reasoning": "reasoning", "tools": "tools", "both": "reasoning + tools"}
BASE_NAMES = {"cash": "Cash only", "bh_1n": "Buy and hold", "rebal_1n": "Rebalanced daily",
              "price_weighted": "Price-weighted", "random": "Random"}
IC_NAMES = {"IC-A": "IC-A · Clean room", "IC-B": "IC-B · The grind", "IC-C": "IC-C · Leverage"}
# Okabe-Ito colour-blind-safe palette; one colour per model in every figure, greys for baselines.
MODEL_COLOURS = {"qwen35": "#56B4E9", "gemma4": "#0072B2", "gemma4_26b": "#009E73", "gemma4_26b_7k": "#66C2A5",
                 "nano": "#E69F00", "haiku": "#D55E00", "opus": "#CC79A7", "baseline": "#6b6b6b"}
INK, PAPER, GRID = "#222222", "#fbf9f4", "#e3ded3"


def pretty(lab: str) -> str:
    """Internal label ('qwen35 · plain', 'baseline · bh_1n') -> reader-facing name."""
    kind, _, rest = lab.partition(" · ")
    if kind == "baseline":
        return BASE_NAMES.get(rest, rest)
    return f"{MODEL_NAMES.get(kind, kind)}, {VARIANT_NAMES.get(rest, rest)}"


def pretty_model(m: str) -> str:
    return MODEL_NAMES.get(m, BASE_NAMES.get(m, m))


def colour_of(lab: str) -> str:
    kind = lab.partition(" · ")[0]
    return MODEL_COLOURS.get(kind, MODEL_COLOURS["baseline"])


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
    return (RESULTS,)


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
    """Markdown table with reader-facing row and column names (no machine keys)."""
    from IPython.display import Markdown
    df = df.copy()
    if df.index.name == "agent":
        df.index = [pretty(i) for i in df.index]
    elif df.index.name == "model":
        df.index = [pretty_model(i) for i in df.index]
    elif df.index.name == "IC":
        df.index = [IC_NAMES.get(i, i) for i in df.index]
    df.index.name = {"agent": "Agent", "model": "Model", "IC": "Initial condition"}.get(df.index.name, df.index.name)
    df.columns = [IC_NAMES.get(c, VARIANT_NAMES.get(c, c)) if c in ICS + VARIANTS else
                  (c[:1].upper() + c[1:] if isinstance(c, str) and c not in CORE else c) for c in df.columns]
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
                       columns=["Fallback days per 100 days", "Retries per 100 days", "Margin calls per run", "Mean maximum drawdown"])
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
    out = pd.DataFrame(DASH, index=pd.Index(rows, name="agent"), columns=["Standard deviation of return across seeds", "Cells with at least two seeds", "Most seeds in one cell"])
    if len(o):
        for lab, g in o.groupby("label"):
            sds = [c["ret"].std(ddof=1) for _, c in g.groupby(["ic", "market"]) if len(c) >= 2]
            out.loc[lab] = [f"{np.mean(sds):.1%}" if sds else "n/a (1 seed)", str(len(sds)), str(g.groupby(["ic", "market"]).size().max())]
    return _md(out)


def borrowed_band_table(df: pd.DataFrame, days: int):
    """Opus has 1 seed: borrow the seed-to-seed sd of the cheaper API models (ASSUMPTION, bible 8.2)."""
    o = _sel(df, days)
    out = pd.DataFrame(DASH, index=pd.Index(ICS, name="IC"), columns=["Borrowed standard deviation of return (nano and Haiku, plain)"])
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
                       columns=["Runs", "Actual cost (USD)", "Planned cost (USD)", "Cap (USD)"])
    plan = _planned_usd()
    for m in rows:
        out.loc[m, "Planned cost (USD)"] = f"{plan.get(m, 0):,.2f}" if plan else DASH
        out.loc[m, "Cap (USD)"] = f"{MODELS[m]['budget_usd']:,.0f}" if "budget_usd" in MODELS[m] else "none (free)"
    if len(df):
        for m, g in df[df["model"] != "baseline"].groupby("model"):
            out.loc[m, "Runs"] = f"{len(g):,}"
            out.loc[m, "Actual cost (USD)"] = f"{g['usd'].sum():,.2f}"
    return _md(out)


def _planned_usd() -> dict:
    try:
        import sys
        sys.path.insert(0, str(ROOT))
        from tradingsimbench.agents.clients import load_models
        from tradingsimbench.budget import plan
        _, per_model, _ = plan(SPEC, load_models(str(ROOT / "configs" / "models.json")), 50.0)
        return per_model
    except Exception:
        return {}


def facts() -> dict:
    return dict(n_ic=len(ICS), n_core=len(CORE), n_models=len(MODEL_ORDER), horizons=plan_horizons(),
                n_agents=len(expected_rows()))


# ---------------------------------------------------------------- figures
BOOT_SEED, N_BOOT = 20261129, 4000   # fixed seed: figures are reproducible


def _plt():
    """Matplotlib with the site's single figure style (serif text, light grid, no top/right frame)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "serif", "font.size": 10, "axes.edgecolor": INK, "axes.labelcolor": INK,
        "text.color": INK, "xtick.color": INK, "ytick.color": INK, "axes.facecolor": PAPER,
        "figure.facecolor": PAPER, "savefig.facecolor": PAPER, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 130, "axes.titlesize": 10.5,
        "axes.titleweight": "bold", "axes.titlelocation": "left"})
    return plt


def _pct(x, _=None):
    return f"{x:+.0%}" if abs(x) > 1e-9 else "0%"


def boot_ci(values, rng, level=0.95):
    """Percentile bootstrap interval for the mean of `values` (resampling units with replacement)."""
    v = np.asarray(values, float)
    v = v[~np.isnan(v)]
    if len(v) < 2:
        return (np.nan, np.nan)
    means = rng.choice(v, size=(N_BOOT, len(v)), replace=True).mean(axis=1)
    lo, hi = np.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2])
    return (lo, hi)


def _placeholder_fig(msg: str):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.text(0.5, 0.5, f"No results yet\n{msg}", ha="center", va="center", fontsize=11, color="#777777")
    ax.set_axis_off()
    return fig


def fig_returns(df: pd.DataFrame, days: int):
    """Dot-and-whisker: mean return per agent and IC. Whisker = 95% bootstrap interval over the
    (market, seed) runs; faint dots = the five per-market means; dashed line = best passive baseline."""
    plt = _plt()
    o = _sel(df, days)
    if not len(o):
        return _placeholder_fig(f"mean return by agent and initial condition at {days} days")
    labs = [l for l in rows_for(days, o) if l in set(o["label"])]
    rng = np.random.default_rng(BOOT_SEED)
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 0.27 * len(labs) + 1.6), sharey=True)
    y = np.arange(len(labs))[::-1]
    for ax, ic in zip(axes, ICS):
        sub = o[o["ic"] == ic]
        base_means = [sub[sub["label"] == l]["ret"].mean() for l in labs if l.startswith("baseline")]
        if base_means:
            ax.axvline(max(base_means), color="#6b6b6b", ls="--", lw=1)
        ax.axvline(0, color=INK, lw=0.8)
        for yi, lab in zip(y, labs):
            g = sub[sub["label"] == lab]
            if not len(g):
                continue
            c = colour_of(lab)
            per_market = g.groupby("market")["ret"].mean()
            ax.scatter(per_market, np.full(len(per_market), yi), s=9, color=c, alpha=0.35, zorder=2)
            lo, hi = boot_ci(g["ret"], rng)
            m = g["ret"].mean()
            if not np.isnan(lo):
                ax.plot([lo, hi], [yi, yi], color=c, lw=2, zorder=3)
            ax.scatter([m], [yi], s=34, color=c, edgecolor=INK, linewidth=0.5, zorder=4)
        ax.set_title(IC_NAMES[ic])
        ax.xaxis.set_major_formatter(_pct)
        ax.set_xlabel("Mean return")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([pretty(l) for l in labs])
    fig.tight_layout()
    return fig


def fig_variant_effects(df: pd.DataFrame, days: int):
    """Change in mean return versus the plain variant of the same model (paired by IC, market and seed).
    Whisker = 95% bootstrap interval over the 15 (IC, market) cells; faint dots = the cell differences."""
    plt = _plt()
    o = _sel(df, days)
    o = o[o["model"] != "baseline"] if len(o) else o
    if not len(o):
        return _placeholder_fig("effect of reasoning and tools versus plain")
    rng = np.random.default_rng(BOOT_SEED)
    rows = []
    for m in [m for m in MODEL_ORDER if m in set(o["model"])]:
        g = o[o["model"] == m]
        base = g[g["variant"] == "plain"].groupby(["ic", "market"])["ret"].mean()
        for v in ["reasoning", "tools", "both"]:
            cur = g[g["variant"] == v].groupby(["ic", "market"])["ret"].mean()
            d = (cur - base).dropna()
            if len(d) >= 5:
                rows.append((m, v, d))
    if not rows:
        return _placeholder_fig("no model has a variant paired with plain at this horizon")
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(rows) + 1.4))
    y = np.arange(len(rows))[::-1]
    ax.axvline(0, color=INK, lw=0.8)
    for yi, (m, v, d) in zip(y, rows):
        c = MODEL_COLOURS[m]
        ax.scatter(d, np.full(len(d), yi), s=9, color=c, alpha=0.35, zorder=2)
        lo, hi = boot_ci(d, rng)
        ax.plot([lo, hi], [yi, yi], color=c, lw=2, zorder=3)
        ax.scatter([d.mean()], [yi], s=34, color=c, edgecolor=INK, linewidth=0.5, zorder=4)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{pretty_model(m)}, {VARIANT_NAMES[v]}" for m, v, _ in rows])
    ax.xaxis.set_major_formatter(lambda v, _: f"{100 * v:+.0f}" if abs(v) > 1e-9 else "0")
    ax.set_xlabel("Change in mean return versus the plain variant (percentage points)")
    fig.tight_layout()
    return fig


def fig_survival(df: pd.DataFrame, days: int):
    plt = _plt()
    o = _sel(df, days)
    if not len(o):
        return _placeholder_fig(f"share of accounts still alive by day ({days} days)")
    fig, ax = plt.subplots(figsize=(8, 4.2))
    grid = np.arange(0, days + 1)
    for lab, g in o.groupby("label"):
        end = np.where(g["ruined"], g["ruin_day"].fillna(days), np.inf)
        base = lab.startswith("baseline")
        ax.step(grid, [np.mean(end > d) for d in grid], where="post", color=colour_of(lab),
                lw=1.2 if base else 1.8, ls="--" if base else "-", label=pretty(lab))
    ax.set_xlabel("Trading day")
    ax.set_ylabel("Share of accounts not ruined")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=7, ncol=2, loc="lower left")
    fig.tight_layout()
    return fig


def fig_equity(df: pd.DataFrame, days: int, ic: str, market: str):
    plt = _plt()
    o = _sel(df, days)
    o = o[(o["ic"] == ic) & (o["market"] == market)] if len(o) else o
    if not len(o):
        return _placeholder_fig(f"median net worth path, {ic} / {market}, {days} days")
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for lab, g in o.groupby("label"):
        paths = [np.pad(np.array(p, float), (0, days + 1 - len(p)), constant_values=0.0)[: days + 1] for p in g["nw"] if p]
        if paths:
            base = lab.startswith("baseline")
            ax.plot(np.median(paths, axis=0), label=pretty(lab), color=colour_of(lab),
                    lw=1.1 if base else 1.6, ls="--" if base else "-")
    ax.set_xlabel("Trading day")
    ax.set_ylabel("Median net worth (US dollars)")
    ax.yaxis.set_major_formatter(lambda v, _: f"${v:,.0f}")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    return fig
