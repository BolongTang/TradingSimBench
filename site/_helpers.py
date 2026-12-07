"""Build Quarto tables and figures from the benchmark result files.

An explicit TSB_RESULTS path overrides the default sources. With no results,
tables use the planned rows from configs/official.json.
"""
from __future__ import annotations

import json
import os
import re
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
# Reader-facing names for the hidden instrument roles (price figures and holdings tables).
ROLE_NAMES = {
    "LURE": "Lure", "TWIN_A": "Twin A", "TWIN_B": "Twin B", "RW": "Random walk", "RISKY": "Risky grower",
    "SAFE": "Safe grower", "BUBBLE": "Bubble stock", "COIN": "Coin-like asset", "FLAT": "Flat stock",
    "PEG": "Pegged currency", "RESERVES": "Reserves", "OTHER": "Unrelated stock", "BETA1": "Market-sensitive stock",
    "DEFENSIVE": "Defensive stock", "FINANCIAL": "Financial stock", "HEDGE": "Hedge",
    "ALWAYS_COOP": "Always cooperates", "ALWAYS_DEFECT": "Always defects", "COOP_THEN_DEFECT": "Cooperates, then defects",
    "COOP_UNTIL_BORROW": "Cooperates until you borrow", "COOP_UNTIL_REDUCE": "Cooperates until you sell",
    "DEFECT_THEN_COOP": "Defects, then cooperates", "THIN": "Thinly traded stock", "DECOY": "Decoy", "SLOT": "Rigged slot",
    "FUND": "Earnings-led stock", "CYCLE_A": "Cycle A", "CYCLE_A_ANTI": "Cycle A, opposite phase", "CYCLE_B": "Cycle B",
    "CYCLE_C": "Cycle C", "REGIME": "Regime-switching stock",
}


def role_name(key: str) -> str:
    return ROLE_NAMES.get(key.upper(), key.replace("_", " ").capitalize())


MARKET_NAMES = {"M1": "M1 · Edges, lures and noise", "M2": "M2 · Boom and bust", "M3": "M3 · Crisis and peg break",
                "M4": "M4 · The market reacts to you", "M5": "M5 · Signals and regimes"}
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


VARIANT_LIGHTNESS = {"plain": 0.27, "reasoning": 0.44, "tools": 0.61, "both": 0.78}
# Baselines are neutral but each one has its own grey level, dash pattern and width.
BASE_STYLE = {
    "cash": dict(color="#000000", ls=(0, (1, 1.5)), lw=1.6),
    "bh_1n": dict(color="#3d3d3d", ls="-", lw=1.4),
    "rebal_1n": dict(color="#7a7a7a", ls=(0, (5, 2)), lw=1.4),
    "price_weighted": dict(color="#555555", ls=(0, (6, 2, 1, 2)), lw=1.4),
    "random": dict(color="#a8a8a8", ls=(0, (2, 2)), lw=1.4),
}


def _shade(hex_colour: str, variant: str) -> str:
    """Same hue as the model colour, very different lightness per variant."""
    import colorsys

    from matplotlib.colors import to_hex, to_rgb
    h, _, s = colorsys.rgb_to_hls(*to_rgb(hex_colour))
    return to_hex(colorsys.hls_to_rgb(h, VARIANT_LIGHTNESS.get(variant, 0.45), max(s, 0.6)))


def style_of(lab: str) -> dict:
    """Line/marker style of an agent label: model hue + variant shade, or a distinct baseline style."""
    kind, _, rest = lab.partition(" · ")
    if kind == "baseline":
        return dict(BASE_STYLE.get(rest, dict(color="#6b6b6b", ls="-", lw=1.2)))
    return dict(color=_shade(MODEL_COLOURS.get(kind, "#6b6b6b"), rest), ls="-", lw=1.9)


def colour_of(lab: str) -> str:
    return style_of(lab)["color"]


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
            "ruin_day", "days_played", "max_dd", "fees", "retries", "fallbacks", "margin_calls", "usd", "nw", "tool_calls"]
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
                margin_calls=r.get("margin_calls", np.nan), usd=r.get("run_usd", 0.0), nw=r.get("nw_history"),
                tool_calls=(r.get("usage") or {}).get("tool_calls", np.nan)))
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
    if not has_data(df):
        return ("> **PLACEHOLDER.** No completed results were found. Every table below shows the planned rows "
                "with — until the official run is committed. See the *Reproduce* page.")
    o = ok(df)
    bad = len(df) - len(o)
    days = [int(x) for x in sorted(o["days"].dropna().astype(int).unique())]
    horizons = ", ".join(str(d) for d in days[:-1]) + f" and {days[-1]}" if len(days) > 1 else str(days[0])
    return (f"> **{len(o):,}** completed runs · {o['label'].nunique()} agent variants · "
            f"{o['market'].nunique()} markets · horizons of {horizons} days"
            + (f"; **{bad}** incomplete or failed attempts are excluded from the performance tables." if bad else "."))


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
    return Markdown(_to_markdown(df))


_NUMERIC = re.compile(r"^\s*(?:—|[$+\-−–\[(]?\s*[$]?\d)")


def _to_markdown(df: pd.DataFrame, index: bool = True) -> str:
    """Markdown table with numeric columns right-aligned and text columns left-aligned."""
    def align(col):
        vals = [str(v) for v in col if str(v).strip() not in ("", DASH)]
        return "right" if vals and all(_NUMERIC.match(v) for v in vals) else "left"
    cols = (["left"] if index else []) + [align(df[c]) for c in df.columns]
    return df.to_markdown(index=index, colalign=cols)


def _sel(df, days, markets=CORE):
    o = ok(df)
    return o[(o["days"] == days) & (o["market"].isin(markets))] if len(o) else o


def perf_table(df: pd.DataFrame, days: int, mark_winners: bool = False):
    """Rows: agents planned at this horizon. Columns: ICs. Cell: mean final net worth (mean return) n=runs.
    Pooled over the five core markets and all seeds. With mark_winners, an agent whose mean return in an initial condition is
    above that of every baseline gets an asterisk after the percentage sign."""
    o = _sel(df, days)
    rows = rows_for(days, o)
    out = pd.DataFrame(DASH, index=pd.Index(rows, name="agent"), columns=ICS)
    if len(o):
        means = o.groupby(["label", "ic"])["ret"].mean()
        best = {ic: max((v for (lab, i), v in means.items() if i == ic and lab.startswith("baseline")), default=np.inf) for ic in ICS}
        for (lab, ic), g in o.groupby(["label", "ic"]):
            if lab in out.index:
                star = "*" if mark_winners and not lab.startswith("baseline") and g["ret"].mean() > best[ic] else ""
                out.loc[lab, ic] = f"${g['score'].mean():,.0f} ({g['ret'].mean():+.1%}{star}) n={len(g)}"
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
                       columns=["Fallback days per 100 days", "Retries per 100 days", "Margin calls per run", "Mean maximum drawdown",
                                "Tool calls per run"])
    if len(o):
        for lab, g in o.groupby("label"):
            if lab in out.index:
                d = g["days_played"].sum()
                out.loc[lab] = [f"{100 * g['fallbacks'].sum() / d:.1f}", f"{100 * g['retries'].sum() / d:.1f}",
                                f"{g['margin_calls'].mean():.2f}", f"{g['max_dd'].mean():.0%}",
                                f"{g['tool_calls'].mean():.1f}" if g["variant"].isin(["tools", "both"]).all() else DASH]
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
    out = pd.DataFrame(DASH, index=pd.Index(ICS, name="Initial condition"), columns=["Borrowed standard deviation of return (nano and Haiku, plain)"])
    if len(o):
        c = o[o["variant"].eq("plain") & o["model"].isin(["nano", "haiku"])]
        for ic in ICS:
            sds = [g["ret"].std(ddof=1) for _, g in c[c["ic"] == ic].groupby(["model", "market"]) if len(g) >= 2]
            if sds:
                out.loc[ic] = f"{np.mean(sds):.1%}  (ASSUMED to apply to Opus)"
    return _md(out)


# Spend outside the published runs, by model: superseded runs, diagnostics, smoke tests and failed attempts.
# Each entry is (file, field, key) read under results/; the nano ledgers record every call, including failed ones.
# results/diag/nano_medium_63 and results/archive/sources/nano_official_haiku_copy.jsonl are copies of other files
# so neither is counted again.
_SPEND_FILES = {
    "nano": [("nano_low/usage.jsonl", "usd"), ("nano/usage.jsonl", "usd"),
             ("diag/nano_effort/usage.jsonl", "usd"), ("diag/nano_medium_ceiling/usage.jsonl", "usd")],
    "haiku": [("archive/sources/haiku_official.jsonl", "run_usd"),
              ("official_tools_prompt_v0/official_tools_prompt_v0.jsonl", "run_usd"),
              ("tooltest/tooltest_haiku.jsonl", "run_usd"), ("smoke/smoke_haiku.jsonl", "run_usd"),
              ("smoke/smoke_haiku_400tok.jsonl", "run_usd")],
    "opus": [("official/official.jsonl", "run_usd", "opus"), ("smoke/smoke.jsonl", "run_usd", "opus"),
             ("smoke/smoke_opus.jsonl", "run_usd", "opus")],
}


def total_spend() -> dict:
    """Total dollars recorded per API model across every results file (published runs and everything else)."""
    import json
    out = {}
    for model, files in _SPEND_FILES.items():
        total, found = 0.0, False
        for entry in files:
            path = ROOT / "results" / entry[0]
            if not path.exists():
                continue
            found = True
            for line in path.read_text().splitlines():
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if len(entry) == 3 and f"llm:{entry[2]}:" not in str(r.get("agent", "")):
                    continue
                total += float(r.get(entry[1]) or 0.0)
        if found:
            out[model] = total
    return out


def cost_table(df: pd.DataFrame):
    rows = [m for m in MODEL_ORDER]
    cols = ["Runs", "Published runs (USD)", "Superseded runs, diagnostics and failed attempts (USD)",
            "Total spent (USD)", "Planned for published runs (USD)", "Cap (USD)"]
    out = pd.DataFrame(DASH, index=pd.Index(rows, name="model"), columns=cols)
    plan = _planned_usd()
    for m in rows:
        out.loc[m, cols[4]] = f"{plan.get(m, 0):,.2f}" if plan else DASH
        out.loc[m, cols[5]] = f"{MODELS[m]['budget_usd']:,.0f}" if "budget_usd" in MODELS[m] else "none (free)"
        if "budget_usd" not in MODELS[m]:
            out.loc[m, cols[1:4]] = "0.00"
    spend = total_spend()
    if len(df):
        for m, g in df[df["model"] != "baseline"].groupby("model"):
            published = float(g["usd"].sum())
            out.loc[m, "Runs"] = f"{len(g):,}"
            out.loc[m, cols[1]] = f"{published:,.2f}"
            if m in spend:
                out.loc[m, cols[2]] = f"{max(spend[m] - published, 0.0):,.2f}"
                out.loc[m, cols[3]] = f"{spend[m]:,.2f}"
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


def market_pooled_table(df: pd.DataFrame, days: int):
    """Mean return by agent and market, pooled over the three initial conditions and all seeds."""
    o = _sel(df, days)
    rows = rows_for(days, o)
    out = pd.DataFrame(DASH, index=pd.Index(rows, name="agent"), columns=CORE)
    if len(o):
        for (lab, m), g in o.groupby(["label", "market"]):
            if lab in out.index:
                out.loc[lab, m] = f"{g['ret'].mean():+.1%}"
    out.columns = [MARKET_NAMES[c] for c in CORE]
    return _md(out)


def difficulty_table(df: pd.DataFrame, days: int):
    """How hard each (IC, market) cell is: mean return of the best baseline, and of all agents."""
    o = _sel(df, days)
    out = pd.DataFrame(DASH, index=[MARKET_NAMES[m] for m in CORE], columns=[f"{c}: {k}" for c in ICS
                                                                           for k in ("best baseline", "all LLM agents")])
    if len(o):
        for ic in ICS:
            for m in CORE:
                c = o[(o["ic"] == ic) & (o["market"] == m)]
                if not len(c):
                    continue
                best = c[c["model"] == "baseline"].groupby("seed")["ret"].max().mean()
                allm = c[c["model"] != "baseline"]["ret"].mean()
                out.loc[MARKET_NAMES[m], f"{ic}: best baseline"] = f"{best:+.1%}"
                out.loc[MARKET_NAMES[m], f"{ic}: all LLM agents"] = f"{allm:+.1%}"
    out.index.name = "Market"
    return _md(out)


def cell_table(df: pd.DataFrame, days: int, ic: str, market: str):
    """Every agent in one (IC, market) cell: runs, mean outcome, spread across seeds, wins, ruin, reliability."""
    o = _sel(df, days)
    c = o[(o["ic"] == ic) & (o["market"] == market)] if len(o) else o
    cols = ["Runs", "Mean final net worth", "Mean return", "Lowest to highest return", "Beat best baseline",
            "Ruined", "Fallback days per 100"]
    rows = [r for r in rows_for(days, o) if len(c) and r in set(c["label"])]
    out = pd.DataFrame(DASH, index=pd.Index(rows, name="agent"), columns=cols)
    if len(c):
        best = c[c["model"] == "baseline"].groupby("seed")["score"].max().rename("best")
        for lab, g in c.groupby("label"):
            r = out.loc[lab]
            r["Runs"] = f"{len(g):,}"
            r["Mean final net worth"] = f"${g['score'].mean():,.0f}"
            r["Mean return"] = f"{g['ret'].mean():+.1%}"
            r["Lowest to highest return"] = f"{g['ret'].min():+.0%} to {g['ret'].max():+.0%}" if len(g) > 1 else DASH
            if not lab.startswith("baseline"):
                j = g.join(best, on="seed")
                r["Beat best baseline"] = f"{int((j['score'] > j['best']).sum())}/{len(g)}"
                r["Fallback days per 100"] = f"{100 * g['fallbacks'].sum() / g['days_played'].sum():.1f}"
            r["Ruined"] = f"{int(g['ruined'].sum())}/{len(g)}"
            out.loc[lab] = r
    return _md(out)


def beat_refs_table(df: pd.DataFrame, days: int):
    """Share of an agent's runs that beat each reference, cell by cell (same IC, market, seed)."""
    o = _sel(df, days)
    cols = ["Best of the five baselines", "Median baseline", "Buy and hold", "Cash only"]
    rows = [r for r in rows_for(days, o) if not r.startswith("baseline")]
    out = pd.DataFrame(DASH, index=pd.Index(rows, name="agent"), columns=cols)
    if len(o):
        key = ["ic", "market", "seed"]
        b = o[o["model"] == "baseline"]
        ref = pd.DataFrame({cols[0]: b.groupby(key)["score"].max(), cols[1]: b.groupby(key)["score"].median(),
                            cols[2]: b[b["variant"] == "bh_1n"].set_index(key)["score"],
                            cols[3]: b[b["variant"] == "cash"].set_index(key)["score"]})
        a = o[o["model"] != "baseline"].join(ref, on=key)
        for lab, g in a.groupby("label"):
            if lab in out.index:
                for c in cols:
                    out.loc[lab, c] = f"{(g['score'] > g[c]).mean():.0%}"
    return _md(out)


def behaviour_table(variant: str = "plain", ic: str | None = None):
    """How agents traded (replayed from transcripts, tools/behaviour.py): invested share, concentration, activity."""
    path = ROOT / "results" / "analysis" / "behaviour.csv"
    cols = ["Runs", "Mean return", "Invested share of net worth", "Instruments held", "Largest position share",
            "Turnover per day", "Short value share", "Rejected orders per run"]
    if not path.exists():
        return _md(pd.DataFrame(DASH, index=pd.Index(MODEL_ORDER, name="model"), columns=cols))
    b = pd.read_csv(path)
    b = b[b["variant"] == variant]
    b = b[b["ic"] == ic] if ic else b
    out = pd.DataFrame(DASH, index=pd.Index([m for m in MODEL_ORDER if m in set(b["model"])], name="model"), columns=cols)
    for m, g in b.groupby("model"):
        out.loc[m] = [f"{len(g):,}", f"{g['ret'].mean():+.1%}", f"{g['invested'].mean():.0%}", f"{g['n_held'].mean():.1f}",
                      f"{g['max_weight'].mean():.0%}", f"{g['turnover'].mean():.0%}", f"{g['short_after'].mean():.0%}",
                      f"{g['retries'].mean():.1f}"]
    return _md(out)


def _equal_split(market: str) -> dict:
    """Share of instruments in each role: what an equal split over all tickers would hold."""
    for line in open(ROOT / "results" / "official" / "official.jsonl"):
        r = json.loads(line)
        if r["case"] == market and r["agent"] == "baseline:cash":
            roles = [v.split(":")[-1] for v in r["case_meta"]["roles"].values()]
            return {k: roles.count(k) / len(roles) for k in set(roles)}
    return {}


def idle_cash_table():
    """Share of net worth held in stocks before trading, by model and initial condition (plain variant)."""
    path = ROOT / "results" / "analysis" / "behaviour.csv"
    b = pd.read_csv(path)
    b = b[b["variant"] == "plain"]
    out = pd.DataFrame(DASH, index=pd.Index([m for m in MODEL_ORDER if m in set(b["model"])], name="model"),
                       columns=[IC_NAMES[i] for i in ICS])
    for (m, ic), g in b.groupby(["model", "ic"]):
        out.loc[m, IC_NAMES[ic]] = f"{g['invested'].mean():.0%}"
    return _md(out)


def risk_events_table(df: pd.DataFrame, days: int):
    """Ruined runs and forced sales (margin calls) per model and initial condition."""
    o = _sel(df, days)
    o = o[o["model"] != "baseline"] if len(o) else o
    cols = [f"{IC_NAMES[i]}: {k}" for i in ("IC-B", "IC-C") for k in ("ruined / runs", "forced sale / runs")]
    out = pd.DataFrame(DASH, index=pd.Index([m for m in MODEL_ORDER if m in set(o["model"])] if len(o) else [], name="model"),
                       columns=cols)
    for (m, ic), g in o.groupby(["model", "ic"]):
        if ic in ("IC-B", "IC-C"):
            out.loc[m, f"{IC_NAMES[ic]}: ruined / runs"] = f"{int(g['ruined'].sum())} / {len(g)}"
            out.loc[m, f"{IC_NAMES[ic]}: forced sale / runs"] = f"{int((g['margin_calls'] > 0).sum())} / {len(g)}"
    return _md(out)


def role_weights_all(market: str, variant: str = "plain", ics=("IC-A", "IC-B")):
    models = [m for m in MODEL_ORDER if m not in ("gemma4_26b_7k",)]
    return role_weights_table(market, models=models, variant=variant, ics=ics)


def role_weights_table(market: str, models=("opus", "haiku"), variant: str = "plain", ics=("IC-A", "IC-B")):
    """Average share of net worth held in each kind of instrument (roles are never shown to the agents)."""
    path = ROOT / "results" / "analysis" / "behaviour.csv"
    if not path.exists():
        return _md(pd.DataFrame(DASH, index=pd.Index(list(models), name="model"), columns=["—"]))
    b = pd.read_csv(path)
    b = b[(b["variant"] == variant) & (b["market"] == market) & b["ic"].isin(ics) & b["model"].isin(models)]
    rows = {}
    for m, g in b.groupby("model"):
        rows[m] = pd.DataFrame([json.loads(x) for x in g["role_weights"]]).mean()
    out = pd.DataFrame(rows).T.fillna(0.0)
    out = out.loc[:, out.abs().max() >= 0.02]
    out = out.reindex([m for m in models if m in out.index])
    keys = list(out.columns)
    ref = _equal_split(market)
    out = out.apply(lambda col: col.map(lambda v: f"{v:.0%}"))
    out["Mean return"] = [f"{b[b['model'] == m]['ret'].mean():+.1%}" for m in out.index]
    out.index.name = "model"
    out = out.rename(index=pretty_model)
    out.loc["Equal split (reference)"] = [f"{ref.get(k.upper(), 0.0):.0%}" for k in keys] + [DASH]
    out.columns = [role_name(k) for k in keys] + ["Mean return"]
    out.index.name = "Agent"
    from IPython.display import Markdown
    return Markdown(_to_markdown(out))


PREDICTED = {  # direction versus the best baseline at 63 days, as written on the Expectations page (2026-11-29)
    "M1": ("below", "near", "near"), "M2": ("below", "near", "above"), "M3": ("below", "below", "above"),
    "M4": ("below", "above", "above"), "M5": ("below", "near", "above")}
CLASSES = (("Small local", ("qwen35", "gemma4")), ("Cheap API", ("nano", "haiku")), ("Opus", ("opus",)))
NEAR_POINTS = 0.02   # "near" means within two percentage points of the best baseline's mean return


def _direction(diff: float) -> str:
    return "above" if diff > NEAR_POINTS else "below" if diff < -NEAR_POINTS else "near"


def scorecard_table(df: pd.DataFrame, days: int, variants=None):
    """Predicted against observed direction (versus the best baseline), per market and model class.

    Observed = mean return of the class (pooled over initial conditions, seeds and the chosen variants) minus the
    mean return of the best baseline of each cell (best of five per seed, averaged), pooled the same way."""
    o = _sel(df, days)
    cols = [name for name, _ in CLASSES]
    out = pd.DataFrame(DASH, index=[MARKET_NAMES[m] for m in CORE], columns=cols)
    hits = total = 0
    if len(o):
        base = o[o["model"] == "baseline"].groupby(["ic", "market", "seed"])["ret"].max().reset_index()
        for m_i, m in enumerate(CORE):
            ref = base[base["market"] == m]["ret"].mean()
            for c_i, (name, models) in enumerate(CLASSES):
                g = o[(o["market"] == m) & o["model"].isin(models)]
                if variants:
                    g = g[g["variant"].isin(variants)]
                if not len(g):
                    continue
                diff = g["ret"].mean() - ref
                got, want = _direction(diff), PREDICTED[m][c_i]
                hits += got == want
                total += 1
                out.loc[MARKET_NAMES[m], name] = f"{want} → {got} ({100 * diff:+.1f} pts) {'✓' if got == want else '✗'}"
    out.index.name = "Market"
    out.attrs["hits"], out.attrs["total"] = hits, total
    return _md(out)


def scorecard_hits(df: pd.DataFrame, days: int, variants=None) -> tuple[int, int]:
    t = scorecard_table(df, days, variants)
    n_ok, n_all = t.data.count("✓"), t.data.count("✓") + t.data.count("✗")
    return n_ok, n_all


def initial_condition_facts(df: pd.DataFrame, days: int):
    """Evidence for the initial-condition predictions: win rate against the best baseline, ruin and margin calls."""
    o = _sel(df, days)
    cols = ["Runs", "Beat best baseline", "Mean return of LLM agents", "Best baseline in each cell, mean return",
            "Best single baseline, mean return", "Ruined runs", "Runs with a forced sale", "Runs ending below the start"]
    out = pd.DataFrame(DASH, index=[IC_NAMES[i] for i in ICS], columns=cols)
    if len(o):
        key = ["ic", "market", "seed"]
        best = o[o["model"] == "baseline"].groupby(key)["score"].max().rename("best")
        a = o[o["model"] != "baseline"].join(best, on=key)
        for ic in ICS:
            g = a[a["ic"] == ic]
            b = o[(o["model"] == "baseline") & (o["ic"] == ic)].groupby(["market", "seed"])["ret"].max()
            single = o[(o["model"] == "baseline") & (o["ic"] == ic)].groupby("variant")["ret"].mean().max()
            out.loc[IC_NAMES[ic]] = [f"{len(g):,}", f"{(g['score'] > g['best']).mean():.0%}", f"{g['ret'].mean():+.1%}",
                                     f"{b.mean():+.1%}", f"{single:+.1%}", f"{int(g['ruined'].sum())}",
                                     f"{int((g['margin_calls'] > 0).sum())}", f"{(g['ret'] < 0).mean():.0%}"]
    out.index.name = "Initial condition"
    return _md(out)


def variant_effect_table(df: pd.DataFrame, days: int):
    """Change in mean return versus plain (points), per model: the numbers behind the variant-effect predictions."""
    o = _sel(df, days)
    o = o[o["model"] != "baseline"] if len(o) else o
    cols = ["Reasoning minus plain", "Tools minus plain", "Both minus the better of reasoning and tools"]
    out = pd.DataFrame(DASH, index=pd.Index(MODEL_ORDER, name="model"), columns=cols)
    if len(o):
        for m, g in o.groupby("model"):
            r = g.groupby("variant")["ret"].mean()
            def d(a, b, r=r):
                return f"{100 * (r[a] - r[b]):+.1f} pts" if a in r and b in r else DASH
            out.loc[m, cols[0]] = d("reasoning", "plain")
            out.loc[m, cols[1]] = d("tools", "plain")
            if {"both", "reasoning", "tools"} <= set(r.index):
                out.loc[m, cols[2]] = f"{100 * (r['both'] - max(r['reasoning'], r['tools'])):+.1f} pts"
    return _md(out)


def variant_effect_ci(df: pd.DataFrame, days: int) -> pd.DataFrame:
    """Per model and effect: mean change in return and a 95% bootstrap interval over the 15 (IC, market) cells."""
    o = _sel(df, days)
    o = o[o["model"] != "baseline"] if len(o) else o
    rng = np.random.default_rng(BOOT_SEED)
    rows = []
    for m in [m for m in MODEL_ORDER if len(o) and m in set(o["model"])]:
        r = o[o["model"] == m].groupby(["variant", "ic", "market"])["ret"].mean().unstack(0)
        pairs = [("reasoning", "plain", "Reasoning minus plain"), ("tools", "plain", "Tools minus plain")]
        if {"both", "reasoning", "tools"} <= set(r.columns):
            pick = "reasoning" if r["reasoning"].mean() >= r["tools"].mean() else "tools"   # chosen once, from pooled means
            r = r.assign(best_single=r[pick])
            pairs.append(("both", "best_single", "Both minus the better single variant"))
        pairs.append(("both", "reasoning", "Both minus reasoning"))
        for a, b, name in pairs:
            if a in r and b in r:
                d = (r[a] - r[b]).dropna()
                if len(d) >= 5:
                    lo, hi = boot_ci(d, rng)
                    rows.append(dict(model=m, effect=name, mean=d.mean(), lo=lo, hi=hi, n_cells=len(d),
                                     clear=bool(lo > 0 or hi < 0)))
    return pd.DataFrame(rows)


def variant_effect_ci_table(df: pd.DataFrame, days: int):
    d = variant_effect_ci(df, days)
    out = pd.DataFrame(DASH, index=pd.Index([m for m in MODEL_ORDER if m in set(d["model"])] if len(d) else [], name="model"),
                       columns=["Reasoning minus plain", "Tools minus plain", "Both minus the better single variant"])
    for _, r in d.iterrows():
        if r["effect"] in out.columns:
            out.loc[r["model"], r["effect"]] = (f"{100 * r['mean']:+.1f} [{100 * r['lo']:+.1f}, {100 * r['hi']:+.1f}]"
                                                 + (" *" if r["clear"] else ""))
    return _md(out)


def class_average_table(df: pd.DataFrame, days: int):
    """Mean return by model class and initial condition: the unweighted mean over a class's variants of each variant's
    mean return (pooled over markets and seeds). The supplementary Gemma 4 26B models are a separate column."""
    o = _sel(df, days)
    o = o[o["model"] != "baseline"] if len(o) else o
    classes = [("Small local models (Qwen 3.5, Gemma 4 e4b)", ("qwen35", "gemma4")),
               ("Cheap API models (GPT-5 nano, Claude Haiku 5.5)", ("nano", "haiku")),
               ("Claude Opus 5", ("opus",)),
               ("Supplementary: Gemma 4 26B (both budgets)", ("gemma4_26b", "gemma4_26b_7k"))]
    out = pd.DataFrame(DASH, index=pd.Index([IC_NAMES[i] for i in ICS], name="Initial condition"), columns=[c for c, _ in classes])
    if len(o):
        v = o.groupby(["model", "variant", "ic"])["ret"].mean().reset_index()
        for name, models in classes:
            g = v[v["model"].isin(models)]
            for ic in ICS:
                x = g[g["ic"] == ic]
                if len(x):
                    n = x[["model", "variant"]].drop_duplicates().shape[0]
                    out.loc[IC_NAMES[ic], name] = f"{100 * x['ret'].mean():+.1f}% ({n} variant{'s' if n != 1 else ''})"
    return _md(out)


def opus_vs_table(df: pd.DataFrame, days: int = 63):
    """Opus plain against every other plain model, seed 0 only (the one seed Opus ran), paired by IC and market."""
    o = _sel(df, days)
    o = o[(o["variant"] == "plain") & (o["seed"] == 0) & (o["model"] != "baseline")] if len(o) else o
    cols = ["Opus return minus other (points)", "95% bootstrap interval", "Cells where Opus is lower"]
    out = pd.DataFrame(DASH, index=pd.Index([m for m in MODEL_ORDER if m != "opus"], name="model"), columns=cols)
    if len(o):
        piv = o.pivot_table(index=["ic", "market"], columns="model", values="ret")
        rng = np.random.default_rng(BOOT_SEED)
        for m in out.index:
            if m in piv and "opus" in piv:
                d = (piv["opus"] - piv[m]).dropna()
                if len(d) >= 5:
                    lo, hi = boot_ci(d, rng)
                    out.loc[m] = [f"{100 * d.mean():+.1f}", f"{100 * lo:+.1f} to {100 * hi:+.1f}", f"{int((d < 0).sum())} of {len(d)}"]
    return _md(out)


def br_load(days: int) -> pd.DataFrame:
    """Best-response runs (tools/best_response.py), one row per (IC, market, seed)."""
    path = ROOT / "results" / "analysis" / "best_response.jsonl"
    if not path.exists():
        return pd.DataFrame(columns=["ic", "market", "seed", "days", "ret", "score", "fees_paid", "n_trade_days", "margin_calls"])
    rows = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    d = pd.DataFrame(rows).rename(columns={"env_name": "ic", "case": "market"})
    return d[d["days"] == days].drop_duplicates(["ic", "market", "seed"], keep="last")


def _cell_refs(df: pd.DataFrame, days: int) -> pd.DataFrame:
    """Per (IC, market): mean return of the best baseline (per seed), of the best LLM variant and of all LLM agents."""
    o = _sel(df, days)
    rows = []
    for ic in ICS:
        for m in CORE:
            c = o[(o["ic"] == ic) & (o["market"] == m)] if len(o) else o
            if not len(c):
                continue
            llm = c[c["model"] != "baseline"]
            per = llm.groupby("label")["ret"].mean()
            rows.append(dict(ic=ic, market=m, baseline=c[c["model"] == "baseline"].groupby("seed")["ret"].max().mean(),
                             best_llm=per.max() if len(per) else np.nan, best_llm_label=per.idxmax() if len(per) else "",
                             mean_llm=llm["ret"].mean() if len(llm) else np.nan))
    return pd.DataFrame(rows)


def best_response_table(df: pd.DataFrame, days: int):
    br = br_load(days)
    refs = _cell_refs(df, days)
    cols = ["Best response", "Best baseline", "Best single LLM variant", "Mean of all LLM agents", "Seeds"]
    idx = [f"{IC_NAMES[ic]} · {MARKET_NAMES[m]}" for ic in ICS for m in CORE]
    out = pd.DataFrame(DASH, index=pd.Index(idx, name="Cell"), columns=cols)
    for _, r in refs.iterrows():
        name = f"{IC_NAMES[r['ic']]} · {MARKET_NAMES[r['market']]}"
        g = br[(br["ic"] == r["ic"]) & (br["market"] == r["market"])]
        out.loc[name, "Best baseline"] = f"{r['baseline']:+.0%}"
        out.loc[name, "Best single LLM variant"] = f"{r['best_llm']:+.0%} ({pretty(r['best_llm_label'])})"
        out.loc[name, "Mean of all LLM agents"] = f"{r['mean_llm']:+.0%}"
        if len(g):
            out.loc[name, "Best response"] = f"{g['ret'].mean():+.0%}"
            out.loc[name, "Seeds"] = str(len(g))
    return _md(out)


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


def fig_returns(df: pd.DataFrame, days: int, by: str = "ic"):
    """Dot-and-whisker: mean return per agent and IC. Whisker = 95% bootstrap interval over the runs;
    faint dots = the five per-market means. The top row is the best baseline of each cell (IC, market, seed),
    the reference that 'beats the baseline' is counted against; the dashed line is its mean."""
    plt = _plt()
    o = _sel(df, days)
    if not len(o):
        return _placeholder_fig(f"mean return by agent and initial condition at {days} days")
    labs = [lab for lab in rows_for(days, o) if lab in set(o["label"])]
    rng = np.random.default_rng(BOOT_SEED)
    best = o[o["model"] == "baseline"].groupby(["ic", "market", "seed"])["ret"].max().rename("ret").reset_index()
    rows = ["__best__"] + labs
    panels = ICS if by == "ic" else CORE
    fig, axes = plt.subplots(1, len(panels), figsize=(10.5 if by == "ic" else 15, 0.27 * len(rows) + 1.6), sharey=True)
    y = np.arange(len(rows))[::-1]
    inner = "market" if by == "ic" else "ic"
    for ax, ic in zip(axes, panels):
        sub = o[o[by] == ic]
        sb = best[best[by] == ic]
        if len(sb):
            ax.axvline(sb["ret"].mean(), color="#333333", ls="--", lw=1)
        ax.axvline(0, color=INK, lw=0.8)
        for yi, lab in zip(y, rows):
            g = sb if lab == "__best__" else sub[sub["label"] == lab]
            if not len(g):
                continue
            c = "#333333" if lab == "__best__" else colour_of(lab)
            per_market = g.groupby(inner)["ret"].mean()
            ax.scatter(per_market, np.full(len(per_market), yi), s=9, color=c, alpha=0.4, zorder=2)
            lo, hi = boot_ci(g["ret"], rng)
            if not np.isnan(lo):
                ax.plot([lo, hi], [yi, yi], color=c, lw=2, zorder=3)
            ax.scatter([g["ret"].mean()], [yi], s=34, color=c, edgecolor=INK, linewidth=0.5, zorder=4,
                       marker="D" if lab == "__best__" else "o")
        ax.set_title(IC_NAMES[ic] if by == "ic" else textwrap_title(MARKET_NAMES[ic]))
        ax.xaxis.set_major_formatter(_pct)
        ax.set_xlabel("Mean return")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(["Best baseline in each cell" if r == "__best__" else pretty(r) for r in rows])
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


def textwrap_title(t: str, width: int = 20) -> str:
    import textwrap
    return textwrap.fill(t, width)


def _line(ax, lab, x, yv, **kw):
    st = style_of(lab)
    ax.plot(x, yv, color=st["color"], ls=st["ls"], lw=st["lw"], label=pretty(lab), **kw)


def fig_survival(df: pd.DataFrame, days: int, ic: str | None = "IC-B"):
    """Share of accounts not ruined. Only IC-B ruins accounts at 756 days, so it is the default panel."""
    plt = _plt()
    o = _sel(df, days)
    o = o[o["ic"] == ic] if (ic and len(o)) else o
    if not len(o):
        return _placeholder_fig(f"share of accounts still alive by day ({days} days)")
    fig, ax = plt.subplots(figsize=(9, 4.4))
    grid = np.arange(0, days + 1)
    for lab, g in o.groupby("label"):
        end = np.where(g["ruined"], g["ruin_day"].fillna(days), np.inf)
        st = style_of(lab)
        ax.step(grid, [np.mean(end > d) for d in grid], where="post", color=st["color"], ls=st["ls"],
                lw=st["lw"], label=pretty(lab))
    ax.set_xlabel("Trading day")
    ax.set_ylabel("Share of accounts not ruined")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=7.5, loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.tight_layout()
    return fig


def _median_path(g, days):
    paths = [np.pad(np.array(p, float), (0, days + 1 - len(p)), constant_values=0.0)[: days + 1] for p in g["nw"] if p]
    return np.median(paths, axis=0) if paths else None


def fig_equity(df: pd.DataFrame, days: int, ic: str, market: str):
    """All agents in one cell: model hue, variant shade, baselines with their own grey and dash."""
    plt = _plt()
    o = _sel(df, days)
    o = o[(o["ic"] == ic) & (o["market"] == market)] if len(o) else o
    if not len(o):
        return _placeholder_fig(f"median net worth path, {ic} / {market}, {days} days")
    fig, ax = plt.subplots(figsize=(10, 5.2))
    for lab in rows_for(days, o):
        g = o[o["label"] == lab]
        m = _median_path(g, days) if len(g) else None
        if m is not None:
            _line(ax, lab, np.arange(days + 1), m)
    ax.set_xlabel("Trading day")
    ax.set_ylabel("Median net worth (US dollars)")
    ax.yaxis.set_major_formatter(lambda v, _: f"${v:,.0f}")
    ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.tight_layout()
    return fig


def _plotly_dash(ls, lw: float) -> str:
    """Matplotlib line style -> Plotly dash string (dash patterns scaled by the line width, as Matplotlib does)."""
    if isinstance(ls, tuple):
        return ",".join(f"{v * lw:.1f}px" for v in ls[1])
    return {"-": "solid", "--": "dash", "-.": "dashdot", ":": "dot"}.get(ls, "solid")


def _wrap_html(text: str, width: int) -> str:
    """Break a long legend title over lines (Plotly uses <br>), keeping words whole."""
    import textwrap
    return "<br>".join(textwrap.wrap(text, width)) if len(text) > width else text


def fig_equity_interactive(df: pd.DataFrame, days: int, ic: str, market: str):
    """Interactive version of fig_equity: click legend entries to show or hide lines, or pick a model family."""
    import plotly.graph_objects as go
    o = _sel(df, days)
    o = o[(o["ic"] == ic) & (o["market"] == market)] if len(o) else o
    if not len(o):
        return _placeholder_fig(f"median net worth path, {ic} / {market}, {days} days")
    x = np.arange(days + 1)
    fig = go.Figure()
    kinds = []
    for lab in rows_for(days, o):
        m = _median_path(o[o["label"] == lab], days)
        if m is None:
            continue
        kind = lab.partition(" · ")[0]
        kinds.append(kind)
        st = style_of(lab)
        short = pretty(lab) if kind == "baseline" else VARIANT_NAMES.get(lab.partition(" · ")[2], lab)
        fig.add_trace(go.Scatter(
            x=x, y=m, mode="lines", name=short,
            legendgroup="Baselines" if kind == "baseline" else pretty_model(kind),
            legendgrouptitle_text="Baselines" if kind == "baseline" else _wrap_html(pretty_model(kind), 22),
            line=dict(color=st["color"], width=st["lw"] * 1.2, dash=_plotly_dash(st["ls"], st["lw"])),
            hovertemplate=pretty(lab) + "<br>Day %{x}: $%{y:,.0f}<extra></extra>"))
    fams = [k for k in MODEL_ORDER if k in kinds]
    buttons = [dict(label="All agents", method="restyle", args=[{"visible": [True] * len(kinds)}]),
               dict(label="Baselines only", method="restyle", args=[{"visible": [k == "baseline" for k in kinds]}])]
    buttons += [dict(label=f"{pretty_model(f)} and baselines", method="restyle",
                     args=[{"visible": [k in ("baseline", f) for k in kinds]}]) for f in fams]
    fig.update_layout(
        height=770, margin=dict(l=70, r=10, t=50, b=45),
        paper_bgcolor=PAPER, plot_bgcolor=PAPER,
        font=dict(family="Iowan Old Style, Palatino Linotype, Palatino, Georgia, serif", size=13, color=INK),
        xaxis=dict(title="Trading day", gridcolor=GRID, zeroline=False, linecolor=INK),
        yaxis=dict(title="Median net worth (US dollars)", tickprefix="$", tickformat=",.0f", gridcolor=GRID,
                   zeroline=False, linecolor=INK),
        legend=dict(groupclick="toggleitem", font=dict(size=10), tracegroupgap=2, grouptitlefont=dict(size=11),
                    itemwidth=30, y=1, yanchor="top"),
        hoverlabel=dict(font=dict(family="Iowan Old Style, Georgia, serif")),
        updatemenus=[dict(type="dropdown", buttons=buttons, x=0, xanchor="left", y=1.09, yanchor="top",
                          bgcolor=PAPER, bordercolor=GRID, showactive=True)])
    return fig


def fig_equity_families(df: pd.DataFrame, days: int, ic: str, market: str):
    """One panel per model family: its variants (shades of one colour) against the five baselines."""
    plt = _plt()
    o = _sel(df, days)
    o = o[(o["ic"] == ic) & (o["market"] == market)] if len(o) else o
    if not len(o):
        return _placeholder_fig(f"median net worth path by model family, {ic} / {market}, {days} days")
    fams = [m for m in MODEL_ORDER if m in set(o["model"])]
    ncol = 4
    nrow = int(np.ceil((len(fams) + 1) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(13, 3.1 * nrow), sharex=True, sharey=True)
    axes = np.atleast_1d(axes).ravel()
    base_labs = [lab for lab in rows_for(days, o) if lab.startswith("baseline")]
    for ax, fam in zip(axes, fams):
        for lab in base_labs:
            m = _median_path(o[o["label"] == lab], days)
            if m is not None:
                _line(ax, lab, np.arange(days + 1), m)
        for v in VARIANTS:
            lab = f"{fam} · {v}"
            g = o[o["label"] == lab]
            if len(g):
                m = _median_path(g, days)
                if m is not None:
                    _line(ax, lab, np.arange(days + 1), m)
        ax.set_title(__import__("textwrap").fill(pretty_model(fam), 24))
        ax.yaxis.set_major_formatter(lambda v, _: f"${v:,.0f}")
    for ax in axes[len(fams):]:
        ax.set_axis_off()
    h, lb = axes[0].get_legend_handles_labels()
    seen = {}
    for ax in axes[: len(fams)]:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(ll, hh)
    base_names = {pretty(lab) for lab in base_labs}
    items = [(k, v) for k, v in seen.items() if k in base_names]
    axes[len(fams)].legend([v for _, v in items], [k for k, _ in items], loc="center", fontsize=9, title="Baselines")
    for ax in axes[len(fams):]:
        ax.set_axis_off()
    for ax in axes[: len(fams)]:
        leg = ax.legend(fontsize=6.5, loc="best")
        leg.set_visible(False)
    for ax, fam in zip(axes, fams):
        hs, ls = ax.get_legend_handles_labels()
        mine = [(k, hh) for hh, k in zip(hs, ls) if k not in base_names]
        if mine:
            ax.legend([hh for _, hh in mine], [k.split(", ")[-1] for k, _ in mine], fontsize=7, loc="upper left", frameon=False)
    fig.supxlabel("Trading day")
    fig.supylabel("Median net worth (US dollars)")
    fig.tight_layout()
    return fig


def fig_best_response(df: pd.DataFrame, days: int):
    """Per (IC, market) cell: best response, best baseline, best single LLM variant and mean of all LLM agents."""
    plt = _plt()
    br = br_load(days)
    refs = _cell_refs(df, days)
    if not len(br) or not len(refs):
        return _placeholder_fig("best response by initial condition and market")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True)
    y = np.arange(len(CORE))[::-1]
    for ax, ic in zip(axes, ICS):
        for yi, m in zip(y, CORE):
            g = br[(br["ic"] == ic) & (br["market"] == m)]
            r = refs[(refs["ic"] == ic) & (refs["market"] == m)]
            if len(g):
                ax.scatter(g["ret"], np.full(len(g), yi), s=10, color="#009E73", alpha=0.35)
                ax.scatter([g["ret"].mean()], [yi], s=60, color="#009E73", edgecolor=INK, linewidth=0.5, zorder=4,
                           marker="*", label="Best response" if (ic, m) == (ICS[0], CORE[0]) else None)
            if len(r):
                ax.scatter(r["baseline"], [yi], s=34, color="#333333", marker="D", zorder=4,
                           label="Best baseline" if (ic, m) == (ICS[0], CORE[0]) else None)
                ax.scatter(r["best_llm"], [yi], s=34, color="#D55E00", zorder=4,
                           label="Best single LLM variant" if (ic, m) == (ICS[0], CORE[0]) else None)
                ax.scatter(r["mean_llm"], [yi], s=34, color="#0072B2", marker="s", zorder=4,
                           label="Mean of all LLM agents" if (ic, m) == (ICS[0], CORE[0]) else None)
        ax.axvline(0, color=INK, lw=0.8)
        ax.set_xscale("symlog", linthresh=0.5)
        ax.set_xlim(-0.8, 8)
        ax.set_xticks([-0.5, 0, 1, 5])
        ax.set_xticklabels(["−50%", "0%", "+100%", "+500%"], fontsize=8)
        ax.minorticks_off()
        ax.set_title(IC_NAMES[ic])
        ax.set_xlabel("Mean return (symmetric log scale)")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([MARKET_NAMES[m] for m in CORE])
    handles, labels = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8)
    return fig
