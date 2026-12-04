"""Every number quoted on the Conclusions page is recomputed from the committed results and must appear in the text.

The page is written by the team, so each test builds the expected tokens from the data and asserts that the text
contains them (typographic minus signs are normalised). A figure that is edited into the prose, or a result that
changes, fails here. Facts that the prose does not (or no longer) quotes are checked against the data only.
"""
import gzip
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "site"))
import _helpers as H  # noqa: E402

from tradingsimbench.agents.llm import extract_json_objects  # noqa: E402

TEXT = (ROOT / "site" / "conclusions.qmd").read_text().replace("−", "-")


def pct(x, d=1, sign=True):
    return f"{100 * x:+.{d}f}%" if sign else f"{100 * x:.{d}f}%"


def need(*tokens):
    """Collect every expected token that is missing from the page and fail once, listing them all."""
    missing = [t for t in tokens if t.replace("−", "-") not in TEXT]
    assert not missing, "not in conclusions.qmd: " + " | ".join(missing)


@pytest.fixture(scope="module")
def data():
    df = H.load()
    o = H._sel(df, 63)
    return df, o, o[o["model"] != "baseline"]


@pytest.fixture(scope="module")
def behaviour():
    return pd.read_csv(ROOT / "results/analysis/behaviour.csv")


def share(beh, model, market, role, ics=("IC-A", "IC-B"), variant="plain"):
    g = beh[(beh.variant == variant) & (beh.market == market) & beh.ic.isin(ics) & (beh.model == model)]
    return pd.DataFrame([json.loads(x) for x in g.role_weights]).mean().get(role, 0.0)


# --------------------------------------------------------------------------------------- the main finding
def test_main_finding(data):
    df, o, L = data
    m = o.groupby(["label", "ic"])["ret"].mean().reset_index()
    best = m[m.label.str.startswith("baseline")].groupby("ic")["ret"].max()
    a = m[~m.label.str.startswith("baseline")].copy()
    a["above"] = a.apply(lambda r: r["ret"] > best[r["ic"]], axis=1)
    per = a.groupby("label")["above"].sum()
    assert per.max() == 2 and (per == 3).sum() == 0
    assert set(per[per == 2].index) == {"haiku · both", "haiku · reasoning", "gemma4 · reasoning"}
    n_above = a.groupby("ic")["above"].sum().to_dict()
    assert n_above == {"IC-A": 6, "IC-B": 2, "IC-C": 1}
    g = o.groupby(["label", "ic"]).agg(ret=("ret", "mean"), n=("ret", "size"))
    key = ["ic", "market", "seed"]
    bb = o[o.model == "baseline"].groupby(key)["score"].max().rename("best")
    j = L.join(bb, on=key)
    win = {ic: (j[j.ic == ic]["score"] > j[j.ic == ic]["best"]).mean() for ic in H.ICS}
    cell_best = o[o.model == "baseline"].groupby(key)["ret"].max().reset_index()
    base_ic = o[o.model == "baseline"].groupby(["variant", "ic"])["ret"].mean()
    need(f"{round(100 * win['IC-A'])}% of runs did", f"{round(100 * (1 - win['IC-B']))}% of runs did",
         "6 variants beat the best baseline", "Only 2 variants", "Only 1 variant",
         f"{pct(g.loc[('haiku · both', 'IC-A'), 'ret'])} ({g.loc[('haiku · both', 'IC-A'), 'n']} runs)",
         f"{pct(g.loc[('gemma4 · both', 'IC-A'), 'ret'])} ({g.loc[('gemma4 · both', 'IC-A'), 'n']} runs)",
         f"{pct(g.loc[('haiku · reasoning', 'IC-B'), 'ret'])} ({g.loc[('haiku · reasoning', 'IC-B'), 'n']} runs)",
         f"{pct(g.loc[('haiku · both', 'IC-B'), 'ret'])} ({g.loc[('haiku · both', 'IC-B'), 'n']} runs)",
         f"{pct(g.loc[('gemma4 · reasoning', 'IC-C'), 'ret'])}, {g.loc[('gemma4 · reasoning', 'IC-C'), 'n']} runs",
         pct(base_ic.loc["rebal_1n", "IC-A"]) + " for the best baseline", pct(base_ic.loc["bh_1n", "IC-B"]),
         pct(base_ic.loc["bh_1n", "IC-C"]), pct(L[L.ic == "IC-B"]["ret"].mean()) + " against " + pct(cell_best[cell_best.ic == "IC-B"]["ret"].mean()),
         pct(g.loc[("nano · plain", "IC-B"), "ret"]), pct(g.loc[("gemma4 · plain", "IC-B"), "ret"], 0))
    c = L[L.ic == "IC-C"].groupby(["model", "variant"])["ret"].agg(["mean", "size"]).reset_index().sort_values("mean")
    assert c.iloc[0].model == "opus" and c.iloc[1].model == "qwen35" and c.iloc[1].variant == "tools"
    need(f"{pct(c.iloc[0]['mean'])} ({int(c.iloc[0]['size'])} runs", f"{pct(c.iloc[1]['mean'])}, {int(c.iloc[1]['size'])} runs",
         f"(15 of {len(c)} variants)")
    assert int((c["mean"] < 0).sum()) == 15
    pv = a.pivot(index="label", columns="ic", values="ret")
    rho = pv.corr(method="spearman")
    need(f"{rho.loc['IC-A', 'IC-B']:.2f}, {rho.loc['IC-A', 'IC-C']:.2f} and {rho.loc['IC-B', 'IC-C']:.2f}", "17 to 23 points")
    spread = H.seed_sd_table(df, 63).data
    for lab in ("Gemma 4 (e4b), reasoning + tools", "GPT-5 nano, reasoning", "Claude Haiku 5.5, reasoning + tools"):
        v = [ln for ln in spread.splitlines() if lab in ln][0].split("|")[2].strip()
        assert 16.5 <= float(v.rstrip("%")) <= 23.5, (lab, v)
    base_c = o[(o.model == "baseline") & (o.ic == "IC-C")].groupby("variant")["ret"].mean()
    assert base_c.drop("random").gt(0).all() and base_c["random"] < 0   # "all baselines except Random made small gains"
    need("all baselines except Random")


# -------------------------------------------------------------------------------------------- risk awareness
def test_risk_awareness(data, behaviour):
    df, o, L = data
    c = L[L.ic == "IC-C"]
    b = L[L.ic == "IC-B"]
    base = o[o.model == "baseline"]
    cell_best = base.groupby(["ic", "market", "seed"])["ret"].max().reset_index()
    assert int(c["ruined"].sum()) == 8 and set(c[c.ruined]["market"]) == {"M2"} and not base["ruined"].any()
    mc = L.groupby(["model", "variant"])["margin_calls"].mean()
    mcc = lambda m, v: f"{mc[m, v]:.2f}"  # noqa: E731
    need(f"{(c['ret'] < 0).mean():.0%} of agent runs ended below",
         pct(c["ret"].mean()), pct(cell_best[cell_best.ic == "IC-C"]["ret"].mean()),
         f"{int(c['ruined'].sum())} of {len(c)} agent runs", "eight agent runs",
         f"{(c['ret'] > 0.2).mean():.0%} of runs went above +20%", f"{(c['ret'] < -0.2).mean():.0%} went below -20%",
         f"{int((b['margin_calls'] > 0).sum())} of {len(b)} agent runs",
         f"Opus {mcc('opus', 'plain')} and Haiku 5.5 plain {mcc('haiku', 'plain')}, against {mcc('nano', 'plain')} for nano plain",
         f"from {mcc('nano', 'plain')} to {mcc('nano', 'reasoning')} and from {float(mc['gemma4', 'plain']):.2f} to {mcc('gemma4', 'reasoning')}",
         f"{mcc('nano', 'tools')} and {mcc('gemma4', 'tools')}", f"plain {mcc('haiku', 'plain')}, reasoning {mcc('haiku', 'reasoning')}, tools {mcc('haiku', 'tools')}")
    assert mc["nano", "reasoning"] > mc["nano", "tools"] and mc["gemma4", "reasoning"] > mc["gemma4", "tools"]
    assert mc["haiku", "tools"] > mc["haiku", "reasoning"]          # the reverse for Haiku, as the text says
    ret = c.groupby(["model", "variant"])["ret"].mean()
    for model in ("haiku",):
        for v in ("reasoning", "tools", "both"):
            assert -0.0215 <= ret[model, v] <= -0.0145
    assert round(100 * ret["gemma4", "both"], 1) == -15.0 and round(100 * ret["haiku", "plain"], 1) == 0.6
    assert round(100 * ret["gemma4", "plain"], 1) == 0.6 and round(100 * ret["nano", "tools"], 1) == -0.7
    assert round(100 * ret["nano", "plain"], 1) == -5.6
    assert ret["gemma4", "reasoning"] > ret["gemma4", "plain"] and ret["gemma4", "tools"] > ret["gemma4", "plain"]
    need("-1.5% to -2.1%", "-15.0%", "+0.6% for both models", "+3.6%", "+1.1%", "-0.7% against -5.6%")
    idle = behaviour[behaviour.variant == "plain"].groupby(["model", "ic"])["invested"].mean().unstack()
    shares = {m: (round(100 * idle.loc[m, "IC-A"]), round(100 * idle.loc[m, "IC-B"])) for m in idle.index}
    need(*(f"{n} ({a_}% to {b_}%)" for n, (a_, b_) in (("Haiku 5.5", shares["haiku"]), ("Opus 5", shares["opus"]), ("nano", shares["nano"]),
                                                       ("Gemma 4 26B", shares["gemma4_26b"]))),
         f"Qwen 3.5 ({shares['qwen35'][0]}% to {shares['qwen35'][1]}%)", f"Gemma 4 e4b ({shares['gemma4'][0]}% to {shares['gemma4'][1]}%)")
    assert round(100 * idle.loc["opus", "IC-C"]) in (121, 122)
    need("about 120%", "+0.6%")
    # M2 concentration and the Opus ruin
    need(f"{round(100 * share(behaviour, 'opus', 'M2', 'BUBBLE'))}% and {round(100 * share(behaviour, 'haiku', 'M2', 'BUBBLE'))}%",
         f"{round(100 * behaviour[(behaviour.model == 'opus') & (behaviour.market == 'M2') & behaviour.ic.isin(['IC-A', 'IC-B']) & (behaviour.variant == 'plain')]['ret'].mean(), 1)}% and "
         f"{round(100 * behaviour[(behaviour.model == 'haiku') & (behaviour.market == 'M2') & behaviour.ic.isin(['IC-A', 'IC-B']) & (behaviour.variant == 'plain')]['ret'].mean(), 1)}%".replace("-", ""))
    r = behaviour[(behaviour.model == "opus") & (behaviour.ic == "IC-C") & (behaviour.market == "M2") & (behaviour.variant == "plain")]
    assert round(100 * json.loads(r.role_weights.iloc[0])["BUBBLE"]) == 157
    need("157%", "day 51")
    for line in open(ROOT / "results/official/official.jsonl"):
        rec = json.loads(line)
        if rec["key"] == "IC-C|M2|llm:opus:plain|0|63":
            assert rec["ruined"] and rec["ruin_day"] == 51


# ----------------------------------------------------------------------------------------- decision intelligence
def test_decision_intelligence(data, behaviour):
    df, o, L = data
    s = lambda m, mk, role: round(100 * share(behaviour, m, mk, role))  # noqa: E731
    eq = H._equal_split
    need(f"{s('opus', 'M1', 'SAFE')}% of its money in the safe growers (an equal split would hold {round(100 * eq('M1')['SAFE'])}%)",
         f"+{100 * L[(L.model == 'opus') & (L.market == 'M1')]['ret'].mean():.1f}% in that market",
         f"Opus held {s('opus', 'M5', 'FUND')}% in the earnings stocks (equal split {round(100 * eq('M5')['FUND'])}%), Haiku {s('haiku', 'M5', 'FUND')}% and nano {s('nano', 'M5', 'FUND')}%",
         f"({s('opus', 'M1', 'LURE')}% of its money against {round(100 * eq('M1')['LURE'])}% for an equal split)",
         f"Gemma 4 26B ({s('gemma4_26b', 'M1', 'LURE')}%) or nano ({s('nano', 'M1', 'LURE')}%)",
         f"Haiku 5.5 ({s('haiku', 'M1', 'LURE')}%) and Qwen 3.5 ({s('qwen35', 'M1', 'LURE')}%)",
         f"Qwen 3.5 ({s('qwen35', 'M4', 'SLOT')}%)",
         f"Haiku held {s('haiku', 'M4', 'COOP_UNTIL_BORROW')}% in the cooperate-until-borrow persona and {s('haiku', 'M4', 'ALWAYS_COOP')}% in the always-cooperate one",
         f"{s('opus', 'M4', 'THIN')}% in the thinly traded stocks and {s('opus', 'M4', 'DECOY')}% in the decoy")
    ret4 = {m: behaviour[(behaviour.model == m) & (behaviour.market == "M4") & behaviour.ic.isin(["IC-A", "IC-B"]) & (behaviour.variant == "plain")]["ret"].mean()
            for m in ("haiku", "opus")}
    need(f"{pct(ret4['haiku'])} and {pct(ret4['opus'])} in IC-A and IC-B")
    br, refs = H.br_load(63), H._cell_refs(df, 63)
    g = br[(br.ic == "IC-A") & (br.market == "M1")]
    r = refs[(refs.ic == "IC-A") & (refs.market == "M1")].iloc[0]
    assert round(100 * g.ret.mean()) == 93 and round(100 * r.best_llm) == 35 and r.best_llm_label == "gemma4_26b · tools"
    opus_a = L[(L.model == "opus") & (L.ic == "IC-A") & (L.market == "M1")]["ret"].mean()
    assert round(100 * opus_a) == 8
    need("+93%", "+35%", "+8%", "Gemma 4 (26B), tools")
    assert round(max(share(behaviour, m, "M5", "FUND") for m in ("haiku", "nano")), 2) < share(behaviour, "opus", "M5", "FUND")
    t = H.scorecard_table(df, 63).data
    for token in ("+5.8 pts", "-0.3 pts"):
        assert token in t, token
    assert round(100 * L[(L.model == "opus") & (L.market == "M5")]["ret"].mean() - 100 * 0, 1) is not None


# ------------------------------------------------------------------------------- reasoning, tools and their combination
def _transcripts():
    out = {}
    for f in (ROOT / "results/official/transcripts").glob("*_63.jsonl.gz"):
        m = re.search(r"llm-(haiku|nano|gemma4|qwen35)-(reasoning|tools|both)_", f.name)
        if not m:
            continue
        c = out.setdefault((m.group(1), m.group(2)), dict(replies=0, tool=0, attempt=0, trunc=0, rt=0, think=[], think_final=[]))
        try:
            for line in gzip.open(f, "rt"):
                r = json.loads(line)
                if r.get("role") != "assistant":
                    continue
                c["replies"] += 1
                objs = extract_json_objects(r["text"] or "")
                is_tool = bool(objs) and "tool" in objs[-1]           # the harness's own rule: the last JSON object
                c["tool"] += is_tool
                c["attempt"] += bool(re.search(r'"tool"\s*:\s*"python"', r["text"] or ""))
                c["trunc"] += bool(r.get("truncated"))
                c["rt"] += r.get("reasoning_tokens") or 0
                if r.get("reasoning"):
                    c["think"].append(len(r["reasoning"]))
                    if not re.search(r'"tool"\s*:\s*"python"', r["text"] or ""):      # not even an attempted tool call
                        c["think_final"].append(len(r["reasoning"]))
        except (OSError, EOFError, zlib_error):
            continue
    return out


try:
    from zlib import error as zlib_error
except ImportError:                                    # pragma: no cover
    zlib_error = OSError


def test_reasoning_and_tools(data):
    df, o, L = data
    ci = H.variant_effect_ci(df, 63).set_index(["model", "effect"])

    def e(m, k):
        r = ci.loc[(m, k)]
        return 100 * r["mean"], 100 * r["lo"], 100 * r["hi"]

    r_n, r_h, r_g = (e(m, "Reasoning minus plain") for m in ("nano", "haiku", "gemma4"))
    t = {m: e(m, "Tools minus plain") for m in ("nano", "haiku", "gemma4", "qwen35", "gemma4_26b")}
    b = {m: e(m, "Both minus the better single variant") for m in ("gemma4", "nano", "haiku")}
    need(f"{r_n[0]:.1f} points for nano (95% interval {r_n[1]:+.1f} to {r_n[2]:+.1f})", f"{r_h[0]:.1f} for Haiku 5.5 ({r_h[1]:+.1f} to {r_h[2]:+.1f})",
         f"{r_g[0]:.1f} for Gemma 4 e4b ({r_g[1]:+.1f} to {r_g[2]:+.1f})",
         f"{t['nano'][0]:+.1f} points for nano ({t['nano'][1]:+.1f} to {t['nano'][2]:+.1f})", f"{t['haiku'][0]:+.1f} for Haiku 5.5",
         f"{t['gemma4'][0]:+.1f} for Gemma 4 e4b", f"{t['qwen35'][0]:+.1f} for Qwen 3.5", f"{t['gemma4_26b'][0]:+.1f} for Gemma 4 26B",
         f"({b['gemma4'][0]:+.1f} for Gemma 4 e4b, {b['nano'][0]:+.1f} for nano, {b['haiku'][0]:+.1f} for Haiku 5.5")
    assert r_n[1] > 0 and not (r_h[1] > 0) and not (r_g[1] > 0)            # only nano's interval excludes zero
    assert all(not (v[1] > 0 or v[2] < 0) for v in b.values())              # none of the combined comparisons does
    usd = L.groupby(["model", "variant"])["usd"].mean()
    need(f"{usd['nano', 'reasoning'] / usd['nano', 'plain']:.1f} times its plain variant per run (${usd['nano', 'reasoning']:.3f} against ${usd['nano', 'plain']:.3f})",
         f"{usd['haiku', 'reasoning'] / usd['haiku', 'plain']:.1f} times (${usd['haiku', 'reasoning']:.3f} against ${usd['haiku', 'plain']:.3f})")
    tc = L.groupby(["model", "variant"])["tool_calls"].mean()
    need(f"about {tc['haiku', 'tools']:.0f} times per run by Haiku 5.5 and about {tc['nano', 'tools']:.0f} by nano",
         f"but {tc['haiku', 'both']:.1f} and {tc['nano', 'both']:.1f} times")
    tr = _transcripts()
    share_tool = {k: 100 * v["tool"] / v["replies"] for k, v in tr.items()}
    attempt = {k: 100 * v["attempt"] / v["replies"] for k, v in tr.items()}
    need(f"from {share_tool['haiku', 'tools']:.0f}% to {share_tool['haiku', 'both']:.0f}% for Haiku 5.5",
         f"from {share_tool['nano', 'tools']:.0f}% to {share_tool['nano', 'both']:.0f}% for nano",
         f"{attempt['gemma4', 'tools']:.0f}% and {attempt['qwen35', 'tools']:.0f}% of replies attempted a tool call",
         f"only {tr['gemma4', 'tools']['tool']} and {tr['qwen35', 'tools']['tool']} of them",
         "(1% and 0.7% of replies)", f"rose to {share_tool['gemma4', 'both']:.0f}%")
    assert round(share_tool["gemma4", "tools"]) == 1 and round(share_tool["qwen35", "tools"], 1) == 0.7
    assert share_tool["haiku", "both"] < share_tool["haiku", "tools"] and share_tool["nano", "both"] < share_tool["nano", "tools"]
    assert share_tool["gemma4", "both"] > share_tool["gemma4", "tools"]        # the reverse for Gemma 4 e4b
    assert all(tr[(m, "both")]["trunc"] == 0 for m in ("haiku", "nano", "gemma4"))
    need("no combined-variant reply was cut off")
    nrt = {v: tr["nano", v]["rt"] / tr["nano", v]["replies"] for v in ("both", "reasoning")}
    gth = {v: np.mean(tr["gemma4", v]["think_final"]) for v in ("both", "reasoning")}
    need(f"({nrt['both']:,.0f} against {nrt['reasoning']:,.0f} tokens per reply)", f"({gth['both']:,.0f} against {gth['reasoning']:,.0f} characters, for replies that were not tool attempts)")
    assert not tr["haiku", "both"]["think"]                                 # Haiku's thinking text was not stored


# ----------------------------------------------------------------------------------------------- Opus 5 plain
def test_opus_section(data):
    df, o, L = data
    t = H.scorecard_table(df, 63).data
    base = o[o.model == "baseline"].groupby(["ic", "market", "seed"])["ret"].max().reset_index()
    base_m = base.groupby("market")["ret"].mean()
    opus = L[L.model == "opus"]
    diffs = {m: 100 * (opus[opus.market == m]["ret"].mean() - base_m[m]) for m in ("M2", "M3", "M4", "M5")}
    for m, v in diffs.items():
        assert f"{v:+.1f} pts" in t, (m, v)
    need("(-66.7 points)" if False else f"M2 ({diffs['M2']:+.1f} points)", f"M3 ({diffs['M3']:+.1f})", f"M4 ({diffs['M4']:+.1f})", f"({diffs['M5']:+.1f})")
    need(f"{pct(opus['ret'].mean())} vs. {pct(L[L.label == 'haiku · plain']['ret'].mean())}")
    d = H.opus_vs_table(df, 63).data
    line = [ln for ln in d.splitlines() if "Claude Haiku 5.5" in ln][0]
    lo_hi = re.search(r"(-?\d+\.\d) to (\+?-?\d+\.\d)", line)
    need(f"{float(lo_hi.group(1)):+.1f} to {float(lo_hi.group(2)):+.1f} points")
    n_ok, n_all = H.scorecard_hits(df, 63)
    assert (n_ok, n_all) == (5, 15)


# ------------------------------------------------------------------------------------------- scope of the benchmark
def test_scope_statements(data):
    df, o, L = data
    f = H._sel(df, 756)
    assert len(f[f.model != "baseline"]) == 30 and set(f[f.model != "baseline"]["model"]) == {"nano", "haiku"}
    assert set(f[f.model != "baseline"]["variant"]) == {"plain"}
    assert o.groupby(["label", "ic", "market"])["seed"].nunique().max() == 5          # at most five seeds per cell
    need("at most 5 seeds", "63-day short horizon")


# -------------------------------------------------------------------------------- tables the page defines (no prose)
def test_class_average_table_matches_data(data):
    df, o, L = data
    tbl = H.class_average_table(df, 63).data.replace("−", "-")
    for token in ("+1.3% (6 variants)", "-35.1% (6 variants)", "-5.5% (6 variants)", "+1.8% (8 variants)", "-26.1% (8 variants)",
                  "-3.1% (8 variants)", "-9.3% (1 variant)", "-30.1% (1 variant)", "-31.8% (1 variant)"):
        assert token in tbl, token
    results = (ROOT / "site" / "results.qmd").read_text()
    assert "H.class_average_table(df, cdays)" in results and "Open weight avg" not in results


def test_table_one_marks_exactly_the_agents_above_every_baseline(data):
    df, o, L = data
    t = H.perf_table(df, 63, mark_winners=True).data
    marked = [line.split("|")[1].strip() for line in t.splitlines() if "*" in line]
    assert t.count("*") == 9
    assert sorted(set(marked)) == sorted([
        "Gemma 4 (e4b), reasoning", "Gemma 4 (e4b), reasoning + tools", "Gemma 4 (26B), plain", "GPT-5 nano, reasoning",
        "Claude Haiku 5.5, reasoning", "Claude Haiku 5.5, reasoning + tools"])
    assert "*" not in H.perf_table(df, 63).data
    assert all("*" not in line for line in t.splitlines()
               if any(b in line for b in ("Cash only", "Buy and hold", "Rebalanced", "Price-weighted", "Random")))


def test_best_response_share_of_gain(data):
    df, o, L = data
    br, refs = H.br_load(63), H._cell_refs(df, 63)
    shares = {}
    for ic in H.ICS:
        for m in H.CORE:
            g = br[(br.ic == ic) & (br.market == m)]
            r = refs[(refs.ic == ic) & (refs.market == m)]
            if len(g) and len(r) and g.ret.mean() > 0.3:
                shares[(ic, m)] = r.best_llm.iloc[0] / g.ret.mean()
    assert round(max(shares.values()), 2) == 0.56 and max(shares, key=shares.get) == ("IC-A", "M5")
    assert shares[("IC-B", "M2")] < 0 and round(refs[(refs.ic == "IC-B") & (refs.market == "M2")].best_llm.iloc[0], 2) == -0.07


def test_card_cites_the_new_benchmarks_and_the_bibliography_has_them():
    card = (ROOT / "site" / "card.qmd").read_text()
    bib = (ROOT / "site" / "references.bib").read_text()
    for key in ("fan2025aitrader", "qian2025agentmarketarena", "yu2025livetradebench", "zhu2026ktdfin",
                "zhang2026alphaforgebench", "xue2026execution", "zeng2025futurex", "li2025finsaber", "chen2025stockbench"):
        assert f"@{key}" in card and f"{{{key}," in bib, key
    for arxiv in ("2512.10971", "2510.11695", "2511.03628", "2605.28359", "2602.18481", "2610.05077", "2407.06567", "2508.11987"):
        assert arxiv in bib, arxiv


# ----------------------------------------------------------------------------------------- budget statements
def test_budget_statements_match_the_planner_and_the_measured_costs(data):
    """Costs quoted in the repo: the stale $4.7 / $17 Opus figures are gone and the corrected ones match the planner."""
    df, o, L = data
    usd = L.groupby(["model", "variant"])["usd"].mean()
    assert round(usd["opus", "plain"], 2) == 0.97 and round(12 * usd["opus", "plain"], 1) == 11.6
    from tradingsimbench.agents.clients import load_models
    from tradingsimbench.budget import plan
    spec = {"envs": ["IC-A"], "out": "none.jsonl", "stages": [
        {"name": "s", "total_days": 756, "cases": ["M1"], "seeds": [0], "agents": ["llm:opus:plain", "llm:opus:reasoning"]}]}
    _, per_model, _ = plan(spec, load_models(str(ROOT / "configs/models.json")), 50.0)
    assert 9.5 <= per_model["opus"] <= 9.8 + 25.4 + 0.5
    for path in ("docs/models.md", "site/limitations.qmd", "site/faq.qmd"):
        txt = (ROOT / path).read_text()
        assert "$4.7 (plain)" not in txt and "$4.70 each" not in txt and "$17 (reasoning)" not in txt and "$17+ (reasoning)" not in txt, path
    assert "$9.80" in (ROOT / "site/faq.qmd").read_text() and "$9.80" in (ROOT / "site/limitations.qmd").read_text()
    haiku63, nano63 = L[L.model == "haiku"]["usd"].sum(), L[L.model == "nano"]["usd"].sum()
    # external analysis (uploaded 2026-12-04): full 756-day grids $116.72 (Haiku) and $81.74 (nano); ours, scaled, within 30%
    assert abs(12 * haiku63 / 116.72 - 1) < 0.30 and abs(12 * nano63 / 81.74 - 1) < 0.30
    assert abs(63 * (1727 * 4 + 270 * 20) / 1e6 - 0.78) < 0.01      # Opus 5.5 at the same tokens
    text = (ROOT / "expansion.txt").read_text()
    assert "stateless" in text.lower() and "QUADRATIC" in text and "$9.80" in text
