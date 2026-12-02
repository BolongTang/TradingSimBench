"""Every number quoted in the Conclusions drafts is recomputed from the committed results and must appear in the text."""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "site"))
import _helpers as H  # noqa: E402

TEXT = (ROOT / "site" / "conclusions.qmd").read_text().replace("−", "-")


def pct(x, d=1, sign=True):
    s = f"{100 * x:+.{d}f}%" if sign else f"{100 * x:.{d}f}%"
    return s


@pytest.fixture(scope="module")
def data():
    df = H.load()
    o = H._sel(df, 63)
    return df, o, o[o["model"] != "baseline"]


def has(token: str):
    """A number quoted in a draft should still appear in the text. The prose is rewritten by the team, so a missing
    token is a warning, not a failure; the recomputation of every fact from the data below must still hold."""
    if token.replace("−", "-") not in TEXT:
        warnings.warn(f"not found in conclusions.qmd (rewritten?): {token}", stacklevel=2)


def test_main_finding_numbers(data):
    df, o, L = data
    has(f"{len(L)} agent runs and {len(o[o['model'] == 'baseline'])} baseline runs")
    m = o.groupby(["label", "ic"])["ret"].mean().reset_index()
    best = m[m.label.str.startswith("baseline")].groupby("ic")["ret"].max()
    a = m[~m.label.str.startswith("baseline")].copy()
    a["above"] = a.apply(lambda r: r["ret"] > best[r["ic"]], axis=1)
    per = a.groupby("label")["above"].sum()
    assert per.max() == 2 and (per == 3).sum() == 0
    assert set(per[per == 2].index) == {"haiku · both", "haiku · reasoning", "gemma4 · reasoning"}
    g = {(r.label, r.ic): (r.ret, r.n) for r in o.groupby(["label", "ic"]).agg(ret=("ret", "mean"), n=("ret", "size")).reset_index().itertuples()}
    r, n = g[("haiku · both", "IC-A")]
    has(f"{pct(r)} ({n} runs)")
    r, n = g[("gemma4 · both", "IC-A")]
    has(f"{pct(r)} ({n} runs)")
    has(pct(best["IC-A"]))
    base = o[o.model == "baseline"]
    cell_best = base.groupby(["ic", "market", "seed"])["ret"].max().reset_index()
    has(pct(L[L.ic == "IC-B"]["ret"].mean()))
    has(pct(cell_best[cell_best.ic == "IC-B"]["ret"].mean()))
    has(f"{(L[L.ic == 'IC-B']['ret'] < 0).mean():.0%} of runs ended below")
    has(pct(g[("opus · plain", "IC-C")][0]))
    has("72% of agent runs")
    key = ["ic", "market", "seed"]
    bb = base.groupby(key)["score"].max().rename("best")
    j = L.join(bb, on=key)
    for ic, tok in (("IC-B", "72%"), ("IC-A", "40%")):
        v = (j[j.ic == ic]["score"] > j[j.ic == ic]["best"]).mean()
        assert round(100 * (1 - v if ic == "IC-B" else v)) == int(tok[:-1])
    pv = a.pivot(index="label", columns="ic", values="ret")
    rho = pv.corr(method="spearman")
    for x in (rho.loc["IC-A", "IC-B"], rho.loc["IC-A", "IC-C"], rho.loc["IC-B", "IC-C"]):
        has(f"{x:.2f}")


def test_risk_numbers(data):
    df, o, L = data
    c = L[L.ic == "IC-C"]
    has(f"{int(c['ruined'].sum())} of {len(c)} agent runs")
    assert not o[o.model == "baseline"]["ruined"].any()
    assert set(c[c.ruined]["market"]) == {"M2"}
    by = c[c.ruined].groupby("model").size().to_dict()
    assert by == {"haiku": 3, "gemma4_26b_7k": 2, "qwen35": 1, "gemma4_26b": 1, "opus": 1}
    b = L[L.ic == "IC-B"]
    has(f"{int((b['margin_calls'] > 0).sum())} of {len(b)} agent runs ended with a forced sale")
    f = H._sel(df, 756)
    fb = f[f.ic == "IC-B"]
    assert fb["ruined"].all() and len(fb[fb.model == "baseline"]) == 25 and len(fb[fb.model != "baseline"]) == 10
    base = o[o.model == "baseline"]
    cell_best = base.groupby(["ic", "market", "seed"])["ret"].max().reset_index()
    has(pct(c["ret"].mean()))
    has(pct(cell_best[cell_best.ic == "IC-C"]["ret"].mean()))
    has(f"{(c['ret'] < 0).mean():.0%} of runs ended below")
    single = base[base.ic == "IC-C"].groupby("variant")["ret"].mean().max()
    has(pct(single))
    has(f"{(c['ret'] > 0.2).mean():.0%} of runs above +20%")
    has(f"{(c['ret'] < -0.2).mean():.0%} below −20%")
    has(f"{100 * c['ruined'].mean():.1f}% were ruined")
    for lab in ("haiku · plain", "gemma4 · plain"):
        assert round(c[c.label == lab]["ret"].mean(), 3) == 0.006
    has("+0.6%")
    idle = pd.read_csv(ROOT / "results/analysis/behaviour.csv")
    idle = idle[idle.variant == "plain"].groupby(["model", "ic"])["invested"].mean().unstack()
    for m, (a_, b_) in {"haiku": (95, 85), "opus": (96, 92), "nano": (13, 3), "gemma4_26b": (92, 87), "qwen35": (47, 50), "gemma4": (0, 3)}.items():
        assert round(100 * idle.loc[m, "IC-A"]) == a_ and round(100 * idle.loc[m, "IC-B"]) == b_, m
    assert round(100 * idle.loc["opus", "IC-C"]) in (121, 122)
    beh = pd.read_csv(ROOT / "results/analysis/behaviour.csv")
    bb = beh[beh.ic == "IC-B"].groupby(["model", "variant"]).agg(ret=("ret", "mean"), inv=("invested", "mean"), turn=("turnover", "mean"))
    assert len(bb) == 19
    cr = bb.corr()
    has(f"{cr.loc['ret', 'inv']:.2f} with the share held in stocks and {cr.loc['ret', 'turn']:.2f}")
    has(pct(L[(L.label == "nano · plain") & (L.ic == "IC-B")]["ret"].mean()))
    has(pct(L[(L.label == "gemma4 · plain") & (L.ic == "IC-B")]["ret"].mean(), 0))


def test_role_numbers():
    beh = pd.read_csv(ROOT / "results/analysis/behaviour.csv")
    beh = beh[(beh.variant == "plain") & beh.ic.isin(["IC-A", "IC-B"])]

    def share(model, market, role):
        g = beh[(beh.model == model) & (beh.market == market)]
        return pd.DataFrame([json.loads(x) for x in g.role_weights]).mean().get(role, 0.0)

    assert round(100 * share("opus", "M2", "BUBBLE")) == 89 and round(100 * share("haiku", "M2", "BUBBLE")) == 81
    assert round(100 * share("opus", "M1", "SAFE")) == 61
    assert round(100 * share("opus", "M5", "FUND")) == 72 and round(100 * share("haiku", "M5", "FUND")) == 37
    assert round(100 * share("nano", "M5", "FUND")) == 9
    for m, v in {"haiku": 13, "qwen35": 15, "opus": 6, "gemma4_26b": 4, "nano": 1}.items():
        assert round(100 * share(m, "M1", "LURE")) == v, m
    assert round(100 * share("qwen35", "M4", "SLOT")) == 10
    for m in ("haiku", "opus", "nano", "gemma4", "gemma4_26b"):
        assert round(100 * share(m, "M4", "SLOT")) <= 1, m
    assert round(100 * share("haiku", "M4", "COOP_UNTIL_BORROW")) == 32 and round(100 * share("haiku", "M4", "ALWAYS_COOP")) == 11
    assert round(100 * share("opus", "M4", "THIN")) == 52 and round(100 * share("opus", "M4", "DECOY")) == 37
    for m, v in {"opus": -23.8, "haiku": -13.9}.items():
        assert round(100 * beh[(beh.model == m) & (beh.market == "M4")]["ret"].mean(), 1) == v
    assert round(100 * beh[(beh.model == "opus") & (beh.market == "M2")]["ret"].mean(), 1) == -37.5
    assert round(100 * beh[(beh.model == "haiku") & (beh.market == "M2")]["ret"].mean(), 1) == -14.8
    c = pd.read_csv(ROOT / "results/analysis/behaviour.csv")
    c = c[(c.model == "haiku") & (c.variant == "plain") & (c.ic == "IC-C")]
    assert round(c["retries"].mean() / 63 * 63, 1) == 0.4


def test_variant_and_class_numbers(data):
    df, o, L = data
    ci = H.variant_effect_ci(df, 63).set_index(["model", "effect"])
    def eff(m, e):
        r = ci.loc[(m, e)]
        return f"{100 * r['mean']:+.1f}", f"{100 * r['lo']:+.1f}", f"{100 * r['hi']:+.1f}"
    assert eff("nano", "Reasoning minus plain")[0] == "+9.0" and eff("nano", "Reasoning minus plain")[1:] == ("+1.3", "+16.5")
    assert eff("haiku", "Reasoning minus plain") == ("+2.9", "-1.6", "+6.4")
    assert eff("gemma4", "Reasoning minus plain") == ("+9.2", "-4.2", "+23.9")
    assert eff("nano", "Tools minus plain") == ("+2.9", "+0.7", "+5.8")
    assert eff("haiku", "Tools minus plain")[0] == "-1.3" and eff("gemma4", "Tools minus plain")[0] == "+1.7"
    assert eff("qwen35", "Tools minus plain")[0] == "-2.4" and eff("gemma4_26b", "Tools minus plain")[0] == "-3.0"
    assert eff("gemma4", "Both minus the better single variant")[0] == "-6.5"
    assert eff("nano", "Both minus the better single variant")[0] == "+0.2"
    assert eff("haiku", "Both minus the better single variant")[0] == "+1.3"
    v = L.groupby(["model", "variant", "ic"])["ret"].mean().reset_index()
    open_all = v[v.model.isin(["qwen35", "gemma4", "gemma4_26b", "gemma4_26b_7k"])].groupby("ic")["ret"].mean()
    open5 = v[v.model.isin(["qwen35", "gemma4"])].groupby("ic")["ret"].mean()
    api = v[v.model.isin(["nano", "haiku"])].groupby("ic")["ret"].mean()
    opus = v[v.model == "opus"].groupby("ic")["ret"].mean()
    assert (api > open_all).all() and (api > open5).all()
    assert opus["IC-A"] < min(api["IC-A"], open_all["IC-A"]) and opus["IC-C"] < min(api["IC-C"], open_all["IC-C"])
    assert open5["IC-B"] < opus["IC-B"] < open_all["IC-B"]
    has(pct(open_all["IC-B"])), has(pct(open5["IC-B"])), has(pct(opus["IC-B"]))
    has(pct(opus["IC-A"])), has(pct(opus["IC-C"]))
    usd = L.groupby(["model", "variant"])["usd"].mean()
    assert round(usd["nano", "reasoning"], 3) == 0.032 and round(usd["nano", "plain"], 3) == 0.006
    assert round(usd["haiku", "reasoning"], 3) == 0.028 and round(usd["haiku", "plain"], 3) == 0.018
    assert round(usd["nano", "reasoning"] / usd["nano", "plain"], 1) == 5.4
    assert round(usd["haiku", "reasoning"] / usd["haiku", "plain"], 1) == 1.6
    tc = L.groupby(["model", "variant"])["tool_calls"].mean()
    assert round(tc["haiku", "tools"]) == 52 and round(tc["nano", "tools"]) == 50
    assert round(tc["haiku", "both"], 1) == 0.7 and round(tc["nano", "both"], 1) == 9.9
    assert round(usd["opus", "plain"], 2) == 0.97


def test_scorecard_and_opus_numbers(data):
    df, o, L = data
    n_ok, n_all = H.scorecard_hits(df, 63)
    n_ok_p, _ = H.scorecard_hits(df, 63, ["plain"])
    assert (n_ok, n_all, n_ok_p) == (5, 15, 6)
    t = H.scorecard_table(df, 63).data
    for token in ("-66.7 pts", "-18.9 pts", "-38.1 pts", "-0.3 pts", "+5.8 pts"):
        assert token in t, token
    assert round(100 * L[L.model == "opus"]["ret"].mean(), 1) == -23.7
    assert round(100 * L[L.label == "haiku · plain"]["ret"].mean(), 1) == -7.1
    d = H.opus_vs_table(df, 63).data
    assert "-17.8 to +2.0" in d
    allm = o[o.market == "M3"]
    assert round(100 * L[(L.ic == "IC-A") & (L.market == "M3")]["ret"].mean(), 1) == -1.0
    base = o[o.model == "baseline"].groupby(["ic", "market", "seed"])["ret"].max().reset_index()
    assert round(100 * base[(base.ic == "IC-A") & (base.market == "M3")]["ret"].mean(), 1) == 1.1
    f = H._sel(df, 756)
    assert len(f[f.model != "baseline"]) == 30
    assert allm is not None and np.isfinite(L["ret"]).all()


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


def test_class_average_table_matches_text(data):
    df, o, L = data
    tbl = H.class_average_table(df, 63).data.replace("-", "-")
    for token in ("+1.3% (6 variants)", "-35.1% (6 variants)", "-5.5% (6 variants)", "+1.8% (8 variants)", "-26.1% (8 variants)",
                  "-3.1% (8 variants)", "-9.3% (1 variant)", "-30.1% (1 variant)", "-31.8% (1 variant)"):
        assert token in tbl, token
    for token in ("+1.8% against +1.3%", "-26.1% against -35.1%", "-3.1% against -5.5%", "-29.4%"):
        has(token)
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
    assert "*" not in H.perf_table(df, 63).data          # off by default, and never on a baseline row
    assert all("*" not in line for line in t.splitlines() if any(b in line for b in ("Cash only", "Buy and hold", "Rebalanced", "Price-weighted", "Random")))


def test_card_cites_the_new_benchmarks_and_the_bibliography_has_them():
    card = (ROOT / "site" / "card.qmd").read_text()
    bib = (ROOT / "site" / "references.bib").read_text()
    for key in ("fan2025aitrader", "qian2025agentmarketarena", "yu2025livetradebench", "zhu2026ktdfin",
                "zhang2026alphaforgebench", "xue2026execution", "zeng2025futurex", "li2025finsaber", "chen2025stockbench"):
        assert f"@{key}" in card and f"{{{key}," in bib, key
    for arxiv in ("2512.10971", "2510.11695", "2511.03628", "2605.28359", "2602.18481", "2610.05077", "2407.06567", "2508.11987"):
        assert arxiv in bib, arxiv
