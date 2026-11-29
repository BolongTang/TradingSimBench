"""Docs and site must agree with the code (names, prices, plan) and render without results."""
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "site"))

from tradingsimbench.agents.clients import load_models  # noqa: E402
from tradingsimbench.markets import BY_SLUG, MARKET_SPECS  # noqa: E402
from tradingsimbench.presets import MENU, PUBLISHED  # noqa: E402


def read(p):
    return (ROOT / p).read_text()


def test_markets_doc_names_every_market_case_slug_and_class():
    d = read("docs/markets.md")
    for mid, spec in MARKET_SPECS.items():
        assert f"**{mid}**" in d or f"### {mid}" in d, mid
    for slug, cls in BY_SLUG.items():
        assert f"`{slug}`" in d, f"slug {slug} missing from markets.md"
        assert f"`{cls.__name__}`" in d, f"class {cls.__name__} missing"
    assert "deferred" in d.lower()  # case 11


def test_markets_doc_component_counts_match_code():
    import numpy as np
    from tradingsimbench.markets import get_case
    d = read("docs/markets.md")
    for mid in MARKET_SPECS:
        c = get_case(mid)
        c.reset(np.random.default_rng(0), 100)
        row = [l for l in d.splitlines() if l.startswith(f"| **{mid}**")]
        assert row and f"| {c.n} |" in row[0], f"{mid}: expected {c.n} instruments in {row}"


def test_ic_doc_matches_presets():
    d = read("docs/initial_conditions.md")
    for name in list(PUBLISHED) + list(MENU):
        assert f"`{name}`" in d or name in d, name
    a, b, c = (PUBLISHED[k] for k in ("IC-A", "IC-B", "IC-C"))
    assert b["living_cost"] == 25.0 and b["living_cost_cash_frac"] == 0.2
    assert "max($25, 20% of cash at hand)" in d and "$2,000" in d
    assert "0.3%" in d and "$0.25" in d and f"{c['borrow_rate']*100:.0f}%" in d


def test_models_doc_matches_models_json():
    d = read("docs/models.md")
    m = load_models(str(ROOT / "configs/models.json"))
    for key, cfg in m.items():
        assert f"`{cfg['model']}`" in d, cfg["model"]
        assert f"`{key}`" in d
        assert f"{cfg['price_in']:.2f}" in d or f"{cfg['price_in']:g}" in d, (key, cfg["price_in"])
        assert f"{cfg['price_out']:.2f}" in d or f"{cfg['price_out']:g}" in d
        if "budget_usd" in cfg:
            assert f"${cfg['budget_usd']}" in d, key
    assert "TSB_MAX_BUDGET_USD" in d


def test_models_doc_budget_total_matches_planner():
    from tradingsimbench.budget import plan
    spec = json.loads(read("configs/official.json"))
    _, per_model, _ = plan(spec, load_models(str(ROOT / "configs/models.json")), 50.0)
    total = sum(per_model.values())
    assert f"{total:.2f}" in read("docs/models.md"), f"update models.md: planned total is {total:.2f}"


def test_plan_has_a_real_common_horizon_and_a_full_horizon():
    spec = json.loads(read("configs/official.json"))
    by_model = {}
    for st in spec["stages"]:
        for a in st["agents"]:
            if a.startswith("llm:"):
                by_model.setdefault(a.split(":")[1], set()).add(st["total_days"])
    assert set(by_model) == {"qwen35", "gemma4", "gemma4_26b", "gemma4_26b_7k", "nano", "haiku", "opus"}
    assert set.intersection(*by_model.values()) == {63}  # the shortest common horizon is 63, not 126
    # full 3 years only where affordable: the two cheap API models (local 4B models and Opus never run it)
    assert 756 in by_model["nano"] and 756 in by_model["haiku"]
    assert not any(756 in by_model[m] for m in ("qwen35", "gemma4", "opus"))


def test_smoke_spec_runs_baseline_and_is_valid_json():
    spec = json.loads(read("configs/smoke.json"))
    assert spec["total_days"] == 3 and all(a.split(":")[1] in load_models(str(ROOT / "configs/models.json"))
                                           for a in spec["agents"] if a.startswith("llm:"))


def test_overleaf_zip_matches_source():
    import zipfile
    z = zipfile.ZipFile(ROOT / "docs/overleaf/testing_with_real_models.zip")
    assert z.read("main.tex").decode() == read("docs/overleaf/main.tex")
    tex = read("docs/overleaf/main.tex")
    for cmd in ("ping", "budget", "run configs/smoke.json", "run configs/official.json", "report"):
        assert cmd in tex
    assert "TSB\\_MAX\\_BUDGET\\_USD" in tex and "OLLAMA\\_CONTEXT\\_LENGTH" in tex


# ---------------------------------------------------------------- site helpers
@pytest.fixture
def H(monkeypatch, tmp_path):
    monkeypatch.setenv("TSB_RESULTS", str(tmp_path / "none.jsonl"))
    import importlib
    import _helpers
    return importlib.reload(_helpers)


def test_site_placeholder_mode(H):
    df = H.load()
    assert not H.has_data(df) and "PLACEHOLDER" in H.banner(df)
    assert H.common_days(df)[0] == 63 and H.full_days(df) == 756
    for fn in (H.perf_table, H.ruin_table, H.beat_table, H.variant_table, H.reliability_table, H.seed_sd_table,
               H.borrowed_band_table):
        out = fn(df, 63).data
        assert "—" in out
    assert "nano · plain" in H.perf_table(df, 63).data and "opus · plain" in H.perf_table(df, 63).data
    assert "opus · reasoning" not in H.perf_table(df, 63).data  # removed from the plan 2026-11-27
    assert "opus" not in H.perf_table(df, 756).data  # Opus is not planned at the full horizon
    H.cost_table(df)
    for f in (H.fig_returns(df, 63), H.fig_survival(df, 63), H.fig_equity(df, 63, "IC-A", "M1")):
        assert f is not None


def test_site_with_results_and_common_horizon_logic(H, tmp_path, monkeypatch):
    from tradingsimbench.agents import make_agent
    from tradingsimbench.runner import run_grid
    out = tmp_path / "r.jsonl"
    spec = {"envs": ["IC-A", "IC-B"], "out": str(out), "include_history": True, "stages": [
        {"total_days": 20, "cases": ["M1", "M2"], "seeds": [0, 1],
         "agents": ["baseline:cash", "baseline:bh_1n", "baseline:rebal_1n"]},
        {"total_days": 40, "cases": ["M1"], "seeds": [0], "agents": ["baseline:cash"]}]}
    run_grid(spec, log=lambda *_: None)
    monkeypatch.setenv("TSB_RESULTS", str(out))
    import importlib
    import _helpers as H2
    H2 = importlib.reload(H2)
    df = H2.load()
    assert H2.has_data(df) and len(df) == 2 * 2 * 3 * 2 + 2
    t = H2.perf_table(df, 20).data
    assert "baseline · cash" in t and "n=4" in t and "$" in t
    assert H2.ruin_table(df, 20).data.count("0/4") >= 3
    # common horizon is computed over LLM models only; with none, it falls back to the plan
    assert H2.common_days(df)[0] == 63
    assert "completed runs" in H2.banner(df)
    for f in (H2.fig_returns(df, 20), H2.fig_survival(df, 20), H2.fig_equity(df, 20, "IC-A", "M1")):
        assert f is not None


def test_local_specs_only_use_ollama_models_and_match_official():
    off = json.loads(read("configs/official.json"))
    for name in ("local", "local_quick"):
        spec = json.loads(read(f"configs/{name}.json"))
        sts = spec.get("stages") or [spec]
        for st in sts:
            for a in st["agents"]:
                assert a.startswith("baseline:") or a.split(":")[1] in ("qwen35", "gemma4"), (name, a)
    local = json.loads(read("configs/local.json"))
    assert local["out"] == off["out"]  # same keys/file: an official run later resumes instead of repeating
    assert local["stages"] == [s for s in off["stages"]
                               if all(a.startswith("baseline:") or a.split(":")[1] in ("qwen35", "gemma4") for a in s["agents"])]
    assert len(local["stages"]) == 9  # the teammates' local plan (local_5day.json), restaged
    from tradingsimbench.budget import plan
    _, per_model, _ = plan(local, load_models(str(ROOT / "configs/models.json")), 50.0)
    assert sum(per_model.values()) == 0


def test_structured_local_configs_are_valid_and_separate_from_published():
    m = load_models(str(ROOT / "configs/models_local_structured.json"))
    assert set(m) == {"qwen_s", "deepseek_s"} and all(v["structured_output"] and v["price_in"] == 0 for v in m.values())
    assert "structured_output" not in json.dumps(load_models(str(ROOT / "configs/models.json")))
    spec = json.loads(read("configs/local_structured_quick.json"))
    assert all(a.startswith("baseline:") or a.split(":")[1] in m for a in spec["agents"])
    from tradingsimbench.agents import make_agent
    assert make_agent("llm:qwen_s:plain", m, {}).client.structured_output is True


def test_example_ab_config_differs_only_by_format_example():
    m = load_models(str(ROOT / "configs/models_ab.json"))
    assert set(m) == {"nano", "haiku", "nano_noex", "haiku_noex"}
    for k in ("nano", "haiku"):
        a, b = dict(m[k]), dict(m[k + "_noex"])
        assert a.get("agent", {}).get("format_example", True) is True
        assert b["agent"]["format_example"] is False
        b["agent"] = {x: y for x, y in b["agent"].items() if x != "format_example"}
        a["agent"] = {x: y for x, y in a.get("agent", {}).items() if x != "format_example"}
        assert a == b
    spec = json.loads(read("configs/ab_example.json"))
    off = json.loads(read("configs/official.json"))
    assert spec["out"] == off["out"] and spec["total_days"] == 63
    from tradingsimbench.budget import plan
    _, per, _ = plan(spec, m, 50.0)
    assert 0 < sum(per.values()) < 2.5  # cheap by design
    from tradingsimbench.agents import make_agent
    assert make_agent("llm:nano_noex:plain", m, {}).format_example is False
    assert make_agent("llm:nano:plain", m, {}).format_example is True


def test_per_model_token_assumptions_and_over_cap_flag():
    from tradingsimbench.budget import assumptions_for, plan, render
    m = load_models(str(ROOT / "configs/models.json"))
    spec = json.loads(read("configs/official.json"))
    assert m["opus"]["token_assumptions"]["plain_out_tokens"] == 270
    assert assumptions_for(spec, m["opus"])["plain_out_tokens"] == 270
    assert assumptions_for(spec, m["nano"])["plain_out_tokens"] is None  # others keep the default
    _, with_override, _ = plan(spec, m, 50.0)
    m2 = json.loads(json.dumps(m))
    m2["opus"].pop("token_assumptions")
    _, without, _ = plan(spec, m2, 50.0)
    assert with_override["opus"] > 1.2 * without["opus"]  # verbose prose before the JSON costs real money
    assert with_override["nano"] == pytest.approx(without["nano"])
    m3 = json.loads(json.dumps(m))
    m3["opus"]["budget_usd"] = 5
    rows, per, calls = plan(spec, m3, 50.0)
    out = render(rows, per, calls, m3, 50.0)
    assert "OVER CAP" in out and "WARNING" in out
    assert "OVER CAP" not in render(*plan(spec, m, 50.0), m, 50.0)


def test_opus_specs_match_official_and_fit_the_cap():
    off = json.loads(read("configs/official.json"))
    opus = json.loads(read("configs/opus.json"))
    assert opus["out"] == off["out"]
    assert opus["stages"] == [s for s in off["stages"] if any(a.startswith("llm:opus") for a in s["agents"])]
    from tradingsimbench.budget import plan
    m = load_models(str(ROOT / "configs/models.json"))
    _, per, _ = plan(opus, m, 50.0)
    assert set(per) == {"opus"} and per["opus"] <= m["opus"]["budget_usd"]
    smoke = json.loads(read("configs/smoke_opus.json"))
    assert smoke["total_days"] == 3 and {a for a in smoke["agents"] if a.startswith("llm:")} == {"llm:opus:plain"}
    doc = read("docs/opus_run.md")
    for needle in ("configs/opus.json", "configs/smoke_opus.json", "TSB_MAX_BUDGET_USD", "gunzip -c", f"${per['opus']:.1f}"):
        assert needle in doc, needle
