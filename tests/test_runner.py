import json

import pytest

from tradingsimbench.cli import main
from tradingsimbench.report import load, summarize
from tradingsimbench.runner import run_grid

SPEC = {
    "envs": {"A": {"initial_cash": 500}},
    "cases": [2, "crypto"],
    "agents": ["baseline:cash", "baseline:bh_1n", "baseline:random"],
    "seeds": [0, 1],
    "total_days": 60,
}


def test_grid_runs_resumes_and_reports(tmp_path):
    out = tmp_path / "r.jsonl"
    spec = {**SPEC, "out": str(out)}
    run_grid(spec, log=lambda *_: None)
    recs = load(str(out))
    assert len(recs) == 2 * 3 * 2 and all(r["status"] == "ok" for r in recs)
    run_grid(spec, log=lambda *_: None)  # resume: nothing new
    assert len(load(str(out))) == len(recs)
    spec["seeds"] = [0, 1, 2]
    run_grid(spec, log=lambda *_: None)
    assert len(load(str(out))) == 2 * 3 * 3
    md = summarize(load(str(out)))
    assert "baseline:cash" in md and "| agent |" in md and "vs best baseline" in md


def test_same_seed_same_result_across_invocations(tmp_path):
    outs = []
    for k in range(2):
        out = tmp_path / f"{k}.jsonl"
        run_grid({**SPEC, "out": str(out)}, log=lambda *_: None)
        outs.append({r["key"]: r["final_net_worth"] for r in load(str(out))})
    assert outs[0] == outs[1]


def test_unreachable_endpoint_recorded_as_error(tmp_path, monkeypatch):
    monkeypatch.setattr('tradingsimbench.agents.clients.time.sleep', lambda s: None)
    models = tmp_path / "models.json"
    models.write_text(json.dumps({"m": {"provider": "openai_compat", "model": "x",
                                        "base_url": "http://127.0.0.1:9/v1", "price_in": 1, "price_out": 1}}))
    out = tmp_path / "r.jsonl"
    spec = {**SPEC, "agents": ["llm:m:plain"], "out": str(out), "seeds": [0]}
    run_grid(spec, str(models), log=lambda *_: None)  # unreachable endpoint -> recorded error, no crash
    recs = load(str(out))
    assert recs and all(r["status"] in ("error", "incomplete") for r in recs)


def test_cli_smoke(capsys, tmp_path):
    assert main(["list-cases"]) == 0
    assert "arbitrage" in capsys.readouterr().out
    assert main(["demo", "2", "--days", "30"]) == 0
    assert "bh_1n" in capsys.readouterr().out
    assert main(["estimate-cost", "--price-in", "4", "--price-out", "20"]) == 0
    assert "$" in capsys.readouterr().out


def _fake_models(tmp_path):
    p = tmp_path / "models.json"
    p.write_text(json.dumps({
        "paid": {"provider": "openai_compat", "model": "x", "price_in": 100.0, "price_out": 100.0},
        "free": {"provider": "openai_compat", "model": "y", "variants": ["plain"]},
    }))
    return str(p)


@pytest.fixture
def fake_clients(monkeypatch):
    from tradingsimbench.agents.clients import ScriptedClient, Pricing
    import tradingsimbench.agents as agents

    def mk(cfg, budget_usd=None, ledger=None):
        pr = Pricing(cfg.get("price_in", 0), cfg.get("price_out", 0))
        return ScriptedClient(lambda s, m, r: "{}", pricing=pr, budget_usd=budget_usd, ledger=ledger)
    monkeypatch.setattr(agents, "make_client", mk)


def test_stages_ledger_cap_resume_and_unsupported_variants(tmp_path, monkeypatch, fake_clients):
    monkeypatch.setenv("TSB_MAX_BUDGET_USD", "0.5")
    out = tmp_path / "o" / "r.jsonl"
    spec = {"envs": ["IC-A"], "out": str(out), "seeds": [0, 1], "total_days": 5, "transcripts": True,
            "stages": [
                {"cases": ["M1"], "agents": ["baseline:cash", "llm:free:plain", "llm:free:reasoning"]},
                {"cases": ["M2"], "total_days": 7, "agents": ["llm:paid:plain"]},
            ]}
    run_grid(spec, _fake_models(tmp_path), log=lambda *_: None)
    recs = load(str(out))
    free = [r for r in recs if r["agent"] == "llm:free:plain"]
    assert len(free) == 2 and all(r["status"] == "ok" and r["run_usd"] == 0 for r in free)  # free never blocked
    assert not any(r["agent"] == "llm:free:reasoning" for r in recs)  # unsupported variant skipped
    assert {r["days"] for r in recs} == {5, 7}  # stages carry their own horizon
    paid = [r for r in recs if r["agent"] == "llm:paid:plain"]
    assert paid[0]["status"] in ("ok", "incomplete")
    spent = sum(r["run_usd"] for r in recs)
    assert spent >= 0.5 and len(paid) <= 2  # cap hit; the remaining paid run is not attempted
    assert any(r["status"] == "incomplete" for r in recs) or len(paid) == 1
    # transcripts are gzipped and only for LLM runs
    tfiles = list((out.parent / "transcripts").glob("*.jsonl.gz"))
    assert tfiles and all("llm" in f.name for f in tfiles)
    # resume with a lower remaining budget: ledger is rebuilt from the results file
    n_before = len(load(str(out)))
    run_grid(spec, _fake_models(tmp_path), log=lambda *_: None)
    again = load(str(out))
    assert len(again) - n_before <= 1  # only the incomplete paid run (if any) retried; nothing else repeats


def test_budget_planner_and_shipped_specs():
    from tradingsimbench.agents.clients import load_models
    from tradingsimbench.budget import plan
    spec = json.load(open("configs/official.json"))
    models = load_models("configs/models.json")
    rows, per_model, calls = plan(spec, models, 50.0)
    total = sum(per_model.values())
    assert 0 < total < 50.0 * 0.85  # leaves >= 15% headroom under the hard cap
    assert sum(m["budget_usd"] for k, m in models.items() if m.get("budget_usd")) <= 50.0
    for k, usd in per_model.items():
        cap = models[k].get("budget_usd")
        if cap is not None:
            assert usd <= cap, f"{k}: estimate {usd:.2f} exceeds its cap {cap}"
    assert not any(m in ("qwen", "deepseek") and u > 0 for _, m, _, _, _, _, u in rows)
    # planned scope matches the published design: 3 ICs x 5 core markets
    assert all(r[3] % 5 == 0 for r in rows)  # runs divisible by markets
    for st in spec["stages"]:
        for c in st["cases"]:
            assert c in [f"M{i}" for i in range(1, 11)]


def test_result_line_reports_ruin_day():
    from tradingsimbench.report import result_line
    ok = {"agent": "llm:x:plain", "days_played": 756, "ruined": False, "score": 650.0, "title": "T",
          "env": {"total_days": 756, "initial_cash": 500.0}}
    assert "made $+150.00" in result_line(ok) and "756 days" in result_line(ok)
    ruined = {**ok, "ruined": True, "days_played": 211, "score": 0.0}
    assert "ruined on day 211 of 756" in result_line(ruined)


def test_unreachable_model_aborts_after_three_failures(tmp_path, monkeypatch):
    monkeypatch.setattr('tradingsimbench.agents.clients.time.sleep', lambda s: None)
    models = tmp_path / "m.json"
    models.write_text(json.dumps({"dead": {"provider": "openai_compat", "model": "x",
                                           "base_url": "http://127.0.0.1:9/v1"}}))
    out = tmp_path / "r.jsonl"
    spec = {**SPEC, "agents": ["llm:dead:plain"], "out": str(out), "seeds": [0, 1, 2, 3, 4, 5]}
    run_grid(spec, str(models), log=lambda *_: None)
    recs = load(str(out))
    assert len(recs) == 3 and all(r["status"] == "error" for r in recs)


def test_ping_command(tmp_path, capsys, monkeypatch):
    from tradingsimbench.agents.clients import ScriptedClient, Pricing
    import tradingsimbench.agents.clients as clients
    monkeypatch.setattr(clients, "make_client",
                        lambda cfg, budget_usd=None, ledger=None: ScriptedClient(lambda s, m, r: '{"ok": 1}',
                                                                                 pricing=Pricing(1.0, 1.0), ledger=ledger))
    models = _fake_models(tmp_path)
    assert main(["ping", "paid", "--models", models]) == 0
    out = capsys.readouterr().out
    assert '{"ok": 1}' in out and "cost=$" in out
    assert main(["ping", "nope", "--models", models]) == 2


def test_empty_transcript_removed_when_run_fails_before_any_reply(tmp_path, monkeypatch):
    monkeypatch.setattr('tradingsimbench.agents.clients.time.sleep', lambda s: None)
    models = tmp_path / "m.json"
    models.write_text(json.dumps({"dead": {"provider": "openai_compat", "model": "x",
                                           "base_url": "http://127.0.0.1:9/v1"}}))
    out = tmp_path / "r.jsonl"
    run_grid({**SPEC, "agents": ["llm:dead:plain"], "out": str(out), "seeds": [0], "transcripts": True},
             str(models), log=lambda *_: None)
    assert not list((tmp_path / "transcripts").glob("*.gz"))
