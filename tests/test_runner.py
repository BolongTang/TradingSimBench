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
