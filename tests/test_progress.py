"""Progress and ETA reporting. No network and no paid API calls."""
import json
import os
import urllib.request

from tradingsimbench.checkpoint import checkpoint_paths, usage_path_for
from tradingsimbench.cli import main
from tradingsimbench.progress import estimate_grid, format_grid, progress_lines, sequence_report
from tradingsimbench.runner import progress_report, run_grid


def _line(text: str, prefix: str) -> str:
    for line in text.splitlines():
        if line.startswith(prefix):
            return line
    raise AssertionError(f"no line starting {prefix!r} in:\n{text}")


def test_two_finished_runs_produce_a_range_and_one_day_does_not():
    jobs = [
        "IC-A|M1|llm:nano:plain|0|63",
        "IC-A|M1|llm:nano:plain|1|63",
        "IC-A|M1|llm:nano:plain|2|63",
        "IC-A|M1|llm:nano:tools|0|63",
    ]
    records = [
        {"key": jobs[0], "status": "ok", "days": 63, "seconds": 6300, "run_usd_total": 0.63},
        {"key": jobs[1], "status": "ok", "days": 63, "seconds": 12600, "run_usd_total": 1.26},
    ]
    text = "\n".join(format_grid(estimate_grid(jobs, records, [], label="63-day")))
    plain = _line(text, "  plain:")
    tools = _line(text, "  tools:")
    assert "2/3" in plain
    assert "1h 45m" in plain and "3h 30m" in plain and "range" in plain
    assert "0.6300" in plain and "1.26" in plain
    assert "insufficient data" in tools
    assert "1h 45m" not in tools

    thin = estimate_grid(
        ["IC-A|M1|llm:nano:reasoning|0|63"], [],
        [{"key": "IC-A|M1|llm:nano:reasoning|0|63", "completed_day": 1,
          "elapsed_seconds": 100, "usd_so_far": 0.01, "day_usd": [0.01]}],
        label="63-day")
    thin_text = "\n".join(format_grid(thin))
    assert "insufficient data" in _line(thin_text, "  reasoning:")
    assert "ETA about" not in _line(thin_text, "  reasoning:")


def test_one_finished_run_plus_the_open_run_is_a_range():
    done = "IC-A|M1|llm:nano:reasoning|0|63"
    live = "IC-A|M1|llm:nano:reasoning|1|63"
    records = [{"key": done, "status": "ok", "days": 63, "seconds": 6300, "run_usd_total": 0.63}]
    opens = [{"key": live, "completed_day": 10, "elapsed_seconds": 500, "usd_so_far": 0.05,
              "day_usd": [0.005] * 10}]
    text = "\n".join(format_grid(estimate_grid([done, live], records, opens, label="63-day")))
    row = _line(text, "  reasoning:")
    assert "44m 10s" in row and "1h 28m" in row and "range" in row
    assert "open reasoning run (10 checkpointed days)" in row
    assert "insufficient data" not in row


def test_open_run_uses_its_own_pace_and_day_cost_range():
    key = "IC-A|M1|llm:nano:reasoning|0|63"
    opens = [{
        "key": key, "completed_day": 2, "elapsed_seconds": 2000, "usd_so_far": 0.04,
        "day_usd": [0.01, 0.03],
    }]
    text = "\n".join(format_grid(estimate_grid([key], [], opens, label="63-day")))
    row = _line(text, "  reasoning:")
    assert "16h 56m" in row
    assert "no finished reasoning run yet" in row
    assert "$0.6100" in row and "$1.83" in row and "range" in row
    assert "0/1" in _line(text, "overall:")


def test_756_plain_scales_from_plain_only():
    from tradingsimbench.progress import finished_samples, sequence_lines
    plain = "IC-A|M1|llm:nano:plain|0|63"
    reasoning = "IC-A|M1|llm:nano:reasoning|0|63"
    tools = "IC-A|M1|llm:nano:tools|0|63"
    long = "IC-A|M1|llm:nano:plain|0|756"
    records = [{"key": plain, "status": "ok", "days": 63, "seconds": 630, "run_usd_total": 0.63}]
    opens = [{
        "key": reasoning, "completed_day": 36, "elapsed_seconds": 36 * 3600,
        "usd_so_far": 0.36, "day_usd": [0.01] * 36,
    }]
    est63 = estimate_grid([plain, reasoning, tools], records, opens, label="63-day")
    est756 = estimate_grid([long], [], [], borrowed=finished_samples(records, {plain}), label="756-day")
    text63 = "\n".join(format_grid(est63))
    text756 = "\n".join(format_grid(est756))
    assert "1d 3h" in _line(text63, "  reasoning:")
    assert "insufficient data" in _line(text63, "  tools:")
    assert "1d 3h" not in _line(text63, "  tools:")
    plain756 = _line(text756, "  plain:")
    assert "scaled from 1 finished 63-day plain run" in plain756
    assert "2h 6m" in plain756
    assert "$7.56" in plain756
    assert "reasoning" not in plain756
    seq = "\n".join(sequence_lines([est63, est756]))
    assert "1d 5h 6m" in seq
    assert "63-day tools" in seq


def test_status_reads_checkpoint_without_calling_the_network(tmp_path, monkeypatch):
    def boom(*_args, **_kwargs):
        raise AssertionError("status tried to use the network")

    monkeypatch.setattr(urllib.request, "urlopen", boom)
    out = tmp_path / "grid.jsonl"
    spec = {
        "name": "nano-63",
        "envs": {"IC-A": {"initial_cash": 5000}},
        "cases": ["M1"],
        "agents": ["llm:nano:reasoning"],
        "seeds": [0],
        "total_days": 63,
        "out": str(out),
    }
    key = "IC-A|M1|llm:nano:reasoning|0|63"
    ckpt, wal = checkpoint_paths(str(out), key)
    os.makedirs(os.path.dirname(ckpt), exist_ok=True)
    with open(ckpt, "w") as handle:
        json.dump({"schema": 1, "completed_day": 36, "finished": False, "key": key}, handle)
    with open(wal, "w") as handle:
        handle.write(json.dumps({"key": key, "day": 36, "usd": 0.01}) + "\n")
    usage = usage_path_for(str(out))
    with open(usage, "w") as handle:
        for day in range(1, 37):
            handle.write(json.dumps({"key": key, "day": day, "usd": 0.01}) + "\n")
    now = 1_000_000.0
    text = "\n".join(progress_lines(
        spec, now=now, started_at=lambda _path: now - 36 * 3600))
    assert "overall: 0/1 (0.0%)" in text
    assert "IC-A M1 llm:nano:reasoning seed 0, trading day 36/63 checkpointed" in text
    assert "1d 3h" in text
    assert "no finished reasoning run yet" in text
    assert "$0.2700" in text
    report = progress_report(spec)
    assert "0 / 1" in report and "open: 1" in report


def test_sequence_status_command_scales_756_and_marks_tools(tmp_path, monkeypatch, capsys):
    def boom(*_args, **_kwargs):
        raise AssertionError("status tried to use the network")

    monkeypatch.setattr(urllib.request, "urlopen", boom)
    root = tmp_path / "results"
    root.mkdir()
    out63 = root / "nano_63.jsonl"
    out756 = root / "nano_756.jsonl"
    key = "A|M1|llm:nano:plain|0|63"
    out63.write_text(json.dumps({
        "key": key, "status": "ok", "days": 63, "seconds": 630, "run_usd_total": 0.63,
    }) + "\n")
    spec63 = {
        "name": "nano-63", "out": str(out63),
        "envs": {"A": {"initial_cash": 1000}}, "cases": ["M1"], "seeds": [0], "total_days": 63,
        "agents": ["llm:nano:plain", "llm:nano:tools"],
    }
    spec756 = {
        "name": "nano-756", "out": str(out756),
        "envs": {"A": {"initial_cash": 1000}}, "cases": ["M1"], "seeds": [0], "total_days": 756,
        "agents": ["llm:nano:plain"],
    }
    path63 = tmp_path / "nano_63.json"
    path756 = tmp_path / "nano_756.json"
    path63.write_text(json.dumps(spec63))
    path756.write_text(json.dumps(spec756))
    text = sequence_report([str(path63), str(path756)])
    assert "1 / 2" in text
    assert "scaled from 1 finished 63-day plain run" in text
    assert "2h 6m" in text
    assert "insufficient data" in _line(text, "  tools:")
    assert "sequence remaining time:" in text
    assert main(["status", str(path63), str(path756)]) == 0
    printed = capsys.readouterr().out
    assert "sequence remaining time:" in printed
    assert "sk-" not in printed


def _install(monkeypatch, fn):
    import tradingsimbench.agents as agents
    from tradingsimbench.agents.clients import Pricing, ScriptedClient

    def mk(cfg, budget_usd=None, ledger=None):
        return ScriptedClient(fn, pricing=Pricing(0, 0), budget_usd=budget_usd, ledger=ledger)

    monkeypatch.setattr(agents, "make_client", mk)


def test_live_log_shows_the_trading_day_and_a_failure_does_not_stop_the_run(tmp_path, monkeypatch):
    calls = {"n": 0}

    def fn(system, messages, reasoning):
        calls["n"] += 1
        market = json.loads(messages[0]["content"].split("market=")[1].split("\n")[0])
        return json.dumps({sorted(market)[0]: 1})

    _install(monkeypatch, fn)
    models = tmp_path / "models.json"
    models.write_text(json.dumps({"m": {"provider": "openai_compat", "model": "gpt-5-nano",
                                       "price_in": 0, "price_out": 0}}))
    spec = {
        "envs": {"A": {"initial_cash": 5000}},
        "cases": ["M1"],
        "agents": ["llm:m:plain"],
        "seeds": [0],
        "total_days": 2,
        "out": str(tmp_path / "r.jsonl"),
    }
    logs = []
    run_grid(spec, str(models), log=logs.append, handle_sigint=False)
    text = "\n".join(logs)
    assert calls["n"] == 2
    assert "[progress] overall:" in text
    assert "trading day 1/2 checkpointed" in text
    assert "trading day 2/2 checkpointed" in text
    assert "this session:" in text
    assert "overall: 1/1 (100.0%)" in text
    assert "insufficient data" in text  # day 1 has no finished run and one checkpoint is not enough

    def boom(*_args, **_kwargs):
        raise RuntimeError("display failed")

    monkeypatch.setattr("tradingsimbench.progress.progress_lines", boom)
    spec["out"] = str(tmp_path / "again.jsonl")
    logs.clear()
    run_grid(spec, str(models), log=logs.append, handle_sigint=False)
    assert any("display skipped (RuntimeError)" in line for line in logs)
    assert any(line.startswith("A|M1|llm:m:plain|0|2: ok") for line in logs)
