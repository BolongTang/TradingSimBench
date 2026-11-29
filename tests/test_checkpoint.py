"""Day-level resume, spend ledger, and provider error handling. No live API calls."""
import io
import json
import os
import urllib.error
import urllib.request

import pytest

from tradingsimbench.agents.clients import (Completion, OpenAICompatClient, Pricing, QuotaExceeded,
                                            ScriptedClient, SpendLedger, http_post)
from tradingsimbench.checkpoint import (CheckpointError, CheckpointIncompatible, Interrupted,
                                        load_checkpoint, load_wal, save_checkpoint)
from tradingsimbench.report import load
from tradingsimbench.runner import progress_report, run_grid


def _models(tmp_path, price=0.0):
    path = tmp_path / "models.json"
    path.write_text(json.dumps({"m": {"provider": "openai_compat", "model": "gpt-5-nano",
                                      "price_in": price, "price_out": price}}))
    return str(path)


def _install(monkeypatch, fn, price=0.0):
    import tradingsimbench.agents as agents

    def mk(cfg, budget_usd=None, ledger=None):
        return ScriptedClient(fn, pricing=Pricing(price, price), budget_usd=budget_usd, ledger=ledger)

    monkeypatch.setattr(agents, "make_client", mk)


def _spec(tmp_path, name, days=5, variant="plain"):
    out = tmp_path / name / "r.jsonl"
    return {
        "envs": {"A": {"initial_cash": 5000}},
        "cases": ["M1"],
        "agents": [f"llm:m:{variant}"],
        "seeds": [0],
        "total_days": days,
        "max_retries": 2,
        "out": str(out),
    }


def _buy(counter):
    def fn(system, messages, reasoning):
        counter["n"] += 1
        market = json.loads(messages[0]["content"].split("market=")[1].split("\n")[0])
        return json.dumps({sorted(market)[0]: 1})
    return fn


def _tool_then_hold(counter):
    def fn(system, messages, reasoning):
        counter["n"] += 1
        if not messages[-1]["content"].startswith("tool output:"):
            return '{"tool":"python","code":"print(1)"}'
        return "{}"
    return fn


def test_interrupted_run_resumes_without_repeating_calls_or_changing_the_result(tmp_path, monkeypatch):
    split_calls = {"n": 0}
    _install(monkeypatch, _buy(split_calls))
    spec = _spec(tmp_path, "split")
    with pytest.raises(Interrupted):
        run_grid(spec, _models(tmp_path), log=lambda *_: None, stop_before_day=3, handle_sigint=False)
    assert split_calls["n"] == 2
    assert not os.path.exists(spec["out"]) or open(spec["out"]).read().strip() == ""
    run_grid(spec, _models(tmp_path), log=lambda *_: None, handle_sigint=False)
    assert split_calls["n"] == 5
    done = [r for r in load(spec["out"]) if r["status"] == "ok"]
    assert len(done) == 1 and done[0]["resumed_from_day"] == 2

    full_calls = {"n": 0}
    _install(monkeypatch, _buy(full_calls))
    full = _spec(tmp_path, "full")
    run_grid(full, _models(tmp_path), log=lambda *_: None, handle_sigint=False)
    assert full_calls["n"] == 5
    full_done = load(full["out"])[0]
    assert done[0]["final_net_worth"] == full_done["final_net_worth"]
    assert done[0]["nw_history"] == full_done["nw_history"]
    assert done[0]["n_trade_days"] == full_done["n_trade_days"]
    assert done[0]["fees_paid"] == full_done["fees_paid"]

    # Do this before swapping the scripted client, so a repeated call would show up on split_calls.
    run_grid(spec, _models(tmp_path), log=lambda *_: None, handle_sigint=False)
    assert split_calls["n"] == 5  # a second resume does not call the model again
    assert len(load(spec["out"])) == 1
    usage = (tmp_path / "split" / "usage.jsonl").read_text().strip().splitlines()
    assert len(usage) == 5


def test_mid_day_saved_tool_call_is_not_repeated(tmp_path, monkeypatch):
    calls = {"n": 0}
    _install(monkeypatch, _tool_then_hold(calls))
    spec = _spec(tmp_path, "tool", days=3, variant="tools")
    with pytest.raises(Interrupted):
        run_grid(spec, _models(tmp_path), log=lambda *_: None, stop_after_completions=1, handle_sigint=False)
    assert calls["n"] == 1
    run_grid(spec, _models(tmp_path), log=lambda *_: None, handle_sigint=False)
    assert calls["n"] == 6  # 2 calls per day; the saved tool request was replayed, not sent again
    rows = load(spec["out"])
    assert len(rows) == 1 and rows[0]["status"] == "ok"
    assert rows[0]["usage"]["tool_calls"] >= 1


def test_incompatible_checkpoint_stops_and_is_not_deleted(tmp_path, monkeypatch):
    calls = {"n": 0}
    _install(monkeypatch, _buy(calls))
    spec = _spec(tmp_path, "bad", days=2)
    with pytest.raises(Interrupted):
        run_grid(spec, _models(tmp_path), log=lambda *_: None, stop_before_day=2, handle_sigint=False)
    from tradingsimbench.checkpoint import checkpoint_paths
    path, _wal = checkpoint_paths(spec["out"], "A|M1|llm:m:plain|0|2")
    saved = json.loads(open(path).read())
    saved["fingerprint"] = "not-this-code"
    with open(path, "w") as handle:
        json.dump(saved, handle)
    with pytest.raises(CheckpointIncompatible):
        run_grid(spec, _models(tmp_path), log=lambda *_: None, handle_sigint=False)
    assert calls["n"] == 1
    assert json.loads(open(path).read())["fingerprint"] == "not-this-code"


def test_checkpoint_refuses_to_move_backwards(tmp_path):
    path = tmp_path / "c.json"
    base = {"fingerprint": "abc", "schema": 1, "completed_day": 4, "cash": 1, "shares": [0],
            "symbols": ["AAAA"], "targets": [[0]], "n_trade_days": 0, "n_invalid_retries": 0,
            "n_invalid_fallbacks": 0, "margin_calls": 0, "fees_paid": 0}
    save_checkpoint(str(path), dict(base))
    older = dict(base, completed_day=2)
    with pytest.raises(CheckpointError):
        save_checkpoint(str(path), older)
    assert load_checkpoint(str(path))["completed_day"] == 4


def test_partial_wal_line_is_ignored(tmp_path):
    path = tmp_path / "w.jsonl"
    path.write_text('{"day": 2, "text": "{}"}\n{"day": 2, "text":\n')
    rows = load_wal(str(path), 2)
    assert rows == [{"day": 2, "text": "{}"}]


def test_recorded_spend_survives_restart_and_blocks_the_next_call(tmp_path, monkeypatch):
    calls = {"n": 0}
    _install(monkeypatch, _buy(calls), price=1.0)
    spec = _spec(tmp_path, "paid", days=4)
    with pytest.raises(Interrupted):
        run_grid(spec, _models(tmp_path, price=1), log=lambda *_: None, stop_before_day=3, handle_sigint=False)
    usage_path = tmp_path / "paid" / "usage.jsonl"
    spent = sum(json.loads(line)["usd"] for line in usage_path.read_text().splitlines())
    assert spent > 0 and calls["n"] == 2
    monkeypatch.setenv("TSB_MAX_BUDGET_USD", repr(spent / 2))
    monkeypatch.setenv("TSB_BUDGET_MARGIN_USD", "0")
    run_grid(spec, _models(tmp_path, price=1), log=lambda *_: None, handle_sigint=False)
    assert calls["n"] == 2  # cap already reached; the next day was not sent
    rows = load(spec["out"])
    assert rows and rows[-1]["status"] == "incomplete"


def test_quota_stop_keeps_the_checkpoint_and_a_higher_cap_resumes(tmp_path, monkeypatch):
    """A credit or local-budget stop leaves finished days on disk. The same spec resumes them."""
    from tradingsimbench.agents.clients import QuotaExceeded
    from tradingsimbench.checkpoint import checkpoint_paths, load_checkpoint

    first = {"n": 0}

    def exhaust(system, messages, reasoning):
        first["n"] += 1
        if first["n"] > 2:
            raise QuotaExceeded("credit_balance_exhausted")
        return "{}"

    monkeypatch.setenv("TSB_MAX_BUDGET_USD", "50")
    monkeypatch.setenv("TSB_BUDGET_MARGIN_USD", "0")
    _install(monkeypatch, exhaust)
    spec = _spec(tmp_path, "quota", days=4)
    run_grid(spec, _models(tmp_path), log=lambda *_: None, handle_sigint=False)
    assert first["n"] == 3
    path, wal = checkpoint_paths(spec["out"], "A|M1|llm:m:plain|0|4")
    saved = load_checkpoint(path)
    assert saved["completed_day"] == 2 and saved["finished"] is False
    assert os.path.exists(path) and os.path.exists(wal)
    paused = load(spec["out"])
    assert paused[-1]["status"] == "incomplete"
    assert "credit_balance_exhausted" in paused[-1]["error"]

    second = {"n": 0}
    _install(monkeypatch, _buy(second))
    monkeypatch.setenv("TSB_MAX_BUDGET_USD", "50")
    run_grid(spec, _models(tmp_path), log=lambda *_: None, handle_sigint=False)
    assert first["n"] == 3  # the exhausted client is not called again
    assert second["n"] == 2  # days 3 and 4 only
    done = [r for r in load(spec["out"]) if r["status"] == "ok"]
    assert len(done) == 1 and done[0]["resumed_from_day"] == 2
    ledger = [json.loads(line) for line in (tmp_path / "quota" / "usage.jsonl").read_text().splitlines()]
    assert len(ledger) == 4
    assert load_checkpoint(path)["completed_day"] == 4
    assert load_checkpoint(path)["finished"] is True


def test_margin_stops_before_any_call(tmp_path, monkeypatch):
    calls = {"n": 0}
    _install(monkeypatch, _buy(calls), price=1.0)
    monkeypatch.setenv("TSB_MAX_BUDGET_USD", "5")
    monkeypatch.setenv("TSB_BUDGET_MARGIN_USD", "5")
    spec = _spec(tmp_path, "margin", days=2)
    run_grid(spec, _models(tmp_path, price=1), log=lambda *_: None, handle_sigint=False)
    assert calls["n"] == 0
    assert load(spec["out"])[0]["status"] == "incomplete"


def test_quota_is_not_retried_and_rate_limit_is(monkeypatch):
    monkeypatch.setattr("tradingsimbench.agents.clients.time.sleep", lambda _s: None)
    seen = {"n": 0}

    def quota(req, timeout=None):
        seen["n"] += 1
        body = b'{"error":{"code":"credit_balance_exhausted","message":"no credits"}}'
        raise urllib.error.HTTPError(req.full_url, 429, "quota", {}, io.BytesIO(body))

    monkeypatch.setattr(urllib.request, "urlopen", quota)
    with pytest.raises(QuotaExceeded):
        http_post("https://api.openai.com/v1/chat/completions", {}, {"model": "gpt-5-nano"})
    assert seen["n"] == 1

    seen["n"] = 0

    class Resp:
        def __init__(self):
            self._body = b'{"choices":[{"message":{"content":"{}"}}],"usage":{}}'

        def read(self):
            return self._body

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def limited(req, timeout=None):
        seen["n"] += 1
        if seen["n"] < 3:
            body = b'{"error":{"code":"rate_limit_exceeded","message":"rate limit"}}'
            raise urllib.error.HTTPError(req.full_url, 429, "rate", {}, io.BytesIO(body))
        return Resp()

    monkeypatch.setattr(urllib.request, "urlopen", limited)
    out = http_post("https://api.openai.com/v1/chat/completions", {}, {"model": "gpt-5-nano"})
    assert out["choices"][0]["message"]["content"] == "{}"
    assert seen["n"] == 3


def test_remote_disconnected_is_retried_without_a_saved_response(monkeypatch):
    import http.client
    monkeypatch.setattr("tradingsimbench.agents.clients.time.sleep", lambda _s: None)
    seen = {"n": 0}

    class Resp:
        def read(self):
            return b'{"choices":[{"message":{"content":"{}"}}],"usage":{}}'

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def flaky(req, timeout=None):
        seen["n"] += 1
        if seen["n"] == 1:
            raise http.client.RemoteDisconnected("Remote end closed connection without response")
        return Resp()

    monkeypatch.setattr(urllib.request, "urlopen", flaky)
    out = http_post("https://api.openai.com/v1/chat/completions", {}, {"model": "gpt-5-nano"})
    assert out["choices"][0]["message"]["content"] == "{}"
    assert seen["n"] == 2

    seen["n"] = 0

    def always(req, timeout=None):
        seen["n"] += 1
        raise http.client.RemoteDisconnected("Remote end closed connection without response")

    monkeypatch.setattr(urllib.request, "urlopen", always)
    with pytest.raises(http.client.RemoteDisconnected):
        http_post("https://api.openai.com/v1/chat/completions", {}, {"model": "gpt-5-nano"}, retries=1)
    assert seen["n"] == 2


def test_dropped_connections_are_resumed_and_do_not_skip_the_model(tmp_path, monkeypatch):
    import http.client
    calls = {"n": 0}

    def fn(system, messages, reasoning):
        calls["n"] += 1
        if calls["n"] <= 3:
            raise http.client.RemoteDisconnected("Remote end closed connection without response")
        market = json.loads(messages[0]["content"].split("market=")[1].split("\n")[0])
        return json.dumps({sorted(market)[0]: 1})

    _install(monkeypatch, fn)
    spec = _spec(tmp_path, "drops", days=1)
    spec["seeds"] = [0, 1, 2]
    logs = []
    run_grid(spec, _models(tmp_path), log=logs.append, handle_sigint=False)
    rows = [r for r in load(spec["out"]) if r.get("status") == "ok"]
    assert calls["n"] == 6
    assert len(rows) == 3
    assert any(line.startswith("[recover]") for line in logs)
    assert not any(line.startswith("[abort]") for line in logs)


def test_openai_truncation_is_logged_and_reasoning_text_is_not_the_answer():
    def tr(url, headers, body):
        return {"id": "x", "model": "gpt-5-nano-2025-08-07",
                "choices": [{"finish_reason": "length", "message": {"content": "", "reasoning": '{"AAAA": 1}'}}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 100,
                          "completion_tokens_details": {"reasoning_tokens": 100}}}

    client = OpenAICompatClient("gpt-5-nano", "https://api.openai.com/v1", "k", transport=tr)
    out = client.complete("s", [{"role": "user", "content": "hi"}], reasoning=True, max_tokens=50)
    assert out.text == "" and out.truncated and out.reasoning_tokens == 100
    assert out.out_tokens == 100 and out.model_reported == "gpt-5-nano-2025-08-07"
    # The billed output already includes reasoning tokens; the cost must not add them a second time.
    assert client.pricing.cost(Completion("{}", out_tokens=100, reasoning_tokens=100)) == client.pricing.cost(
        Completion("{}", out_tokens=100))


def test_status_reports_completed_and_open_runs(tmp_path, monkeypatch):
    calls = {"n": 0}
    _install(monkeypatch, _buy(calls))
    spec = _spec(tmp_path, "status", days=2)
    with pytest.raises(Interrupted):
        run_grid(spec, _models(tmp_path), log=lambda *_: None, stop_before_day=2, handle_sigint=False)
    text = progress_report(spec)
    assert "0 / 1" in text and "open: 1" in text
    run_grid(spec, _models(tmp_path), log=lambda *_: None, handle_sigint=False)
    text = progress_report(spec)
    assert "1 / 1" in text and "open: 0" in text


def test_dotenv_does_not_override_or_print(monkeypatch, tmp_path, capsys):
    from tradingsimbench.cli import load_dotenv
    env = tmp_path / ".env"
    env.write_text('OPENAI_API_KEY=from-file\nTSB_MAX_BUDGET_USD=3\n# comment\n\n')
    monkeypatch.setenv("OPENAI_API_KEY", "already-set")
    monkeypatch.delenv("TSB_MAX_BUDGET_USD", raising=False)
    load_dotenv(str(env), force=True)
    assert os.environ["OPENAI_API_KEY"] == "already-set"
    assert os.environ["TSB_MAX_BUDGET_USD"] == "3"
    assert "from-file" not in capsys.readouterr().out


def test_nano_specs_match_the_official_nano_slice():
    from tradingsimbench.agents.clients import load_models
    from tradingsimbench.budget import plan
    models = load_models("configs/models_nano.json")
    assert set(models) == {"nano"}
    nano = models["nano"]
    assert nano["model"] == "gpt-5-nano"
    assert nano["price_in"] == 0.05 and nano["price_out"] == 0.4 and nano["price_cache_read"] == 0.005
    assert nano["token_param"] == "max_completion_tokens"
    assert nano["reasoning_off"] == {"reasoning_effort": "minimal"}
    assert nano["reasoning_on"] == {"reasoning_effort": "low"}
    assert nano["agent"]["truncation_retry_hint"] is True
    smoke = json.load(open("configs/smoke_nano.json"))
    assert smoke["total_days"] == 3 and smoke["envs"] == ["IC-A"] and smoke["cases"] == ["M1"]
    assert {a for a in smoke["agents"] if a.startswith("llm:")} == {
        "llm:nano:plain", "llm:nano:reasoning", "llm:nano:tools", "llm:nano:both"}
    assert not any(a.startswith("llm:") and ":nano:" not in a for a in smoke["agents"])
    long = json.load(open("configs/nano_756.json"))
    assert long["stages"][0]["total_days"] == 756
    assert [a for a in long["stages"][0]["agents"] if a.startswith("llm:")] == ["llm:nano:plain"]
    official = json.load(open("configs/official.json"))
    _, off, _ = plan(official, load_models("configs/models.json"), 50)
    _, part63, _ = plan(json.load(open("configs/nano_63.json")), models, 11)
    _, part756, _ = plan(long, models, 11)
    assert part63["nano"] + part756["nano"] == pytest.approx(off["nano"], rel=1e-9)
    assert part63["nano"] + part756["nano"] < nano["budget_usd"]
    shared = load_models("configs/models.json")["nano"]
    assert shared["reasoning_on"] == {"reasoning_effort": "low"}
    low_grid = json.load(open("configs/nano_63_low.json"))
    medium_grid = json.load(open("configs/nano_63.json"))
    assert low_grid["out"] == "results/nano_low/nano_63_low.jsonl"
    assert medium_grid["out"] == "results/nano/nano_63.jsonl"
    assert low_grid["envs"] == medium_grid["envs"] == ["IC-A", "IC-B", "IC-C"]
    assert low_grid["stages"][0]["cases"] == medium_grid["stages"][0]["cases"]
    assert low_grid["stages"][0]["seeds"] == [0, 1, 2, 3, 4]
    assert low_grid["stages"][1]["agents"] == ["llm:nano:reasoning", "llm:nano:tools", "llm:nano:both"]
    assert low_grid["stages"][0]["total_days"] == 63
    assert shared["reasoning_off"] == {"reasoning_effort": "minimal"}
    assert shared["agent"]["reasoning_extra_tokens"] == 7000
    assert shared["agent"]["truncation_retry_hint"] is True
    published = load_models("configs/models.json")
    assert published["haiku"]["agent"]["reasoning_extra_tokens"] == 3000
    assert published["gemma4"]["agent"]["reasoning_extra_tokens"] == 3000  # (deepseek retired 2026-11-27)
    assert published["qwen35"]["agent"]["reasoning_extra_tokens"] == 3000
    assert published["opus"]["agent"]["reasoning_extra_tokens"] == 6000
    assert "truncation_retry_hint" not in published["haiku"]["agent"]
    from tradingsimbench.agents.clients import ScriptedClient
    from tradingsimbench.agents.llm import LLMAgent

    def ceiling(cfg, variant):
        agent = LLMAgent(ScriptedClient(lambda *_: "{}"), variant, **cfg["agent"])
        return agent.max_tokens + agent.tools_max_tokens_bonus

    assert ceiling(nano, "plain") == 1000
    assert ceiling(nano, "tools") == 1600
    assert ceiling(nano, "reasoning") == 8000
    assert ceiling(nano, "both") == 8600
    assert ceiling(shared, "reasoning") == 8000 and ceiling(shared, "both") == 8600
    pilot_models = load_models("configs/models_nano_medium_pilot.json")
    assert set(pilot_models) == {"nano"}
    pilot_cfg = pilot_models["nano"]
    assert pilot_cfg["reasoning_on"] == {"reasoning_effort": "medium"}
    assert pilot_cfg["reasoning_off"] == {"reasoning_effort": "minimal"}
    assert pilot_cfg["agent"]["reasoning_extra_tokens"] == 7000
    assert ceiling(pilot_cfg, "plain") == 1000
    assert ceiling(pilot_cfg, "tools") == 1600
    assert ceiling(pilot_cfg, "reasoning") == 8000
    assert ceiling(pilot_cfg, "both") == 8600
    pilot = json.load(open("configs/pilot_nano_medium.json"))
    assert pilot["envs"] == ["IC-A"] and pilot["cases"] == ["M1"] and pilot["seeds"] == [0]
    assert pilot["total_days"] == 5 and pilot["max_retries"] == 2
    assert pilot["out"].startswith("results/diag/")
    assert pilot["agents"] == ["llm:nano:reasoning", "llm:nano:both"]
    diag_models = load_models("configs/models_nano_effort.json")
    assert set(diag_models) == {"nano_low", "nano_medium"}
    assert diag_models["nano_low"]["reasoning_on"] == {"reasoning_effort": "low"}
    assert diag_models["nano_medium"]["reasoning_on"] == {"reasoning_effort": "medium"}
    assert diag_models["nano_low"]["model"] == diag_models["nano_medium"]["model"] == "gpt-5-nano"
    for cfg in diag_models.values():
        assert cfg["price_in"] == 0.05 and cfg["price_out"] == 0.4
        assert cfg["agent"]["reasoning_extra_tokens"] == 3000
        assert cfg["agent"]["truncation_retry_hint"] is True
        assert cfg["budget_usd"] == 0.5
    diag = json.load(open("configs/diag_nano_effort.json"))
    assert diag["envs"] == ["IC-A"] and diag["cases"] == ["M1"] and diag["seeds"] == [0]
    assert diag["total_days"] == 3 and diag["max_retries"] == 2
    assert diag["out"].startswith("results/diag/")
    assert diag["agents"] == [
        "llm:nano_low:reasoning", "llm:nano_low:both",
        "llm:nano_medium:reasoning", "llm:nano_medium:both"]


def test_result_usage_is_not_the_shared_client_total(tmp_path, monkeypatch):
    calls = {"n": 0}
    _install(monkeypatch, _buy(calls), price=1.0)
    spec = _spec(tmp_path, "shared", days=3)
    spec["agents"] = ["llm:m:plain", "llm:m:reasoning"]
    run_grid(spec, _models(tmp_path, price=1), log=lambda *_: None, handle_sigint=False)
    rows = load(spec["out"])
    assert [r["agent"] for r in rows] == ["llm:m:plain", "llm:m:reasoning"]
    assert calls["n"] == 6
    ledger = [json.loads(line) for line in (tmp_path / "shared" / "usage.jsonl").read_text().splitlines()]
    for row in rows:
        mine = [r for r in ledger if r["key"] == row["key"]]
        usage = row["usage"]
        assert usage["calls"] == len(mine) == 3
        assert usage["in"] == sum(r["in"] for r in mine)
        assert usage["out"] == sum(r["out"] for r in mine)
        assert usage["usd"] == round(sum(r["usd"] for r in mine), 6)
        assert usage["reasoning_tokens"] == sum(int(r.get("reasoning_tokens") or 0) for r in mine)
        assert usage["truncated"] == sum(int(bool(r.get("truncated"))) for r in mine)
    assert rows[1]["usage"]["calls"] == 3
    assert rows[1]["usage"]["in"] < sum(r["in"] for r in ledger)


def test_resumed_result_usage_counts_calls_from_before_the_pause(tmp_path, monkeypatch):
    calls = {"n": 0}
    _install(monkeypatch, _buy(calls), price=1.0)
    spec = _spec(tmp_path, "resume-usage", days=4)
    with pytest.raises(Interrupted):
        run_grid(spec, _models(tmp_path, price=1), log=lambda *_: None, stop_before_day=3, handle_sigint=False)
    run_grid(spec, _models(tmp_path, price=1), log=lambda *_: None, handle_sigint=False)
    row = load(spec["out"])[0]
    ledger = [json.loads(line) for line in (tmp_path / "resume-usage" / "usage.jsonl").read_text().splitlines()]
    assert row["resumed_from_day"] == 2 and calls["n"] == 4
    assert row["usage"]["calls"] == len(ledger) == 4
    assert row["usage"]["in"] == sum(r["in"] for r in ledger)
    assert row["usage"]["usd"] == round(sum(r["usd"] for r in ledger), 6)
    assert row["run_usd_total"] == row["usage"]["usd"]


def test_margin_env_defaults(monkeypatch):
    monkeypatch.delenv("TSB_BUDGET_MARGIN_USD", raising=False)
    assert SpendLedger.from_env().margin == 0.0
    monkeypatch.setenv("TSB_BUDGET_MARGIN_USD", "1.25")
    assert SpendLedger.from_env().margin == 1.25
    monkeypatch.setenv("TSB_BUDGET_MARGIN_USD", "-1")
    with pytest.raises(ValueError):
        SpendLedger.from_env()
