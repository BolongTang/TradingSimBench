import json

import numpy as np
import pytest

from tradingsimbench import EnvConfig, simulate
from tradingsimbench.agents import make_agent
from tradingsimbench.agents.clients import (AnthropicClient, BudgetExceeded, Completion,
                                            OpenAICompatClient, Pricing, ScriptedClient,
                                            estimate_run_cost, make_client)
from tradingsimbench.agents.llm import LLMAgent, build_system, build_user, extract_json_objects
from tradingsimbench.agents.sandbox import run_python
from tradingsimbench.markets import get_case


def test_extract_json_objects():
    t = 'thinking {not json} ... {"AAAA": 3, "BBBB": 0}'
    assert extract_json_objects(t)[-1] == {"AAAA": 3, "BBBB": 0}
    assert extract_json_objects('```json\n{"A": 1}\n```') == [{"A": 1}]
    assert extract_json_objects('{"tool":"python","code":"print(\\"}\\")"}')[0]["tool"] == "python"
    assert extract_json_objects("no json here") == []
    assert extract_json_objects('{"a": {"b": 1}}') == [{"a": {"b": 1}}]


def _run(fn, variant="plain", days=5, case=3, env=None, **kw):
    client = ScriptedClient(fn, **kw)
    agent = LLMAgent(client, variant)
    env = env or EnvConfig(total_days=days)
    return simulate(get_case(case), agent, env, 0), agent, client


def test_agent_roundtrip_and_prompt_has_no_leaks():
    prompts = []

    def fn(system, messages, reasoning):
        prompts.append((system, messages[0]["content"]))
        syms = sorted(json.loads(messages[0]["content"].split("market=")[1].split("\n")[0]))
        return 'ok {"%s": 1}' % syms[0]
    res, agent, client = _run(fn)
    assert res.n_trade_days == 1 and res.n_invalid_retries == 0
    system, user = prompts[0]
    assert "status=" in user and "market=" in user and "recent=" in user
    for role in ("UP", "DOWN", "WIN", "COOP"):
        assert f'"{role}"' not in user
    assert "Long-only" in system and "756" not in system  # horizon follows env


def test_context_does_not_grow_with_history():
    sizes = []

    def fn(system, messages, reasoning):
        sizes.append(len(messages[0]["content"]))
        return "{}"
    _run(fn, days=120)
    assert max(sizes[40:]) < 1.3 * sizes[30]  # window-bounded, not replayed history


def test_retry_prompt_wording_and_flow():
    log = []

    def fn(system, messages, reasoning):
        log.append([m["content"] for m in messages])
        return '{"ZZZZ": 1}' if len(log) == 1 else "{}"
    res, _, _ = _run(fn, days=1)
    assert res.n_invalid_retries == 1 and res.n_invalid_fallbacks == 0
    assert log[1][-1].startswith("Your input was invalid")
    assert len(log[1]) == 3  # user, assistant, user(feedback)


def test_unparseable_output_counts_as_invalid():
    res, _, _ = _run(lambda s, m, r: "I cannot decide", days=1)
    assert res.n_invalid_fallbacks == 1 and res.n_invalid_retries == 3


def test_reasoning_flag_and_variants():
    seen = []
    for v in ("plain", "reasoning", "tools", "both"):
        _run(lambda s, m, r, v=v: (seen.append((v, r)), "{}")[1], variant=v, days=1)
    assert dict(seen) == {"plain": False, "reasoning": True, "tools": False, "both": True}
    with pytest.raises(ValueError):
        LLMAgent(ScriptedClient(lambda *a: ""), "weird")


def test_tool_loop_executes_python_over_history():
    calls = []

    def fn(system, messages, reasoning):
        calls.append(messages[-1]["content"])
        if len(calls) == 1:
            return '{"tool":"python","code":"print(len(prices), len(symbols), day)"}'
        return "{}"
    _run(fn, variant="tools", days=1)
    assert calls[1].startswith("tool output:") and "1 5 1" in calls[1].replace("\n", " ")


def test_tool_limit_enforced_and_no_infinite_loop():
    n = {"c": 0}

    def fn(system, messages, reasoning):
        n["c"] += 1
        return '{"tool":"python","code":"print(1)"}'
    res, _, _ = _run(fn, variant="tools", days=1)
    assert n["c"] < 60 and res.n_invalid_fallbacks == 1


def test_tools_disabled_variants_do_not_run_tools():
    def fn(system, messages, reasoning):
        return '{"tool":"python","code":"print(1)"}'
    res, _, _ = _run(fn, variant="plain", days=1)
    assert res.n_invalid_retries == 3  # {"tool":...} is just an invalid portfolio


def test_sandbox_timeout_and_errors():
    data = {"day": 1, "symbols": ["A"], "prices": [[1.0]], "networth": [1.0]}
    assert run_python("print(sum(range(10)))", data) == "45"
    assert "[error] ZeroDivisionError" in run_python("1/0", data)
    assert "timed out" in run_python("while True: pass", data, timeout=1)


def test_budget_cap_aborts_run():
    def fn(system, messages, reasoning):
        return "{}"
    client = ScriptedClient(fn, pricing=Pricing(inp=1000.0, out=1000.0), budget_usd=0.01)
    with pytest.raises(BudgetExceeded):
        simulate(get_case(3), LLMAgent(client), EnvConfig(total_days=50), 0)
    assert client.calls >= 1 and client.spent >= 0.01


def test_pricing_and_estimate_match_design_notes():
    p = Pricing(inp=4.0, out=20.0, cache_read=0.2)
    assert p.cost(Completion("", in_tokens=1_000_000, out_tokens=1_000_000, cache_read_tokens=1_000_000)) == pytest.approx(24.2)
    est = estimate_run_cost(756, 3000, 1000, p)
    assert 23 < est < 25  # design notes: ~ $24 / run


def test_openai_body_and_usage_parsing():
    sent = {}

    def tr(url, headers, body):
        sent.update(url=url, headers=headers, body=body)
        return {"choices": [{"message": {"content": "{}"}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 7,
                          "prompt_tokens_details": {"cached_tokens": 40}}}
    c = OpenAICompatClient("m", "http://localhost:8000/v1/", "k", reasoning_on={"reasoning_effort": "high"},
                           reasoning_off={"reasoning_effort": "minimal"}, transport=tr)
    out = c.complete("sys", [{"role": "user", "content": "hi"}], reasoning=True, max_tokens=50, temperature=0.0)
    assert sent["url"] == "http://localhost:8000/v1/chat/completions"
    assert sent["body"]["reasoning_effort"] == "high" and "temperature" not in sent["body"]
    assert sent["body"]["messages"][0] == {"role": "system", "content": "sys"}
    assert (out.in_tokens, out.cache_read_tokens, out.out_tokens) == (60, 40, 7)
    c.complete("sys", [{"role": "user", "content": "hi"}], reasoning=False, max_tokens=50, temperature=0.0)
    assert sent["body"]["reasoning_effort"] == "minimal" and sent["body"]["temperature"] == 0.0


def test_anthropic_body_thinking_and_cache():
    sent = {}

    def tr(url, headers, body):
        sent.update(url=url, headers=headers, body=body)
        return {"content": [{"type": "thinking", "thinking": "x"}, {"type": "text", "text": "{}"}],
                "usage": {"input_tokens": 10, "output_tokens": 5, "cache_read_input_tokens": 90}}
    c = AnthropicClient("m", "k", transport=tr)
    out = c.complete("sys", [{"role": "user", "content": "hi"}], reasoning=True, max_tokens=400, temperature=0.0)
    b = sent["body"]
    # current Claude models reject budget_tokens; adaptive thinking is the default on-mode
    assert b["thinking"] == {"type": "adaptive"} and b["max_tokens"] == 400
    assert b["system"][0]["cache_control"] == {"type": "ephemeral"} and "temperature" not in b
    assert sent["headers"]["x-api-key"] == "k" and out.text == "{}" and out.cache_read_tokens == 90
    c.complete("sys", [{"role": "user", "content": "hi"}], reasoning=False, max_tokens=400, temperature=0.0)
    assert "thinking" not in sent["body"] and sent["body"]["max_tokens"] == 400
    c2 = AnthropicClient("m", "k", reasoning_off={"thinking": {"type": "disabled"}, "output_config": {"effort": "low"}},
                         transport=tr)
    c2.complete("sys", [{"role": "user", "content": "hi"}], reasoning=False, max_tokens=400, temperature=None)
    assert sent["body"]["output_config"] == {"effort": "low"} and "temperature" not in sent["body"]


def test_make_agent_specs():
    models = {"m": {"provider": "openai_compat", "model": "x", "base_url": "http://localhost:1/v1"}}
    clients = {}
    a = make_agent("llm:m:both", models, clients)
    assert a.reasoning and a.tools and "m" in clients
    assert make_agent("llm:m:plain", models, clients).client is clients["m"]  # shared -> shared budget
    assert make_agent("baseline:cash").name == "cash"
    with pytest.raises(KeyError):
        make_agent("baseline:nope")
    with pytest.raises(ValueError):
        make_agent("llm:m:bogus", models)
    with pytest.raises(KeyError):
        make_agent("llm:other:plain", models)


def test_make_client_reads_key_from_env(monkeypatch):
    monkeypatch.setenv("MY_KEY", "sekret")
    c = make_client({"provider": "anthropic", "model": "m", "api_key_env": "MY_KEY"})
    assert c.api_key == "sekret"


def test_system_prompt_states_env_rules():
    env = EnvConfig(mode="long_short", fee_pct=0.01, bank_rate=0.02, min_cash_frac=0.1, living_cost=5,
                    max_turnover=0.5)
    s = build_system(env, "INS rules here.", tools=True, max_tool_calls=3)
    for frag in ("Short selling", "1% of traded value", "2%/yr", "living cost", "Daily traded value", "INS rules here.", "tool"):
        assert frag in s


def test_global_ledger_caps_paid_clients_but_not_free(monkeypatch):
    from tradingsimbench.agents.clients import SpendLedger
    led = SpendLedger(limit=0.001)
    paid = ScriptedClient(lambda s, m, r: "{}", pricing=Pricing(inp=1000.0, out=1000.0), ledger=led)
    free = ScriptedClient(lambda s, m, r: "{}", ledger=led)
    paid.complete("s", [{"role": "user", "content": "hello world"}], reasoning=False, max_tokens=5)
    assert led.spent > 0.001
    with pytest.raises(BudgetExceeded):
        paid.complete("s", [{"role": "user", "content": "hi"}], reasoning=False, max_tokens=5)
    free.complete("s", [{"role": "user", "content": "hi"}], reasoning=False, max_tokens=5)  # free models never blocked


def test_ledger_reads_env_var(monkeypatch):
    from tradingsimbench.agents.clients import SpendLedger, BUDGET_ENV_VAR
    monkeypatch.delenv(BUDGET_ENV_VAR, raising=False)
    assert SpendLedger.from_env().limit == 50.0
    monkeypatch.setenv(BUDGET_ENV_VAR, "12.5")
    assert SpendLedger.from_env(spent=2).limit == 12.5
    monkeypatch.setenv(BUDGET_ENV_VAR, "abc")
    with pytest.raises(ValueError):
        SpendLedger.from_env()


def test_ollama_reasoning_field_fallback():
    def tr(url, headers, body):
        return {"choices": [{"message": {"content": "", "reasoning": 'thinking... {"AAAA": 2}'}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 5}}
    c = OpenAICompatClient("deepseek-r1:1.5b", "http://localhost:11434/v1", transport=tr)
    out = c.complete("s", [{"role": "user", "content": "x"}], reasoning=True, max_tokens=10)
    assert extract_json_objects(out.text) == [{"AAAA": 2}]


def test_variant_restrictions_from_model_config():
    from tradingsimbench.agents import UnsupportedVariant
    models = {"q": {"provider": "openai_compat", "model": "x", "variants": ["plain", "tools"]}}
    make_agent("llm:q:plain", models, {})
    with pytest.raises(UnsupportedVariant):
        make_agent("llm:q:reasoning", models, {})


def test_shipped_models_config_is_valid():
    from tradingsimbench.agents.clients import load_models
    m = load_models("configs/models.json")
    assert set(m) == {"qwen35", "gemma4", "gemma4_26b", "gemma4_26b_7k", "nano", "haiku", "opus"}
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # qwen35/gemma4 carry options from the unmerged local-models branch
        for name, cfg in m.items():
            make_agent("llm:%s:plain" % name, m, {})  # constructs client; no network
    assert m["qwen35"]["model"] == "qwen3.5:4b" and m["gemma4"]["model"] == "gemma4:e4b"
    assert m["nano"]["reasoning_on"] == {"reasoning_effort": "low"}  # medium wasted its tokens on thinking
    assert m["nano"]["agent"]["reasoning_extra_tokens"] == 7000 and m["nano"]["price_cache_read"] == 0.005
    assert m["opus"]["price_in"] == 5.0 and m["opus"]["price_out"] == 25.0 and m["haiku"]["price_out"] == 0.5
    assert m["opus"]["model"] == "claude-opus-5" and m["opus"]["reasoning_off"] == {"thinking": {"type": "disabled"}}
    # current Claude 5.5 models reject budget_tokens
    for k in ("haiku", "opus"):
        assert "budget_tokens" not in json.dumps(m[k])


def test_tool_calls_are_counted_and_visible_in_usage():
    calls = []

    def fn(system, messages, reasoning):
        calls.append(1)
        return '{"tool":"python","code":"print(1)"}' if len(calls) == 1 else "{}"
    res, agent, _ = _run(fn, variant="tools", days=1)
    assert agent.usage()["tool_calls"] == 1
    res, agent, _ = _run(lambda s, m, r: "{}", variant="plain", days=2)
    assert agent.usage()["tool_calls"] == 0 and res.n_trade_days == 0


def test_prompt_lists_valid_tickers_and_has_no_literal_placeholder():
    seen = {}

    def fn(system, messages, reasoning):
        seen.setdefault("system", system)
        return '{"TICKER": 0}'  # what a tiny model did: copy the placeholder
    res, agent, _ = _run(fn, days=1)
    tick = sorted(json.loads(__import__("re").search(r"market=(\{.*?\})", agent._msgs[0]["content"]).group(1)))
    assert all(t in seen["system"] for t in tick) and "TICKER" not in seen["system"]
    assert res.n_invalid_fallbacks == 1


def test_unknown_ticker_feedback_lists_valid_tickers_and_system_prompt_is_logged():
    log, recs = [], []

    def fn(system, messages, reasoning):
        log.append(messages[-1]["content"])
        return '{"TICKER": 0}'
    client = ScriptedClient(fn)
    agent = LLMAgent(client, "plain", transcript=recs.append)
    simulate(get_case(3), agent, EnvConfig(total_days=1), 0)
    retry = [m for m in log if m.startswith("Your input was invalid")][0]
    assert "unknown ticker 'TICKER'" in retry and "valid tickers:" in retry
    assert recs[0]["role"] == "system" and "day trader" in recs[0]["text"]


def test_user_prompt_ends_with_concrete_zero_share_example_using_real_tickers():
    seen = []

    def fn(system, messages, reasoning):
        seen.append(messages[0]["content"])
        return "{}"
    _run(fn, days=1)
    last = seen[0].splitlines()[-1]
    ex = json.loads(last.split("like ")[1].split(", giving")[0])
    tick = sorted(ex)
    assert len(tick) == 2 and all(v == 0 for v in ex.values())
    assert "->" not in last and "ticker" not in last.replace("each ticker you name", "")  # no key-name bait
    market = json.loads(re_search(r"market=(\{.*?\})", seen[0]))
    assert set(tick) <= set(market)
    assert '"name"' not in seen[0]


def re_search(pat, text):
    import re
    return re.search(pat, text).group(1)


def test_long_replies_are_shortened_in_retry_history():
    big = "ramble " * 2000 + '{"ZZZZ": 1}'
    seen = []

    def fn(system, messages, reasoning):
        seen.append([m["content"] for m in messages])
        return big if len(seen) == 1 else "{}"
    _run(fn, days=1)
    kept = seen[1][1]  # the assistant turn replayed on the retry
    assert len(kept) <= 1200 and "ZZZZ" in kept
    from tradingsimbench.agents.llm import _remember
    assert _remember("x" * 5000).startswith("[...truncated...]") and _remember("short") == "short"


def test_multiple_unknown_keys_are_all_reported():
    from tradingsimbench.engine import parse_action
    import numpy as np
    t, err = parse_action({"day": 1, "symbols": 2, "AAAA": 1}, ["AAAA"], np.zeros(1), EnvConfig())
    assert "unknown tickers" in err and "'day'" in err and "'symbols'" in err and "valid tickers: AAAA" in err


def test_structured_output_is_opt_in_and_only_for_plain_variant():
    from tradingsimbench.agents.llm import portfolio_schema
    sch = portfolio_schema(["AAAA", "BBBB"], allow_short=False)
    assert sch["additionalProperties"] is False and sch["properties"]["AAAA"] == {"type": "integer", "minimum": 0}
    assert "minimum" not in portfolio_schema(["AAAA"], True)["properties"]["AAAA"]
    bodies = []

    def tr(url, headers, body):
        bodies.append(body)
        return {"choices": [{"message": {"content": "{}"}}], "usage": {}}
    for structured, variant, expect in ((False, "plain", False), (True, "plain", True),
                                        (True, "reasoning", False), (True, "tools", False)):
        bodies.clear()
        c = OpenAICompatClient("m", "http://x/v1", structured_output=structured, transport=tr)
        simulate(get_case(3), LLMAgent(c, variant), EnvConfig(total_days=1), 0)
        has = "response_format" in bodies[0]
        assert has == expect, (structured, variant)
        if has:
            rf = bodies[0]["response_format"]["json_schema"]
            assert rf["strict"] is True and len(rf["schema"]["properties"]) == 5
    m = {"cfg": {"provider": "openai_compat", "model": "x", "structured_output": True}}
    assert make_client(m["cfg"]).structured_output is True


def test_tool_data_includes_info_channel_history():
    """Decided 2026-11-27: the Python tool gets one info dict per day (EPS/news), so M5's lead-lag is findable."""
    outs = []

    def fn(system, messages, reasoning):
        if len(messages) == 1:
            return json.dumps({"tool": "python", "code": "print(len(info), len(prices), day, sorted(info[-1]))"})
        outs.append(messages[-1]["content"])
        return "{}"
    client = ScriptedClient(fn)
    # day 1 is enough to see the shape; run 3 days on M5 which has eps + news channels
    seen = []

    class Probe(LLMAgent):
        def decide(self, obs, feedback=None):
            seen.append((len(obs.extra_history), obs.day))
            return super().decide(obs, feedback)
    simulate(get_case("M5"), Probe(client, "tools"), EnvConfig(total_days=3), 0)
    assert seen == [(1, 1), (2, 2), (3, 3)]
    assert any("3 3 3 ['eps', 'news']" in o for o in outs)  # day 3: 3 info rows, 3 price rows
    from tradingsimbench.agents.llm import TOOL_TEXT
    assert "info (list of daily dicts" in TOOL_TEXT


def test_format_example_ab_switch_changes_only_the_last_line():
    seen = {}

    def run(flag):
        def fn(system, messages, reasoning):
            seen[flag] = messages[0]["content"]
            return "{}"
        simulate(get_case(3), LLMAgent(ScriptedClient(fn), "plain", format_example=flag), EnvConfig(total_days=1), 0)
    run(True)
    run(False)
    a, b = seen[True].splitlines(), seen[False].splitlines()
    assert a[:-1] == b[:-1] and a[-1] != b[-1]
    assert "like {" in a[-1] and "{" not in b[-1] and "keys are ticker symbols" in b[-1]


def test_tool_reminder_only_in_tool_variants_and_text_matches_team_branches():
    seen = {}
    for v in ("plain", "reasoning", "tools", "both"):
        def fn(system, messages, reasoning, v=v):
            seen[v] = messages[0]["content"]
            return "{}"
        simulate(get_case(3), LLMAgent(ScriptedClient(fn), v), EnvConfig(total_days=1), 0)
    reminder = ('You may first analyse the full history with Python: reply with only {"tool":"python","code":"..."} '
                '(write line breaks in code as \\n) and you will get its output before answering.')
    for v in ("tools", "both"):
        assert reminder in seen[v].splitlines()
        assert seen[v].splitlines()[-2] == reminder  # directly above the final reply instruction
    for v in ("plain", "reasoning"):
        assert "analyse the full history" not in seen[v]
    # everything except the reminder line is identical to the non-tool prompt
    assert [l for l in seen["tools"].splitlines() if l != reminder] == seen["plain"].splitlines()


def test_base_max_tokens_is_1000_and_reasoning_adds_on_top():
    import inspect
    assert inspect.signature(LLMAgent.__init__).parameters["max_tokens"].default == 1000
    plain = LLMAgent(ScriptedClient(lambda s, m, r: "{}"), "plain")
    tools = LLMAgent(ScriptedClient(lambda s, m, r: "{}"), "tools")
    reasoning = LLMAgent(ScriptedClient(lambda s, m, r: "{}"), "reasoning", reasoning_extra_tokens=3000)
    assert plain.max_tokens == 1000 and reasoning.max_tokens == 4000
    assert tools.max_tokens + tools.tools_max_tokens_bonus == 1600


def test_unsupported_config_options_warn_instead_of_silently_doing_nothing():
    import warnings
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        make_client({"provider": "openai_compat", "model": "x", "frobnicate": True, "_comment": "ok"})
    assert w and "frobnicate" in str(w[0].message) and "_comment" not in str(w[0].message)
    with warnings.catch_warnings(record=True) as w:  # options from the local-models branch are supported now
        warnings.simplefilter("always")
        c = make_client({"provider": "openai_compat", "model": "x", "send_seed": True, "reasoning_fallback": False,
                         "temperature_with_reasoning": True})
    assert not w and c.accepts_seed and c.reasoning_fallback is False and c.temperature_with_reasoning is True
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        make_client({"provider": "openai_compat", "model": "x", "token_assumptions": {"plain_out_tokens": 1}})
    assert not w


def test_daily_tool_reminder_is_only_on_tool_variants():
    prompts = {}
    for variant in ("plain", "reasoning", "tools", "both"):
        seen = {}

        def fn(system, messages, reasoning, seen=seen):
            seen["system"] = system
            seen["user"] = messages[0]["content"]
            return "{}"

        _run(fn, variant=variant, days=1)
        prompts[variant] = seen
    reminder = "You may first analyse the full history with Python"
    assert reminder not in prompts["plain"]["user"] and reminder not in prompts["reasoning"]["user"]
    assert prompts["tools"]["user"].count(reminder) == 1
    assert prompts["both"]["user"].count(reminder) == 1
    assert '(write line breaks in code as \\n)' in prompts["tools"]["user"]
    assert "Reply with exactly one JSON object like" in prompts["both"]["user"]
    assert "You may analyse the full history with Python" not in prompts["plain"]["system"]
    assert '{"tool":"python"' in prompts["tools"]["system"] and '{"tool":"python"' in prompts["both"]["system"]


def test_truncation_retry_hint_is_opt_in_and_does_not_change_the_first_prompt():
    from tradingsimbench.agents.llm import LLMAgent

    class Truncating(ScriptedClient):
        def _complete(self, system, messages, *, reasoning, max_tokens, temperature, schema=None):
            out = super()._complete(system, messages, reasoning=reasoning, max_tokens=max_tokens,
                                    temperature=temperature, schema=schema)
            out.truncated = True
            out.finish_reason = "length"
            return out

    def texts_for(hint):
        seen = []

        def fn(system, messages, reasoning):
            seen.append(messages[-1]["content"])
            return ""

        simulate(get_case(3), LLMAgent(Truncating(fn), "plain", truncation_retry_hint=hint),
                 EnvConfig(total_days=1), 0)
        return seen

    hinted = texts_for(True)
    plain = texts_for(False)
    assert "cut off" not in hinted[0] and "cut off" not in plain[0]
    assert "cut off" in hinted[1] and "one compact JSON object" in hinted[1]
    assert "tool" not in hinted[1]
    assert "cut off" not in plain[1]

    seen = []

    def fn(system, messages, reasoning):
        seen.append(messages[-1]["content"])
        return ""

    simulate(get_case(3), LLMAgent(Truncating(fn), "both", truncation_retry_hint=True),
             EnvConfig(total_days=1), 0)
    assert "cut off" not in seen[0]
    assert seen[0].count("You may first analyse the full history with Python") == 1
    assert "one compact JSON object" in seen[1]
    assert '{"tool":"python"' in seen[1]
    assert "must" not in seen[1].split("If you still need Python")[-1]


def test_resumed_run_keeps_full_info_history_for_the_tool():
    """Integration pitfall (nano checkpoint replay x tool `info` history): replayed days must still be recorded."""
    import numpy as np
    from tradingsimbench.agents.base import Agent

    class Probe(Agent):
        def __init__(self):
            self.lens = []

        def decide(self, obs, feedback=None):
            self.lens.append((obs.day, len(obs.extra_history), len(obs.price_history)))
            return {}
    case = get_case("M5")
    env = EnvConfig(total_days=4)
    n = None
    fresh = Probe()
    simulate(get_case("M5"), fresh, env, 0)
    resumed = Probe()
    n = len(get_case("M5").reset(np.random.default_rng(0), 4))
    simulate(case, resumed, env, 0, replay_targets=[np.zeros(n), np.zeros(n)])
    assert fresh.lens == [(1, 1, 1), (2, 2, 2), (3, 3, 3), (4, 4, 4)]
    assert resumed.lens == [(3, 3, 3), (4, 4, 4)]  # days 1-2 replayed without agent calls, history still complete
