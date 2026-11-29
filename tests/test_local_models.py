"""Local (Ollama) model handling: thinking kept apart from the answer, cut-off replies counted,
seed/temperature sent for reproducibility, shipped local configs valid. No network."""
import json

from tradingsimbench import EnvConfig, simulate
from tradingsimbench.agents import make_agent
from tradingsimbench.agents.clients import OpenAICompatClient, load_models, strip_think
from tradingsimbench.agents.llm import extract_json_objects
from tradingsimbench.markets import get_case


def _resp(content="", reasoning=None, finish="stop"):
    msg = {"content": content}
    if reasoning is not None:
        msg["reasoning"] = reasoning
    return {"choices": [{"message": msg, "finish_reason": finish}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 5}}


def test_thinking_is_never_scored_when_fallback_is_off():
    c = OpenAICompatClient("m", "http://localhost:11434/v1", reasoning_fallback=False,
                           transport=lambda u, h, b: _resp("", 'maybe {"AAAA": 2}?', "length"))
    out = c.complete("s", [{"role": "user", "content": "x"}], reasoning=True, max_tokens=10)
    assert out.text == "" and extract_json_objects(out.text) == []
    assert "AAAA" in out.reasoning and out.finish_reason == "length"
    assert c.usage()["truncated"] == 1


def test_inline_think_tags_are_split_from_the_answer():
    assert strip_think('<think>try {"A": 9}</think>\n{"A": 1}') == ('{"A": 1}', 'try {"A": 9}')
    assert strip_think('{"A": 1}') == ('{"A": 1}', "")
    # cut off while still thinking: nothing after <think> counts as the answer
    assert strip_think('<think>half {"A": 9}') == ("", 'half {"A": 9}')
    c = OpenAICompatClient("m", "http://localhost:11434/v1", reasoning_fallback=False,
                           transport=lambda u, h, b: _resp('<think>hmm {"A": 9}</think>{"A": 1}'))
    out = c.complete("s", [{"role": "user", "content": "x"}], reasoning=True, max_tokens=10)
    assert extract_json_objects(out.text) == [{"A": 1}] and "hmm" in out.reasoning


def test_seed_and_temperature_sent_for_local_reasoning():
    sent = {}

    def tr(url, headers, body):
        sent.update(body)
        return _resp('{"A": 1}')
    c = OpenAICompatClient("m", "http://localhost:11434/v1", reasoning_on={"reasoning_effort": "medium"},
                           reasoning_off={"reasoning_effort": "none"}, temperature_with_reasoning=True,
                           send_seed=True, transport=tr)
    c.complete("s", [{"role": "user", "content": "x"}], reasoning=True, max_tokens=10, temperature=0.6, seed=3)
    assert sent["temperature"] == 0.6 and sent["seed"] == 3 and sent["reasoning_effort"] == "medium"
    c.complete("s", [{"role": "user", "content": "x"}], reasoning=False, max_tokens=10, temperature=0.6, seed=3)
    assert sent["reasoning_effort"] == "none"
    # API clients keep the old behaviour: no seed unless configured, no temperature with reasoning
    sent.clear()
    api = OpenAICompatClient("m", "https://api.example/v1", transport=tr)
    api.complete("s", [{"role": "user", "content": "x"}], reasoning=True, max_tokens=10, temperature=0.0, seed=3)
    assert "seed" not in sent and "temperature" not in sent


def test_run_seed_reaches_the_server_and_truncation_is_per_run():
    seeds, n = [], [0]

    def tr(url, headers, body):
        seeds.append(body.get("seed"))
        n[0] += 1
        return _resp("", "thinking forever", "length")  # always cut off: every day falls back to hold
    models = {"loc": {"provider": "openai_compat", "model": "x", "base_url": "http://localhost:11434/v1",
                      "send_seed": True, "reasoning_fallback": False}}
    clients = {}
    agent = make_agent("llm:loc:reasoning", models, clients, seed=7)
    clients["loc"].transport = tr
    env = EnvConfig(total_days=3)
    res = simulate(get_case("M1"), agent, env, 7, max_retries=1)
    assert set(seeds) == {7}
    assert agent.usage()["truncated_replies"] == n[0] and res.n_invalid_fallbacks == 3


def test_shipped_local_small_config_is_valid():
    m = load_models("configs/models_local_small.json")
    assert set(m) == {"qwen35", "gemma4", "gemma4_26b", "gemma4_26b_7k", "qwen", "deepseek"}
    for name, cfg in m.items():
        assert cfg["reasoning_fallback"] is False and cfg["send_seed"] is True
        make_agent("llm:%s:plain" % name, m, {})  # constructs client; no network
    for name in ("qwen35", "gemma4", "gemma4_26b", "gemma4_26b_7k"):  # hybrid models: same weights, thinking switched by the request
        assert m[name]["reasoning_off"] == {"reasoning_effort": "none"}
        assert "variants" not in m[name]  # all four variants


def test_local_specs_reference_known_agents():
    m = load_models("configs/models_local_small.json")
    for path in ("configs/local_5day.json", "configs/local_day.json", "configs/smoke_local_small.json",
                 "configs/smoke_gemma26.json", "configs/cloud_gemma26.json", "configs/cloud_gemma26_7k.json", "configs/smoke_tools_v04.json"):
        spec = json.load(open(path))
        stages = spec.get("stages") or [spec]
        for st in stages:
            for a in st["agents"]:
                if a.startswith("llm:"):
                    make_agent(a, m, {})
