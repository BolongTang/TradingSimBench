"""Pre-flight cost planner (design_bible sec. 11). Prompt size is measured on a real
prompt; output/reasoning/tool token counts are ASSUMPTIONS (override in the spec under
"token_assumptions") and the real ledger in the runner is the actual guard."""
from __future__ import annotations

import numpy as np

from .agents.base import Agent
from .agents.llm import build_system, build_user, VARIANTS
from .agents.clients import Pricing
from .engine import simulate
from .markets import get_case
from .runner import resolve_envs, stages_of

DEFAULTS = {"chars_per_token": 3.0, "reasoning_tokens": 800, "tool_calls_per_day": 1.5,
            "tool_round_out_tokens": 200, "retry_overhead": 1.03, "window": 20,
            "plain_out_tokens": None}  # None -> 12 + 8 per instrument (JSON-only reply)


def assumptions_for(spec: dict, cfg: dict) -> dict:
    """Token assumptions for one model: defaults < spec["token_assumptions"] < model config "token_assumptions".
    A model that writes prose before its JSON (Opus 5.5 'plain') sets plain_out_tokens from a measured run."""
    return {**DEFAULTS, **spec.get("token_assumptions", {}), **cfg.get("token_assumptions", {})}


class _Probe(Agent):
    def __init__(self, day, window):
        self.day, self.window, self.sizes = day, window, None

    def reset(self, *, env, symbols, disclosure=""):
        self.system = build_system(env, disclosure, True, 3, symbols)

    def decide(self, obs, feedback=None):
        if obs.day == self.day:
            self.sizes = (len(self.system), len(build_user(obs, self.window)), len(obs.symbols))
        return {}


def prompt_chars(case_key, env, window=20, day=25):
    probe = _Probe(day, window)
    simulate(get_case(case_key), probe, env.with_overrides(total_days=day), 0)
    return probe.sizes  # (system chars, user chars, n instruments)


def per_call(variant, sys_c, user_c, n, a, pricing: Pricing):
    reasoning, tools = VARIANTS[variant]
    base_in = (sys_c + user_c) / a["chars_per_token"]
    out = a["plain_out_tokens"] if a.get("plain_out_tokens") else 12 + 8 * n
    k = a["tool_calls_per_day"] if tools else 0.0
    in_tok = base_in * (1 + k * 1.15)
    out_tok = out + (a["reasoning_tokens"] if reasoning else 0) + k * a["tool_round_out_tokens"]
    return in_tok, out_tok, (in_tok * pricing.inp + out_tok * pricing.out) / 1e6


def plan(spec: dict, models: dict, limit: float):
    rows, per_model, total_calls = [], {}, {}
    for i, st in enumerate(stages_of(spec)):
        envs = resolve_envs(st["envs"], st.get("total_days"))
        seeds = st["seeds"]
        for agent in st["agents"]:
            if not agent.startswith("llm:"):
                continue
            model, _, variant = agent[4:].rpartition(":")
            cfg = models[model]
            if cfg.get("variants") is not None and variant not in cfg["variants"]:
                continue
            a = assumptions_for(spec, cfg)
            pr = Pricing(cfg.get("price_in", 0), cfg.get("price_out", 0))
            runs, usd, calls = 0, 0.0, 0
            for env in envs.values():
                for case_key in st["cases"]:
                    sys_c, user_c, n = prompt_chars(case_key, env, a["window"])
                    _, _, c = per_call(variant, sys_c, user_c, n, a, pr)
                    r = len(seeds)
                    runs += r
                    calls += r * env.total_days
                    usd += r * env.total_days * c * a["retry_overhead"]
            rows.append((i, model, variant, runs, next(iter(envs.values())).total_days, calls, usd))
            per_model[model] = per_model.get(model, 0.0) + usd
            total_calls[model] = total_calls.get(model, 0) + calls
    return rows, per_model, total_calls


def render(rows, per_model, total_calls, models, limit) -> str:
    lines = ["| stage | model | variant | runs | days | API calls | est. USD |", "|---|---|---|---|---|---|---|"]
    for i, m, v, runs, days, calls, usd in rows:
        lines.append(f"| {i} | {m} | {v} | {runs} | {days} | {calls:,} | {usd:.2f} |")
    lines += ["", "| model | calls | est. USD | per-model cap |", "|---|---|---|---|"]
    over = []
    for m, usd in per_model.items():
        cap = models[m].get("budget_usd")
        flag = ""
        if cap is not None and usd > cap:
            flag = "  **OVER CAP**"
            over.append(m)
        lines.append(f"| {m} | {total_calls[m]:,} | {usd:.2f} | {cap if cap is not None else '-'}{flag} |")
    total = sum(per_model.values())
    lines += ["", f"Estimated paid total: ${total:.2f}  (hard cap ${limit:.2f}; headroom ${limit - total:.2f})"]
    if over:
        lines.append("WARNING: estimate exceeds the per-model cap for: " + ", ".join(over)
                     + ". The ledger would stop those runs as incomplete; shrink the plan or raise the cap.")
    return "\n".join(lines)
