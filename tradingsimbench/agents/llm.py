"""LLM trading agent: prompts, JSON parsing, re-prompting, optional python tool
(design_bible sec. 7). Context is rebuilt from structured data every day (P2)."""
from __future__ import annotations

import json
from typing import Optional

import numpy as np

from .base import Agent
from .clients import LLMClient
from .sandbox import run_python

VARIANTS = {"plain": (False, False), "reasoning": (True, False),
            "tools": (False, True), "both": (True, True)}  # (reasoning, tools)


def _j(x) -> str:
    return json.dumps(x, separators=(",", ":"))


def describe_rules(env) -> str:
    r = []
    if env.allow_short or env.allow_debt:
        r.append(f"Short selling allowed up to {env.short_cap:g}x net worth in short value; borrowing "
                 f"(negative cash) allowed up to {env.debt_cap:g}x net worth; gross exposure at most "
                 f"{env.max_gross_leverage:g}x net worth. Breaching {env.maint_leverage:g}x triggers forced liquidation.")
    else:
        r.append("Long-only: no short selling, no borrowing (cash must stay >= 0).")
    fees = []
    if env.fee_flat:
        fees.append(f"{env.fee_flat:g} per stock traded per day")
    if env.fee_per_share:
        fees.append(f"{env.fee_per_share:g} per share")
    if env.fee_pct:
        fees.append(f"{env.fee_pct * 100:g}% of traded value")
    r.append("Transaction cost: " + (" + ".join(fees) if fees else "none") + ".")
    r.append(f"Cash earns {env.bank_rate * 100:g}%/yr" +
             (f"; debt costs {env.borrow * 100:g}%/yr." if env.allow_debt else "."))
    if env.min_cash_frac or env.min_cash_abs:
        r.append(f"Keep cash >= max({env.min_cash_frac * 100:g}% of net worth, {env.min_cash_abs:g}).")
    if env.living_cost or env.living_cost_cash_frac:
        r.append(f"Every {env.living_period_days} days a living cost is deducted from cash: the larger of "
                 f"{env.living_cost:g} and {env.living_cost_cash_frac * 100:g}% of your cash.")
    if env.max_position_shares is not None:
        r.append(f"Position limit: at most {env.max_position_shares:g} shares per ticker (long or short).")
    if env.max_turnover is not None:
        r.append(f"Daily traded value must be <= {env.max_turnover:g}x net worth.")
    return " ".join(r)


TOOL_TEXT = ('You may analyse the full history with Python: reply with only {{"tool":"python","code":"..."}}. '
             "Variables: day, symbols, prices (list of daily rows, columns follow symbols), networth "
             "(list), info (list of daily dicts of extra information channels such as EPS or news; {{}} when "
             "the market has none), np (numpy). Use print(). At most {n} tool calls per day; then give your final answer.")


def build_system(env, disclosure: str, tools: bool, max_tool_calls: int, symbols=None) -> str:
    s = (f"You are a day trader in an emerging market. Goal: maximize your net worth at the end of day "
         f"{env.total_days}. Each day you receive status, market prices and recent price history as JSON. "
         "Reply with the portfolio you want to hold AFTER trading as ONE JSON object that maps ticker symbols "
         "to whole numbers of shares (omitted tickers stay unchanged; 0 sells everything). Trades execute at "
         "the quoted prices. " + describe_rules(env))
    if symbols:
        s += " Tickers: " + ", ".join(symbols) + "."
    if disclosure:
        s += " " + disclosure
    if tools:
        s += " " + TOOL_TEXT.format(n=max_tool_calls)
    s += " End your reply with the JSON object and nothing after it."
    return s


def build_user(obs, window: int, tools: bool = False, format_example: bool = True) -> str:
    h = obs.price_history
    w = h[-window:]
    n = len(obs.symbols)
    stats = {}
    if len(h) > 1:
        with np.errstate(divide="ignore", invalid="ignore"):
            rets = np.diff(h, axis=0) / np.where(np.abs(h[:-1]) > 1e-12, np.abs(h[:-1]), np.nan)
        for i, s in enumerate(obs.symbols):
            col = rets[:, i]
            col = col[np.isfinite(col)]
            st = {"since_start_pct": round(float((h[-1, i] / h[0, i] - 1) * 100), 1)
                  if abs(h[0, i]) > 1e-12 else None}
            if len(col) >= 2:
                st["mean_daily_pct"] = round(float(col.mean() * 100), 3)
                st["vol_daily_pct"] = round(float(col.std(ddof=1) * 100), 3)
            stats[s] = st
    status = obs.status()
    if obs.last_cashflows:
        status["last_cashflows"] = obs.last_cashflows
    recent = {"days": f"{obs.day - len(w) + 1}..{obs.day}",
              "prices": {s: [float(f"{x:.5g}") for x in w[:, i]] for i, s in enumerate(obs.symbols)}}
    parts = [f"status={_j(status)}", f"market={_j(obs.market())}", f"recent={_j(recent)}", f"stats={_j(stats)}"]
    if obs.extra:
        parts.append(f"info={_j(obs.extra)}")
    # Last line = the instruction small models attend to; the example uses real tickers set to 0 so that
    # copying it is a harmless "hold" and the key names cannot be mistaken for the word "name".
    if tools:
        # Tool variants only (decided 2026-11-27, same text as the haiku5.5 / gpt-5-nano branches): with the tool
        # text only in the system prompt, haiku made 0 tool calls in 150 runs; with this line, 3,927 calls.
        parts.append('You may first analyse the full history with Python: reply with only '
                     '{"tool":"python","code":"..."} (write line breaks in code as \\n) and you will get its '
                     "output before answering.")
    if format_example:
        ex = {s: 0 for s in obs.symbols[:2]}
        parts.append(f"Reply with exactly one JSON object like {_j(ex)}, giving the whole shares you want to hold "
                     "for each ticker you name.")
    else:  # prompt A/B arm: same instruction, no example that could anchor answers
        parts.append("Reply with exactly one JSON object whose keys are ticker symbols and whose values are the "
                     "whole shares you want to hold.")
    return "\n".join(parts)


def extract_json_objects(text: str) -> list[dict]:
    """All top-level balanced {...} blocks in text that parse as JSON objects."""
    out, depth, start, in_str, esc = [], 0, None, False, False
    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"' and depth > 0:
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
            if depth == 0 and start is not None:
                try:
                    obj = json.loads(text[start:i + 1])
                    if isinstance(obj, dict):
                        out.append(obj)
                except json.JSONDecodeError:
                    pass
                start = None
    return out


def portfolio_schema(symbols, allow_short: bool) -> dict:
    """JSON schema of a valid answer: any subset of the tickers, each a whole number of shares."""
    prop = {"type": "integer"} if allow_short else {"type": "integer", "minimum": 0}
    return {"type": "object", "properties": {s: dict(prop) for s in symbols}, "additionalProperties": False}


def _remember(text: str, limit: int = 1200) -> str:
    """What we keep of a reply for the retry context. Long rambling replies (a reasoning model can emit
    thousands of tokens) would otherwise be replayed in full on every retry and overflow small context
    windows; keep the last JSON object if there is one, else the tail."""
    text = text or "(empty)"
    if len(text) <= limit:
        return text
    objs = extract_json_objects(text)
    if objs:
        return json.dumps(objs[-1])[:limit]
    return "[...truncated...] " + text[-limit // 2:]


RETRY_TEXT = ('Your input was invalid: {err}. Please rewrite your output updated portfolio in a json string, '
              'following the format {{"name": shares}}')


def truncation_retry_suffix(tools: bool) -> str:
    """Extra retry sentence for configs that opt in. The shared retry sentence above is unchanged.

    A cut-off medium-reasoning reply has no visible JSON, so the next attempt is asked for one
    compact object. Tool variants may still send a tool call; this does not require one.
    """
    msg = (" The previous reply was cut off before a complete JSON object. "
           "Reply with only one compact JSON object and no other text.")
    if tools:
        msg += (' If you still need Python, that object may be {"tool":"python","code":"..."} '
                "with line breaks written as \\n. Otherwise give the portfolio you want to hold.")
    else:
        msg += " Give the portfolio you want to hold."
    return msg


class LLMAgent(Agent):
    def __init__(self, client: LLMClient, variant: str = "plain", *, window: int = 20,
                 max_tool_calls: int = 3, max_tokens: int = 1000, reasoning_extra_tokens: int = 4000,
                 temperature: Optional[float] = None, transcript=None, label: Optional[str] = None,
                 prompt_log_every: int = 20, format_example: bool = True,
                 truncation_retry_hint: bool = False, seed: Optional[int] = None):
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {sorted(VARIANTS)}")
        self.client, self.variant = client, variant
        self.reasoning, self.tools = VARIANTS[variant]
        self.window, self.max_tool_calls = window, max_tool_calls
        self.max_tokens = max_tokens + (reasoning_extra_tokens if self.reasoning else 0)
        self.tools_max_tokens_bonus = 600 if self.tools else 0
        self.temperature = temperature
        self.transcript = transcript  # callable(dict) or None
        self.format_example = format_example  # False only in the example A/B (configs/models_ab.json)
        self.prompt_log_every = prompt_log_every  # prompts are near-duplicates: log day 1 and every Nth day
        # Only some model configs set this. It changes the retry sentence after a cut-off reply,
        # not the first-attempt prompt shared with the other models.
        self.truncation_retry_hint = truncation_retry_hint
        self.name = label or f"{client.model}:{variant}"
        self._msgs: list[dict] = []
        self._day = -1
        self._calls_today = 0
        self.tool_calls_total = 0
        self.n_truncated = 0
        self.n_empty = 0
        self.reasoning_tokens_total = 0
        self._last_truncated = False
        self.seed = seed  # sent to servers that accept it (config send_seed); the run seed, so runs are repeatable
        self.truncated_total = 0  # replies cut off at max_tokens in the current run

    def reset(self, *, env, symbols, disclosure=""):
        self.system = build_system(env, disclosure, self.tools, self.max_tool_calls, symbols)
        self._msgs, self._day, self._calls_today = [], -1, 0
        self._system_logged = False
        self.schema = portfolio_schema(symbols, env.allow_short)
        self.tool_calls_total = 0
        self.n_truncated = 0
        self.n_empty = 0
        self.reasoning_tokens_total = 0
        self._last_truncated = False
        self.truncated_total = 0

    def _log(self, **kw):
        if self.transcript:
            self.transcript(kw)

    def _ask(self, day: int):
        # Optional constrained decoding (model config "structured_output": true): only for plain answers, because
        # tool-call replies and free reasoning must be able to emit other JSON.
        schema = self.schema if (getattr(self.client, "structured_output", False)
                                 and not self.tools and not self.reasoning) else None
        c = self.client.complete(self.system, self._msgs, reasoning=self.reasoning,
                                 max_tokens=self.max_tokens + self.tools_max_tokens_bonus,
                                 temperature=self.temperature, schema=schema, seed=self.seed)
        self._last_truncated = bool(c.truncated)
        self.n_truncated += int(c.truncated)
        self.truncated_total += int(c.truncated)  # same quantity, under the name the local-model analysis uses
        self.n_empty += int(not (c.text or "").strip())
        self.reasoning_tokens_total += int(c.reasoning_tokens or 0)
        self._msgs.append({"role": "assistant", "content": _remember(c.text)})
        rec = dict(day=day, role="assistant", text=c.text, in_tokens=c.in_tokens, out_tokens=c.out_tokens,
                   reasoning_tokens=c.reasoning_tokens, finish_reason=c.finish_reason, truncated=c.truncated,
                   empty=not (c.text or "").strip(), model_reported=c.model_reported, refusal=c.refusal,
                   replayed=c.replayed)
        if c.reasoning:
            rec["reasoning"] = c.reasoning  # thinking text is stored in transcripts but never scored
        self._log(**rec)
        return c.text

    def decide(self, obs, feedback=None):
        if feedback is None or obs.day != self._day:
            self._msgs = [{"role": "user", "content": build_user(obs, self.window, self.tools, self.format_example)}]
            self._day, self._calls_today = obs.day, 0
            if not self._system_logged:
                self._log(day=obs.day, role="system", text=self.system)
                self._system_logged = True
            if obs.day == 1 or obs.day % self.prompt_log_every == 0:
                self._log(day=obs.day, role="user", text=self._msgs[0]["content"])
        else:
            msg = RETRY_TEXT.format(err=feedback)
            if self.truncation_retry_hint and self._last_truncated:
                msg += truncation_retry_suffix(self.tools)
            self._msgs.append({"role": "user", "content": msg})
            self._log(day=obs.day, role="user", text=msg)

        nudges = 0
        while True:
            text = self._ask(obs.day)
            objs = extract_json_objects(text)
            if not objs:
                return None
            last = objs[-1]
            if self.tools and "tool" in last:
                if last.get("tool") == "python" and self._calls_today < self.max_tool_calls:
                    self._calls_today += 1
                    self.tool_calls_total += 1
                    data = {"day": obs.day, "symbols": obs.symbols,
                            "prices": obs.price_history.tolist(),
                            "networth": obs.nw_history.tolist(),
                            "info": obs.extra_history}
                    out = run_python(str(last.get("code", "")), data)
                    self._msgs.append({"role": "user", "content": f"tool output:\n{out}"})
                    self._log(day=obs.day, role="tool", text=out)
                    continue
                nudges += 1
                if nudges > 2:  # model keeps asking for tools: give up on this attempt
                    return None
                self._msgs.append({"role": "user", "content": "Tool limit reached or unknown tool. "
                                   'Give your final answer now as {"name": shares}.'})
                continue
            return last

    def usage(self):
        # client counters are cumulative across runs; tool_calls is for the current run only
        return {**self.client.usage(), "tool_calls": self.tool_calls_total,
                "truncated": self.n_truncated, "truncated_replies": self.truncated_total,
                "empty_completions": self.n_empty, "reasoning_tokens": self.reasoning_tokens_total}
