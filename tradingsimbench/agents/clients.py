"""Thin provider adapter layer (design_bible 7.5, 7.6).

Two families: OpenAI-compatible (OpenAI, OpenRouter, vLLM, Ollama, llama.cpp server)
and Anthropic. Reasoning knobs are config, not code: `reasoning_on` / `reasoning_off`
are merged verbatim into the request body. stdlib only (urllib).
NOTE: not exercised against live endpoints in the build environment (todo F6).
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Callable


class BudgetExceeded(RuntimeError):
    pass


class QuotaExceeded(BudgetExceeded):
    """Provider refused the call because credits or a spend limit are exhausted. Not retried."""


BUDGET_ENV_VAR = "TSB_MAX_BUDGET_USD"
MARGIN_ENV_VAR = "TSB_BUDGET_MARGIN_USD"
DEFAULT_BUDGET_USD = 50.0

# OpenAI returns these on HTTP 429. Retrying them cannot succeed until the account changes.
BILLING_CODES = {
    "insufficient_quota",
    "credit_balance_exhausted",
    "billing_hard_limit_reached",
    "billing_not_active",
    "account_deactivated",
    "organization_spend_limit_exceeded",
    "project_spend_limit_exceeded",
    "organization_usage_limit_exceeded",
}


class SpendLedger:
    """Hard global cap over every paid client in a grid. `spent` is rebuilt from the
    usage ledger (and, for older result files, from run_usd) so a restart keeps it."""

    def __init__(self, limit: float, spent: float = 0.0, margin: float = 0.0):
        self.limit, self.spent, self.margin = float(limit), float(spent), float(margin)

    @classmethod
    def from_env(cls, spent: float = 0.0) -> SpendLedger:
        raw = os.environ.get(BUDGET_ENV_VAR, "")
        margin_raw = os.environ.get(MARGIN_ENV_VAR, "")
        try:
            limit = float(raw) if raw.strip() else DEFAULT_BUDGET_USD
        except ValueError:
            raise ValueError(f"{BUDGET_ENV_VAR} must be a number, got {raw!r}") from None
        try:
            margin = float(margin_raw) if margin_raw.strip() else 0.0
        except ValueError:
            raise ValueError(f"{MARGIN_ENV_VAR} must be a number, got {margin_raw!r}") from None
        if margin < 0:
            raise ValueError(f"{MARGIN_ENV_VAR} must be >= 0, got {margin}")
        return cls(limit, spent, margin)

    @property
    def remaining(self) -> float:
        return self.limit - self.spent


@dataclass
class Completion:
    text: str
    in_tokens: int = 0  # non-cached input
    out_tokens: int = 0  # includes reasoning tokens as billed; do not add reasoning_tokens again
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    reasoning_tokens: int = 0  # subset of out_tokens, when the provider reports it
    reasoning: str = ""  # thinking text, when the server returns it separately (never scored)
    finish_reason: str = ""  # "length" = the reply was cut off at max_tokens
    truncated: bool = False
    model_reported: str = ""
    refusal: str = ""
    replayed: bool = False


_THINK_RE = None


def strip_think(text: str) -> tuple[str, str]:
    """Split inline <think>...</think> blocks (some servers return them inside content) from the answer.
    An unclosed <think> means the reply was cut off while thinking: everything after it is thinking."""
    global _THINK_RE
    import re
    if _THINK_RE is None:
        _THINK_RE = re.compile(r"<think>(.*?)</think>", re.S)
    thoughts = _THINK_RE.findall(text)
    rest = _THINK_RE.sub("", text)
    if "<think>" in rest:
        rest, _, tail = rest.partition("<think>")
        thoughts.append(tail)
    return rest.strip(), "\n".join(t.strip() for t in thoughts)


@dataclass
class Pricing:
    """USD per million tokens."""
    inp: float = 0.0
    out: float = 0.0
    cache_read: float = 0.0
    cache_write: float = 0.0  # 0 -> 1.25 x inp

    def cost(self, c: Completion) -> float:
        cw = self.cache_write or 1.25 * self.inp
        return (c.in_tokens * self.inp + c.out_tokens * self.out
                + c.cache_read_tokens * self.cache_read + c.cache_write_tokens * cw) / 1e6


Transport = Callable[[str, dict, dict], dict]  # (url, headers, body) -> parsed json


def _error_payload(raw: bytes) -> dict:
    try:
        body = json.loads(raw.decode("utf-8", errors="replace") or "{}")
    except json.JSONDecodeError:
        return {}
    err = body.get("error") if isinstance(body, dict) else None
    return err if isinstance(err, dict) else {}


def _is_billing_failure(status: int, err: dict) -> bool:
    code = str(err.get("code") or "").lower()
    kind = str(err.get("type") or "").lower()
    message = str(err.get("message") or "").lower()
    if code in BILLING_CODES or kind in BILLING_CODES:
        return True
    # Some responses only put the reason in the message. Do not treat a plain rate limit as billing.
    if "rate limit" in message or code == "rate_limit_exceeded":
        return False
    needles = ("insufficient_quota", "credit_balance_exhausted", "exceeded your current quota",
               "billing", "credit balance", "spend limit")
    return any(n in code or n in kind or n in message for n in needles)


def http_post(url: str, headers: dict, body: dict, timeout: float = 600.0, retries: int = 5) -> dict:
    """POST JSON. Transient rate limits and server errors use bounded exponential backoff.
    Billing, quota, and auth failures are not retried."""
    data = json.dumps(body).encode()
    for attempt in range(retries + 1):
        req = urllib.request.Request(url, data=data, headers={"content-type": "application/json", **headers})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            raw = e.read()
            err = _error_payload(raw)
            if _is_billing_failure(e.code, err):
                code = err.get("code") or err.get("type") or e.code
                raise QuotaExceeded(
                    f"HTTP {e.code} from {url}: {code}. Credits or a provider spend limit are exhausted. "
                    "This was not retried. Add credits or raise the provider limit, then resume the same run."
                ) from e
            if e.code in (401, 403):
                raise RuntimeError(f"HTTP {e.code} from {url}: {raw[:300]!r}") from e
            if e.code in (408, 409, 429, 500, 502, 503, 529) and attempt < retries:
                time.sleep(min(2 ** attempt, 30))
                continue
            raise RuntimeError(f"HTTP {e.code} from {url}: {raw[:500]!r}") from e
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            # RemoteDisconnected is a ConnectionError, not a URLError. Retrying it
            # resends one request that returned no response. Saved days are not repeated.
            if attempt < retries:
                time.sleep(min(2 ** attempt, 30))
                continue
            raise
    raise RuntimeError("unreachable")


class LLMClient:
    """Tracks cost and enforces a hard budget (bible 7.6)."""
    model = "?"

    def __init__(self, pricing: Pricing | None = None, budget_usd: float | None = None,
                 ledger: SpendLedger | None = None):
        self.pricing = pricing or Pricing()
        self.budget_usd = budget_usd
        self.ledger = ledger
        self.spent = 0.0
        self.calls = 0
        self.truncated = 0  # replies cut off at max_tokens (cumulative)
        self.tokens = {"in": 0, "out": 0, "cache_read": 0, "cache_write": 0}
        self.control = None  # optional RunControl; checked before a paid call
        self.on_completion = None  # optional callable(Completion), after a new (non-replayed) call
        self._replay: list[Completion] = []

    accepts_seed = False  # only clients whose _complete takes seed= receive it

    def complete(self, system: str, messages: list[dict], *, reasoning: bool,
                 max_tokens: int, temperature: float | None = None, schema: dict | None = None,
                 seed: int | None = None) -> Completion:
        # Saved responses from the unfinished day are free: the usage ledger already counted them.
        if self._replay:
            saved = self._replay.pop(0)
            saved.replayed = True
            return saved
        if self.control is not None and self.control.stop:
            from ..checkpoint import Interrupted
            raise Interrupted(self.control.completed_day, "stopped before the next model call")
        if self.budget_usd is not None and self.spent >= self.budget_usd:
            raise BudgetExceeded(f"budget ${self.budget_usd:.2f} reached for {self.model}")
        if self.paid and self.ledger is not None and self.ledger.spent + self.ledger.margin >= self.ledger.limit:
            raise BudgetExceeded(
                f"global budget ${self.ledger.limit:.2f} reached "
                f"(spent ${self.ledger.spent:.4f}, safety margin ${self.ledger.margin:.2f}, {BUDGET_ENV_VAR}). "
                "Progress is checkpointed. Raise the cap or add credits, then resume the same command.")
        kw = {"seed": seed} if seed is not None and self.accepts_seed else {}
        c = self._complete(system, messages, reasoning=reasoning, max_tokens=max_tokens,
                           temperature=temperature, schema=schema, **kw)
        if c.finish_reason == "length":
            self.truncated += 1
        cost = self.pricing.cost(c)
        self.calls += 1
        self.spent += cost
        if self.ledger is not None:
            self.ledger.spent += cost
        self.tokens["in"] += c.in_tokens
        self.tokens["out"] += c.out_tokens
        self.tokens["cache_read"] += c.cache_read_tokens
        self.tokens["cache_write"] += c.cache_write_tokens
        if self.on_completion is not None:
            self.on_completion(c)
        return c

    @property
    def paid(self) -> bool:
        return self.pricing.inp > 0 or self.pricing.out > 0

    def _complete(self, system, messages, *, reasoning, max_tokens, temperature, schema=None) -> Completion:
        raise NotImplementedError

    def usage(self) -> dict:
        return {"model": self.model, "calls": self.calls, "usd": round(self.spent, 4),
                "truncated": self.truncated, **self.tokens}


class OpenAICompatClient(LLMClient):
    def __init__(self, model: str, base_url: str = "https://api.openai.com/v1", api_key: str = "",
                 reasoning_on: dict | None = None, reasoning_off: dict | None = None,
                 token_param: str = "max_completion_tokens", structured_output: bool = False,
                 reasoning_fallback: bool = True, temperature_with_reasoning: bool = False,
                 send_seed: bool = False, transport: Transport = http_post, **kw):
        super().__init__(**kw)
        self.model, self.base_url, self.api_key = model, base_url.rstrip("/"), api_key
        self.on, self.off = reasoning_on or {}, reasoning_off or {}
        self.token_param, self.transport = token_param, transport
        self.structured_output = structured_output  # constrain replies to a JSON schema when a schema is passed
        # reasoning_fallback=True (legacy): if content is empty, score the thinking text instead. That can turn a
        # half-finished thought into a trade, so local configs set it False: an empty answer is simply invalid.
        self.reasoning_fallback = reasoning_fallback
        # Local servers accept temperature with thinking on; sending it keeps reasoning runs reproducible.
        self.temperature_with_reasoning = temperature_with_reasoning
        self.accepts_seed = send_seed

    def build_body(self, system, messages, reasoning, max_tokens, temperature, schema=None, seed=None) -> dict:
        body = {"model": self.model, "messages": [{"role": "system", "content": system}, *messages],
                self.token_param: max_tokens}
        if schema is not None and self.structured_output:
            body["response_format"] = {"type": "json_schema",
                                       "json_schema": {"name": "portfolio", "strict": True, "schema": schema}}
        if temperature is not None and (not reasoning or self.temperature_with_reasoning):
            body["temperature"] = temperature
        if seed is not None:
            body["seed"] = seed
        body.update(self.on if reasoning else self.off)
        return body

    def _complete(self, system, messages, *, reasoning, max_tokens, temperature, schema=None, seed=None):
        headers = {"authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        r = self.transport(f"{self.base_url}/chat/completions", headers,
                           self.build_body(system, messages, reasoning, max_tokens, temperature, schema, seed))
        u = r.get("usage", {})
        cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0
        details = u.get("completion_tokens_details") or {}
        reasoning_tokens = int(details.get("reasoning_tokens") or 0)
        choice = r["choices"][0]
        msg = choice.get("message") or {}
        finish = str(choice.get("finish_reason") or "")
        thinking = msg.get("reasoning") or msg.get("reasoning_content") or ""
        content, inline = strip_think(msg.get("content") or "")
        thinking = "\n".join(t for t in (thinking, inline) if t)
        text = content
        # An empty answer is invalid unless the config opts into the legacy fallback (score the thinking text).
        # Never for OpenAI: its reasoning tokens are billed inside completion_tokens and are not text; using them
        # as the portfolio would change the experiment.
        if not text and self.reasoning_fallback and "api.openai.com" not in self.base_url:
            text = thinking
        refusal = msg.get("refusal") or ""
        return Completion(text=text or "",
                          in_tokens=max(u.get("prompt_tokens", 0) - cached, 0),
                          out_tokens=u.get("completion_tokens", 0), cache_read_tokens=cached,
                          reasoning_tokens=reasoning_tokens, reasoning=thinking, finish_reason=finish,
                          truncated=finish == "length", model_reported=str(r.get("model") or ""),
                          refusal=str(refusal) if refusal else "")


class AnthropicClient(LLMClient):
    def __init__(self, model: str, api_key: str = "", base_url: str = "https://api.anthropic.com/v1",
                 reasoning_on: dict | None = None, reasoning_off: dict | None = None,
                 cache_system: bool = True, transport: Transport = http_post, **kw):
        super().__init__(**kw)
        self.model, self.api_key, self.base_url = model, api_key, base_url.rstrip("/")
        self.on = reasoning_on if reasoning_on is not None else {"thinking": {"type": "adaptive"}}
        self.off = reasoning_off or {}
        self.cache_system, self.transport = cache_system, transport

    def build_body(self, system, messages, reasoning, max_tokens, temperature) -> dict:
        sys_block = {"type": "text", "text": system}
        if self.cache_system:
            sys_block["cache_control"] = {"type": "ephemeral"}
        body = {"model": self.model, "max_tokens": max_tokens, "system": [sys_block],
                "messages": messages}
        extra = self.on if reasoning else self.off
        body.update(extra)
        budget = (extra.get("thinking") or {}).get("budget_tokens", 0)
        body["max_tokens"] = max_tokens + budget  # thinking budget counts against max_tokens
        if temperature is not None and not reasoning:  # thinking requires default temperature
            body["temperature"] = temperature
        return body

    def _complete(self, system, messages, *, reasoning, max_tokens, temperature, schema=None):
        headers = {"x-api-key": self.api_key, "anthropic-version": "2023-06-01"}
        r = self.transport(f"{self.base_url}/messages", headers,
                           self.build_body(system, messages, reasoning, max_tokens, temperature))
        text = "".join(b.get("text", "") for b in r.get("content", []) if b.get("type") == "text")
        thinking = "".join(b.get("thinking", "") for b in r.get("content", []) if b.get("type") == "thinking")
        u = r.get("usage", {})
        return Completion(text=text, in_tokens=u.get("input_tokens", 0),
                          out_tokens=u.get("output_tokens", 0),
                          cache_read_tokens=u.get("cache_read_input_tokens", 0) or 0,
                          cache_write_tokens=u.get("cache_creation_input_tokens", 0) or 0,
                          reasoning=thinking,
                          finish_reason="length" if r.get("stop_reason") == "max_tokens" else (r.get("stop_reason") or ""))


class ScriptedClient(LLMClient):
    """Deterministic fake for tests/dev: fn(system, messages, reasoning) -> text."""
    model = "scripted"

    def __init__(self, fn: Callable[[str, list, bool], str], **kw):
        super().__init__(**kw)
        self.fn = fn

    def _complete(self, system, messages, *, reasoning, max_tokens, temperature, schema=None):
        text = self.fn(system, messages, reasoning)
        # crude token proxy so cost/budget logic is testable
        return Completion(text=text, in_tokens=(len(system) + sum(len(m["content"]) for m in messages)) // 4,
                          out_tokens=len(text) // 4)


def load_models(path: str) -> dict:
    with open(path) as f:
        return {k: v for k, v in json.load(f).items() if not k.startswith("_")}


# Keys a model config may carry that this code understands (others starting with "_" are comments).
# Anything else is reported, so an option from another branch is never a silent no-op.
KNOWN_CONFIG_KEYS = {"provider", "model", "base_url", "api_key_env", "price_in", "price_out", "price_cache_read",
                     "price_cache_write", "reasoning_on", "reasoning_off", "token_param", "structured_output",
                     "budget_usd", "variants", "agent", "token_assumptions", "token_assumptions_note",
                     "reasoning_fallback", "temperature_with_reasoning", "send_seed"}


def make_client(cfg: dict, budget_usd: float | None = None, ledger: SpendLedger | None = None) -> LLMClient:
    unknown = sorted(k for k in cfg if k not in KNOWN_CONFIG_KEYS and not k.startswith("_"))
    if unknown:
        import warnings
        warnings.warn(f"model config for {cfg.get('model')!r} has options this code ignores: {unknown}", stacklevel=2)
    key = os.environ.get(cfg.get("api_key_env", ""), "") if cfg.get("api_key_env") else ""
    pricing = Pricing(cfg.get("price_in", 0.0), cfg.get("price_out", 0.0),
                      cfg.get("price_cache_read", 0.0), cfg.get("price_cache_write", 0.0))
    common = dict(pricing=pricing, budget_usd=budget_usd if budget_usd is not None else cfg.get("budget_usd"),
                  ledger=ledger)
    prov = cfg["provider"]
    if prov == "openai_compat":
        return OpenAICompatClient(
            cfg["model"], cfg.get("base_url", "https://api.openai.com/v1"), key,
            reasoning_on=cfg.get("reasoning_on"), reasoning_off=cfg.get("reasoning_off"),
            token_param=cfg.get("token_param", "max_completion_tokens"),
            structured_output=cfg.get("structured_output", False),
            reasoning_fallback=cfg.get("reasoning_fallback", True),
            temperature_with_reasoning=cfg.get("temperature_with_reasoning", False),
            send_seed=cfg.get("send_seed", False), **common)
    if prov == "anthropic":
        return AnthropicClient(
            cfg["model"], key, cfg.get("base_url", "https://api.anthropic.com/v1"),
            reasoning_on=cfg.get("reasoning_on"), reasoning_off=cfg.get("reasoning_off"), **common)
    raise ValueError(f"unknown provider {prov!r}")


def estimate_run_cost(days: int, in_tok: int, out_tok: int, pricing: Pricing,
                      cache_hit_frac: float = 0.0) -> float:
    """Back-of-envelope run cost (design notes sec. 2). cache_hit_frac = share of input served from cache."""
    inp = days * in_tok
    cached = inp * cache_hit_frac
    return ((inp - cached) * pricing.inp + cached * pricing.cache_read + days * out_tok * pricing.out) / 1e6
