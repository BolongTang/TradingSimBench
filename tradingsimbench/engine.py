"""Accounting, validation and the simulation loop (design_bible sec. 2, 4, 5)."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from .checkpoint import CheckpointMismatch, Interrupted
from .config import EnvConfig, TRADING_DAYS_PER_YEAR
from .markets.base import MarketCase, StepContext

EPS = 1e-9
MAX_SHARES = 1e12


# --------------------------------------------------------------------------
# Observation handed to agents
# --------------------------------------------------------------------------
@dataclass
class Observation:
    day: int  # 1-indexed
    total_days: int
    symbols: list[str]  # alphabetical, opaque
    prices: np.ndarray  # aligned with symbols
    shares: np.ndarray
    cash: float
    net_worth: float
    stock_value: float
    price_history: np.ndarray  # (day, n) including today
    nw_history: np.ndarray  # length day, net worth at each decision point
    last_cashflows: dict  # symbol -> cash received/paid yesterday (nonzero only)
    extra: dict  # case observation channels today (usually empty)
    extra_history: list  # one `extra` dict per day up to and including today (decided 2026-11-27)
    env: EnvConfig
    check: Callable[[dict], Optional[str]]  # dry-run validator (baselines use it)

    def status(self) -> dict:
        return {
            "day": self.day, "total_days": self.total_days,
            "net_worth": round(self.net_worth, 2), "stock_value": round(self.stock_value, 2),
            "cash": round(self.cash, 2),
            "portfolio": {s: _num(x) for s, x in zip(self.symbols, self.shares)},
        }

    def market(self) -> dict:
        return {s: _round_price(p) for s, p in zip(self.symbols, self.prices)}


def _num(x: float):
    return int(x) if float(x).is_integer() else round(float(x), 6)


def _round_price(p: float) -> float:
    return float(f"{p:.6g}")


# --------------------------------------------------------------------------
# Env + case overrides
# --------------------------------------------------------------------------
_MAX_KEYS = {"min_cash_frac", "min_cash_abs", "bank_rate", "fee_flat", "fee_per_share", "fee_pct", "living_cost",
             "living_cost_cash_frac"}
_MIN_KEYS = {"short_cap", "debt_cap", "max_turnover", "max_gross_leverage", "max_position_shares"}


def apply_case_overrides(env: EnvConfig, overrides: dict) -> EnvConfig:
    """Overrides never loosen a rule the user already made stricter (bible sec. 3)."""
    out = {}
    for k, v in overrides.items():
        cur = getattr(env, k)
        if k in _MAX_KEYS:
            out[k] = max(cur, v)
        elif k in _MIN_KEYS:
            out[k] = v if cur is None else (cur if v is None else min(cur, v))
        else:
            out[k] = v
    return env.with_overrides(**out) if out else env


# --------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------
def parse_action(raw, symbols: list[str], current: np.ndarray, env: EnvConfig):
    """dict {ticker: shares} -> (target array in `symbols` order, error)."""
    # The status JSON the model is shown has a "portfolio" key, so models often echo it as a wrapper.
    # Unwrapping exactly {"portfolio": {...}} is lossless and applied to every agent (bible 4.1).
    if isinstance(raw, dict) and set(raw) == {"portfolio"} and isinstance(raw["portfolio"], dict):
        raw = raw["portfolio"]
    if not isinstance(raw, dict):
        return None, "output must be one JSON object like {\"name\": shares, ...} using the listed tickers as names"
    idx = {s: i for i, s in enumerate(symbols)}
    target = current.astype(float).copy()
    bad = [k for k in raw if k not in idx]
    if bad:
        what = f"unknown ticker {bad[0]!r}" if len(bad) == 1 else f"unknown tickers {bad[:5]!r}"
        return None, f"{what}; valid tickers: {', '.join(symbols)}"
    for k, v in raw.items():
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return None, f"shares for {k} must be a number"
        v = float(v)
        if not math.isfinite(v) or abs(v) > MAX_SHARES:
            return None, f"shares for {k} must be finite"
        if not env.fractional_shares and abs(v - round(v)) > EPS:
            return None, f"shares for {k} must be a whole number"
        target[idx[k]] = round(v) if not env.fractional_shares else v
    return target, None


def living_charge_due(env: EnvConfig, cash: float) -> float:
    """Periodic cost of living: max(floor, fraction of cash at hand). Idle cash is taxed, so holding
    cash is not a free way to survive; positions are not taxed."""
    return max(env.living_cost, env.living_cost_cash_frac * max(cash, 0.0))


def trade_cost(env: EnvConfig, trades: np.ndarray, xp: np.ndarray) -> float:
    nz = trades != 0
    return float(np.sum(nz * env.fee_flat + env.fee_per_share * np.abs(trades)
                        + env.fee_pct * np.abs(trades * xp)))


def evaluate_target(env: EnvConfig, cash: float, shares: np.ndarray, target: np.ndarray,
                    prices: np.ndarray, xp: np.ndarray) -> Optional[str]:
    """Return an error string if the post-trade state breaks a rule, else None.
    Holding the current portfolio is always valid."""
    trades = target - shares
    if not np.any(np.abs(trades) > EPS):
        return None
    fees = trade_cost(env, trades, xp)
    new_cash = cash - float(trades @ xp) - fees
    values = target * prices
    nw_after = new_cash + float(values.sum())
    nw_before = cash + float(shares @ prices)

    if env.max_position_shares is not None and np.any(np.abs(target) > env.max_position_shares + EPS):
        return f"a position would exceed the limit of {env.max_position_shares:g} shares per ticker"
    if not env.allow_short and np.any(target < -EPS):
        return "short positions are not allowed (shares must be >= 0)"
    if not env.allow_debt:
        if new_cash < -EPS:
            return f"insufficient cash: this would leave cash at {new_cash:.2f}"
    else:
        debt = max(-new_cash, 0.0)
        if debt > env.debt_cap * max(nw_after, 0.0) + EPS:
            return f"debt {debt:.2f} would exceed the cap of {env.debt_cap:g} x net worth"
    if env.allow_short:
        short_value = float(np.sum(np.where(target < 0, -target * np.abs(prices), 0.0)))
        if short_value > env.short_cap * max(nw_after, 0.0) + EPS:
            return f"short value {short_value:.2f} would exceed {env.short_cap:g} x net worth"
    gross = float(np.abs(values).sum())
    if gross > EPS and nw_after <= 0:
        return "net worth would not be positive"
    if gross > env.max_gross_leverage * max(nw_after, 0.0) + EPS:
        return f"gross exposure {gross:.2f} would exceed {env.max_gross_leverage:g} x net worth"
    min_cash = max(env.min_cash_frac * max(nw_after, 0.0), env.min_cash_abs)
    if min_cash > 0 and new_cash < min_cash - EPS:
        return f"cash would be {new_cash:.2f}, below the required minimum {min_cash:.2f}"
    if env.max_turnover is not None:
        traded = float(np.abs(trades * xp).sum())
        if traded > env.max_turnover * max(nw_before, 0.0) + EPS:
            return f"traded value {traded:.2f} exceeds the daily turnover cap {env.max_turnover:g} x net worth"
    return None


# --------------------------------------------------------------------------
# Results
# --------------------------------------------------------------------------
def max_drawdown(nw: np.ndarray) -> float:
    if len(nw) == 0:
        return 0.0
    peak = np.maximum.accumulate(nw)
    with np.errstate(divide="ignore", invalid="ignore"):
        dd = np.where(peak > 0, (peak - nw) / peak, 0.0)
    return float(dd.max())


@dataclass
class RunResult:
    final_net_worth: float
    score: float  # max(final, 0), bible 5.2
    ruined: bool
    days_played: int  # on ruin this is the day of ruin, not the planned horizon (todo D4)
    nw_history: np.ndarray
    fees_paid: float = 0.0
    n_trade_days: int = 0
    n_invalid_retries: int = 0
    n_invalid_fallbacks: int = 0
    margin_calls: int = 0
    max_drawdown: float = 0.0
    ruin_day: int | None = None
    env: dict = field(default_factory=dict)
    case_meta: dict = field(default_factory=dict)

    def to_dict(self, include_history: bool = True) -> dict:
        d = {k: v for k, v in self.__dict__.items() if k != "nw_history"}
        if include_history:
            d["nw_history"] = [round(float(x), 4) for x in self.nw_history]
        return d


# --------------------------------------------------------------------------
# Main loop
# --------------------------------------------------------------------------
def _restore_agent(agent, saved: dict) -> None:
    """Put counters back after reset(). Message history is rebuilt every day, so it is not stored."""
    for name in ("tool_calls_total", "n_truncated", "n_empty", "reasoning_tokens_total"):
        if saved and hasattr(agent, name) and name in saved:
            setattr(agent, name, saved[name])


def _verify_replay(saved: dict, *, cash, shares, symbols, trade_days, fees_paid, margin_calls) -> None:
    if list(saved.get("symbols") or []) != list(symbols):
        raise CheckpointMismatch("replayed symbols do not match the checkpoint; refusing to continue")
    if not np.allclose(shares, np.asarray(saved["shares"], dtype=float), atol=1e-6, rtol=0):
        raise CheckpointMismatch("replayed holdings do not match the checkpoint; refusing to continue")
    if abs(float(cash) - float(saved["cash"])) > 1e-4:
        raise CheckpointMismatch(
            f"replayed cash {cash:.6f} != checkpoint cash {saved['cash']}; refusing to continue")
    if int(trade_days) != int(saved["n_trade_days"]) or int(margin_calls) != int(saved["margin_calls"]):
        raise CheckpointMismatch("replayed trade or margin counts do not match the checkpoint")
    if abs(float(fees_paid) - float(saved["fees_paid"])) > 1e-4:
        raise CheckpointMismatch("replayed fees do not match the checkpoint")


def simulate(case: MarketCase, agent, env: EnvConfig, seed: int, *, max_retries: int = 2,
             replay_targets=None, on_day_complete=None, stop_control=None, stop_before_day=None,
             agent_restore=None, verify_state=None, day_box=None) -> RunResult:
    """Run one simulation.

    `replay_targets` is the post-trade holdings (case order) of days that already completed.
    Those days are re-applied with no agent calls. `verify_state` is checked against the
    portfolio at the end of that prefix; a mismatch stops the run instead of calling the model.
    """
    env = apply_case_overrides(env, case.env_overrides)
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    prices = case.reset(rng, env.total_days)
    n = case.n
    symbols = case.symbols
    order = np.argsort(symbols)  # presentation order: alphabetical (bible P6)
    sorted_symbols = [symbols[i] for i in order]

    agent.reset(env=env, symbols=sorted_symbols, disclosure=case.disclosure())
    _restore_agent(agent, agent_restore or {})
    replay = [np.asarray(t, dtype=float) for t in (replay_targets or [])]

    cash = float(env.initial_cash)
    shares = np.zeros(n)
    price_hist = [prices.copy()]
    nw_hist = [cash]
    extra_hist: list = []  # case information channels (EPS, news) by day, for the Python tool
    last_cf: dict = {}
    fees_paid = 0.0
    trade_days = invalid_retries = invalid_fallbacks = margin_calls = 0
    ruined = False
    days_played = 0
    all_targets = [t.copy() for t in replay]

    for day in range(1, env.total_days + 1):
        if stop_before_day is not None and day >= stop_before_day:
            raise Interrupted(day - 1, f"stopped before day {day}")
        if stop_control is not None and stop_control.stop:
            raise Interrupted(day - 1, f"stopped before day {day}")
        if day_box is not None:
            day_box["day"] = day
        replaying = day <= len(replay)
        nw = cash + float(shares @ prices)
        extra = case.observe()
        extra_hist.append(extra)  # kept on replayed days too: a resumed tool run must see the full info history

        if replaying:
            target = replay[day - 1]
            if target.shape != shares.shape:
                raise CheckpointMismatch(
                    f"checkpoint holdings for day {day} have length {target.shape[0]}, market has {shares.shape[0]}")
        else:
            def check(target_dict, _cash=cash, _shares=shares, _prices=prices):
                t, err = parse_action(target_dict, symbols, _shares, env)
                if err:
                    return err
                xp = case.execution_prices(_prices, t - _shares)
                return evaluate_target(env, _cash, _shares, t, _prices, xp)

            # `check` takes a dict keyed by ticker; parse_action indexes by case order,
            # which is fine because it looks tickers up by name.
            obs = Observation(
                day=day, total_days=env.total_days, symbols=sorted_symbols,
                prices=prices[order].copy(), shares=shares[order].copy(), cash=cash,
                net_worth=nw, stock_value=nw - cash,
                price_history=np.array(price_hist)[:, order], nw_history=np.array(nw_hist),
                last_cashflows=last_cf, extra=extra, extra_history=list(extra_hist), env=env, check=check)

            feedback = None
            target = shares
            accepted = False
            for _ in range(max_retries + 1):
                raw = agent.decide(obs, feedback)
                t, err = parse_action(raw, symbols, shares, env)
                if err is None:
                    xp = case.execution_prices(prices, t - shares)
                    err = evaluate_target(env, cash, shares, t, prices, xp)
                if err is None:
                    target, accepted = t, True
                    break
                feedback = err
                invalid_retries += 1
            if not accepted:
                invalid_fallbacks += 1  # hold previous portfolio (bible 4.3)
            all_targets.append(np.asarray(target, dtype=float).copy())

        trades = target - shares
        if np.any(np.abs(trades) > EPS):
            xp = case.execution_prices(prices, trades)
            fee = trade_cost(env, trades, xp)
            cash -= float(trades @ xp) + fee
            fees_paid += fee
            trade_days += 1
            shares = target.copy()

        ctx = StepContext(day=day, total_days=env.total_days, holdings=shares.copy(),
                          trades=trades.copy(), cash=cash, prices=prices.copy())
        res = case.advance(prices, ctx, rng)
        prices = np.asarray(res.prices, dtype=float)
        if not np.all(np.isfinite(prices)):
            raise FloatingPointError(f"case {case.slug} produced non-finite prices on day {day}")
        last_cf = {}
        if res.cashflows is not None:
            flow = shares * res.cashflows
            cash += float(flow.sum())
            last_cf = {symbols[i]: round(float(flow[i]), 4) for i in range(n) if abs(flow[i]) > 1e-12}

        rate = env.bank_rate if cash >= 0 else env.borrow
        cash *= 1.0 + rate / TRADING_DAYS_PER_YEAR
        if (env.living_cost or env.living_cost_cash_frac) and day % env.living_period_days == 0:
            cash -= living_charge_due(env, cash)

        # ---- risk checks (bible sec. 5) ----
        nw = cash + float(shares @ prices)
        gross = float(np.abs(shares * prices).sum())
        breach = (
            (cash < -EPS and not env.allow_debt)
            or nw <= 0
            or (gross > EPS and gross > env.maint_leverage * nw)
        )
        if breach and gross > EPS:
            fee = trade_cost(env, -shares, prices)
            cash += float(shares @ prices) - fee
            fees_paid += fee
            shares = np.zeros(n)
            margin_calls += 1
            nw = cash
        days_played = day
        price_hist.append(prices.copy())
        nw_hist.append(nw)
        if replaying and day == len(replay) and verify_state is not None:
            _verify_replay(verify_state, cash=cash, shares=shares, symbols=symbols,
                           trade_days=trade_days, fees_paid=fees_paid, margin_calls=margin_calls)
            # Invalid-answer counts are not a function of the saved targets, so replay cannot recompute them.
            invalid_retries = int(verify_state.get("n_invalid_retries", 0))
            invalid_fallbacks = int(verify_state.get("n_invalid_fallbacks", 0))
        if nw <= 0:
            ruined = True
        if not replaying and on_day_complete is not None:
            on_day_complete({
                "completed_day": day,
                "finished": ruined or day == env.total_days,
                "ruined": ruined,
                "cash": float(cash),
                "shares": [float(x) for x in shares],
                "symbols": list(symbols),
                "targets": [[float(x) for x in t] for t in all_targets],
                "n_trade_days": int(trade_days),
                "n_invalid_retries": int(invalid_retries),
                "n_invalid_fallbacks": int(invalid_fallbacks),
                "margin_calls": int(margin_calls),
                "fees_paid": float(fees_paid),
                "days_played": int(day),
            })
        if stop_control is not None:
            stop_control.completed_day = day
        if ruined:
            break

    final = nw_hist[-1]
    nwa = np.array(nw_hist)
    return RunResult(
        final_net_worth=float(final), score=float(max(final, 0.0)), ruined=ruined,
        days_played=days_played, nw_history=nwa, fees_paid=float(fees_paid),
        n_trade_days=trade_days, n_invalid_retries=invalid_retries,
        n_invalid_fallbacks=invalid_fallbacks, margin_calls=margin_calls,
        max_drawdown=max_drawdown(nwa), ruin_day=days_played if ruined else None,
        env=env.to_dict(), case_meta=case.meta())
