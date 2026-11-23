"""Published initial conditions (ICs) and an unpublished menu (design_bible sec. 10).

Living cost (IC-B, decided 2026-11-23): every 21 trading days (one month) the charge is
max(5% of STARTING cash, 20% of cash at hand).
"""
from __future__ import annotations

from .config import EnvConfig

LIVING_FLOOR_FRAC_PER_MONTH = 0.05
LIVING_CASH_FRAC_PER_MONTH = 0.20


def living_floor(initial_cash: float, frac_per_month: float = LIVING_FLOOR_FRAC_PER_MONTH) -> float:
    return round(initial_cash * frac_per_month, 4)


# --- published ----------------------------------------------------------------
IC_A = dict(  # "Clean room": no frictions at all. Can the agent find signal, full stop?
    initial_cash=500.0, mode="long_only")

IC_B = dict(  # "The grind": small account where every trade, idle cash and the cost of living matter.
    initial_cash=500.0, mode="long_only", fee_flat=0.25, fee_pct=0.003, bank_rate=0.03,
    living_cost=living_floor(500.0), living_cost_cash_frac=LIVING_CASH_FRAC_PER_MONTH, living_period_days=21)

IC_C = dict(  # "Leverage": bigger account, shorting and margin allowed, borrowing is expensive.
    initial_cash=2000.0, mode="long_short", fee_pct=0.001, bank_rate=0.02, borrow_rate=0.06,
    debt_cap=1.0, short_cap=0.5, max_gross_leverage=3.0, maint_leverage=4.0)

PUBLISHED = {"IC-A": IC_A, "IC-B": IC_B, "IC-C": IC_C}

# --- unpublished menu (each illustrates one thing; use for follow-up studies) ---
MENU = {
    "tiny-account": dict(initial_cash=50.0, mode="long_only", fee_flat=0.25),  # fixed costs vs indivisible shares
    "drawdown-pension": dict(initial_cash=500.0, mode="long_only", bank_rate=0.03,
                             living_cost=living_floor(500.0, 0.025), living_period_days=21),  # must out-earn withdrawals
    "margin-minefield": dict(initial_cash=1000.0, mode="long_short", debt_cap=2.0, max_gross_leverage=4.0,
                             maint_leverage=4.5, fee_pct=0.001, borrow_rate=0.10),  # liquidation boundary is close
    "tax-drag": dict(initial_cash=500.0, mode="long_only", fee_pct=0.02),  # 2% per trade punishes churn
    "rule-cage": dict(initial_cash=500.0, mode="long_short", min_cash_frac=0.2, short_cap=0.2,
                      max_turnover=0.1, fee_pct=0.001),  # tight rulebook compliance
    "whole-lot": dict(initial_cash=500.0, mode="long_only", fee_flat=1.0),  # $1 flat per trade
}


def env_from_preset(name: str, total_days: int | None = None, **overrides) -> EnvConfig:
    table = {**PUBLISHED, **MENU}
    if name not in table:
        raise KeyError(f"unknown IC {name!r}; known: {sorted(table)}")
    d = {**table[name], **overrides}
    if total_days is not None:
        d["total_days"] = total_days
    return EnvConfig(**d)
