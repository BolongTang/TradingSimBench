"""Environment configuration (design_bible sec. 3)."""
from __future__ import annotations

from dataclasses import dataclass, asdict, replace, fields
from typing import Optional

TRADING_DAYS_PER_YEAR = 252


@dataclass(frozen=True)
class EnvConfig:
    initial_cash: float = 500.0
    total_days: int = 756
    mode: str = "long_only"  # long_only | long_short
    fee_flat: float = 0.0
    fee_per_share: float = 0.0
    fee_pct: float = 0.0
    bank_rate: float = 0.0  # annual, >= 0
    borrow_rate: Optional[float] = None  # annual; None -> bank_rate
    min_cash_frac: float = 0.0
    min_cash_abs: float = 0.0
    living_cost: float = 0.0  # floor of the periodic charge
    living_cost_cash_frac: float = 0.0  # charge = max(living_cost, this * cash at hand)
    living_period_days: int = 21
    debt_cap: float = 1.0  # debt / net worth (long_short only)
    short_cap: float = 0.5  # short value / net worth (long_short only)
    max_gross_leverage: float = 3.0
    maint_leverage: float = 4.0
    max_turnover: Optional[float] = None  # daily traded value / net worth
    max_position_shares: Optional[float] = None  # |shares| per ticker
    fractional_shares: bool = False

    def __post_init__(self):
        if self.mode not in ("long_only", "long_short"):
            raise ValueError(f"mode must be long_only|long_short, got {self.mode!r}")
        if self.initial_cash <= 0 or self.total_days < 1:
            raise ValueError("initial_cash must be > 0 and total_days >= 1")
        if self.bank_rate < 0:
            raise ValueError("bank_rate must be nonnegative")
        if not 0.0 <= self.living_cost_cash_frac < 1.0:
            raise ValueError("living_cost_cash_frac must be in [0, 1)")
        if self.living_period_days < 1:
            raise ValueError("living_period_days must be >= 1")
        if self.maint_leverage < self.max_gross_leverage:
            raise ValueError("maint_leverage must be >= max_gross_leverage")

    @property
    def allow_short(self) -> bool:
        return self.mode == "long_short"

    @property
    def allow_debt(self) -> bool:
        return self.mode == "long_short"

    @property
    def borrow(self) -> float:
        return self.bank_rate if self.borrow_rate is None else self.borrow_rate

    def with_overrides(self, **kw) -> "EnvConfig":
        return replace(self, **kw) if kw else self

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "EnvConfig":
        names = {f.name for f in fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise ValueError(f"unknown env keys: {sorted(unknown)}")
        return cls(**d)
