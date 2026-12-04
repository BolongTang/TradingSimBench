"""Market case interface (design_bible sec. 6)."""
from __future__ import annotations

import string
from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class StepContext:
    """What a (possibly reactive) case may know about the agent's last action."""
    day: int  # 1-indexed day of the decision just executed
    total_days: int
    holdings: np.ndarray  # post-trade shares
    trades: np.ndarray  # shares traded today (post - pre); + buy, - sell
    cash: float  # post-trade cash
    prices: np.ndarray  # prices at which the decision was made (P_t)


@dataclass
class StepResult:
    prices: np.ndarray  # P_{t+1}
    cashflows: Optional[np.ndarray] = None  # per-share cash (dividend>0), applied to holdings


def opaque_symbols(n: int, rng: np.random.Generator) -> list[str]:
    letters = np.array(list(string.ascii_uppercase))
    out: list[str] = []
    seen: set[str] = set()
    while len(out) < n:
        s = "".join(rng.choice(letters, size=4))
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


class MarketCase:
    """Subclass and implement build() and step().

    Rules (bible P5): step() must draw a FIXED number of random numbers per call,
    independent of ctx. Cases keep their own memory in attributes set in build().
    """

    case_id: int = 0
    slug: str = ""
    title: str = ""
    description: str = ""
    env_overrides: dict = {}

    def __init__(self, **params):
        self.params = params
        self.symbols: list[str] = []
        self.roles: list[str] = []
        self.n = 0
        self.total_days = 0
        self.t = 0  # number of steps taken

    # ---- to implement -------------------------------------------------
    def build(self, rng: np.random.Generator, total_days: int) -> np.ndarray:
        raise NotImplementedError

    def step(self, prices: np.ndarray, ctx: StepContext, rng: np.random.Generator) -> StepResult:
        raise NotImplementedError

    # ---- optional hooks -----------------------------------------------
    def execution_prices(self, prices: np.ndarray, trades: np.ndarray) -> np.ndarray:
        return prices

    def observe(self) -> dict:
        return {}

    def disclosure(self) -> str:
        return ""

    # ---- driver API ---------------------------------------------------
    def reset(self, rng: np.random.Generator, total_days: int) -> np.ndarray:
        self.total_days = total_days
        self.t = 0
        p0 = np.asarray(self.build(rng, total_days), dtype=float)
        self.n = len(p0)
        assert len(self.roles) == self.n, "roles must label every instrument"
        self.symbols = opaque_symbols(self.n, rng)
        return p0

    def advance(self, prices, ctx, rng) -> StepResult:
        res = self.step(prices, ctx, rng)
        self.t += 1
        return res

    def meta(self) -> dict:
        return {
            "case_id": self.case_id, "slug": self.slug, "params": self.params,
            "roles": dict(zip(self.symbols, self.roles)),
        }
