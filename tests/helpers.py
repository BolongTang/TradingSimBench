import numpy as np

from tradingsimbench.agents.base import Agent
from tradingsimbench.markets.base import MarketCase, StepResult


class ScriptedMarket(MarketCase):
    """Prices follow a fixed table; symbols are opaque as usual (sorted order = case order
    only if names happen to sort, so tests address instruments by `case.symbols`)."""
    slug = "scripted"

    def __init__(self, table, cashflows=None, **kw):
        super().__init__(**kw)
        self.table = np.asarray(table, dtype=float)  # (T+1, n)
        self.cf = cashflows

    def build(self, rng, total_days):
        self.roles = ["X"] * self.table.shape[1]
        return self.table[0]

    def step(self, prices, ctx, rng):
        rng.standard_normal()  # fixed draw
        cf = None if self.cf is None else np.asarray(self.cf[self.t], dtype=float)
        return StepResult(self.table[self.t + 1], cf)


class FnAgent(Agent):
    """decide = fn(obs, feedback) -> dict"""
    def __init__(self, fn):
        self.fn = fn
        self.calls = 0

    def decide(self, obs, feedback=None):
        self.calls += 1
        return self.fn(obs, feedback)


def hold_agent():
    return FnAgent(lambda obs, fb: {})
