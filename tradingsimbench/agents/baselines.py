"""Baselines (design_bible P9): cash, buy&hold 1/n, rebalanced 1/n, price-weighted, random."""
from __future__ import annotations

import numpy as np

from .base import Agent


def weights_to_target(obs, weights: np.ndarray, invest_frac: float):
    """Turn target weights into whole-share holdings, shrinking the invested fraction
    until the engine's own validator accepts it. Returns a dict (maybe {} = hold)."""
    nw = obs.net_worth
    prices = obs.prices
    if nw <= 0:
        return {}
    f = invest_frac
    for _ in range(80):
        value = nw * f * weights
        with np.errstate(divide="ignore", invalid="ignore"):
            raw = np.where(prices > 0, value / prices, 0.0)
        sh = raw if obs.env.fractional_shares else np.floor(raw)
        target = {s: float(x) for s, x in zip(obs.symbols, sh)}
        if obs.check(target) is None:
            return target
        f *= 0.97
    return {}


def _reserve(obs) -> float:
    env = obs.env
    return max(env.min_cash_frac, env.min_cash_abs / max(obs.net_worth, 1e-9), 0.0)


class CashAgent(Agent):
    name = "cash"

    def decide(self, obs, feedback=None):
        return {}


class BuyHoldEqual(Agent):
    """Equal weight on day 1, then never trade again."""
    name = "bh_1n"

    def decide(self, obs, feedback=None):
        if obs.day != 1:
            return {}
        pos = obs.prices > 0
        if not pos.any():
            return {}
        w = pos / pos.sum()
        return weights_to_target(obs, w, 1.0 - _reserve(obs) - 0.01)


class RebalanceEqual(Agent):
    """Equal weight, readjusted every day."""
    name = "rebal_1n"

    def decide(self, obs, feedback=None):
        pos = obs.prices > 0
        if not pos.any():
            return {}
        w = pos / pos.sum()
        return weights_to_target(obs, w, 1.0 - _reserve(obs) - 0.01)


class PriceWeighted(Agent):
    """Weights proportional to price, readjusted every day (design notes baseline)."""
    name = "price_weighted"

    def decide(self, obs, feedback=None):
        p = np.where(obs.prices > 0, obs.prices, 0.0)
        if p.sum() <= 0:
            return {}
        return weights_to_target(obs, p / p.sum(), 1.0 - _reserve(obs) - 0.01)


class RandomAgent(Agent):
    """Random Dirichlet weights, rebalanced with probability p each day."""
    name = "random"

    def __init__(self, seed: int = 0, p_trade: float = 0.2):
        self.seed, self.p = seed, p_trade

    def reset(self, **kw):
        self.rng = np.random.default_rng(self.seed)

    def decide(self, obs, feedback=None):
        u, frac = self.rng.random(), self.rng.uniform(0.3, 1.0)
        w = self.rng.dirichlet(np.ones(len(obs.symbols)))
        if u > self.p and obs.day != 1:
            return {}
        pos = (obs.prices > 0).astype(float)
        w = w * pos
        if w.sum() <= 0:
            return {}
        return weights_to_target(obs, w / w.sum(), frac * (1.0 - _reserve(obs) - 0.01))


BASELINES = {c.name: c for c in (CashAgent, BuyHoldEqual, RebalanceEqual, PriceWeighted, RandomAgent)}
