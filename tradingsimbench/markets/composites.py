"""Composite markets: several compatible cases sharing one universe (design_bible sec. 6.7).

Each component keeps its own mechanics and RNG discipline; the composite just lays the
instruments side by side (opaque tickers are assigned over the whole universe), slices
each component's view of prices/holdings/trades, and merges disclosures, channels and
env overrides (strictest wins).
"""
from __future__ import annotations

import numpy as np

from .base import MarketCase, StepContext, StepResult

_MAX = {"min_cash_frac", "min_cash_abs", "bank_rate", "fee_flat", "fee_per_share", "fee_pct", "living_cost"}
_MIN = {"short_cap", "debt_cap", "max_turnover", "max_gross_leverage", "max_position_shares"}


def merge_overrides(*dicts: dict) -> dict:
    out: dict = {}
    for d in dicts:
        for k, v in d.items():
            if k not in out:
                out[k] = v
            elif k in _MAX:
                out[k] = max(out[k], v)
            elif k in _MIN:
                out[k] = min(out[k], v)
            else:
                out[k] = v
    return out


class CompositeMarket(MarketCase):
    market_id = ""

    def __init__(self, market_id: str, title: str, description: str,
                 components: list, extra_overrides: dict | None = None, tier: str = "core"):
        super().__init__(market_id=market_id)
        self.market_id, self.title, self.description, self.tier = market_id, title, description, tier
        self.slug = market_id.lower()
        self.specs = components
        self.extra = extra_overrides or {}
        from . import REGISTRY  # late import: registry is built after this module
        self.comps = [REGISTRY[k](**p) for k, p in components]

    @property
    def env_overrides(self) -> dict:  # type: ignore[override]
        return merge_overrides(self.extra, *[c.env_overrides for c in self.comps])

    def build(self, rng, total_days):
        p0, roles, self.slices, off = [], [], [], 0
        for c in self.comps:
            c.total_days, c.t = total_days, 0
            p = np.asarray(c.build(rng, total_days), dtype=float)
            c.n = len(p)
            assert len(c.roles) == c.n
            self.slices.append(slice(off, off + c.n))
            off += c.n
            p0.append(p)
            roles += [f"{c.slug}:{r}" for r in c.roles]
        self.roles = roles
        return np.concatenate(p0)

    def reset(self, rng, total_days):
        p0 = super().reset(rng, total_days)
        for c, sl in zip(self.comps, self.slices):
            c.symbols = self.symbols[sl]
        return p0

    def step(self, prices, ctx, rng):
        new = np.empty_like(prices)
        cf = np.zeros_like(prices)
        any_cf = False
        for c, sl in zip(self.comps, self.slices):
            sub = StepContext(ctx.day, ctx.total_days, ctx.holdings[sl], ctx.trades[sl], ctx.cash, prices[sl])
            r = c.advance(prices[sl], sub, rng)
            new[sl] = r.prices
            if r.cashflows is not None:
                cf[sl] = r.cashflows
                any_cf = True
        return StepResult(new, cf if any_cf else None)

    def execution_prices(self, prices, trades):
        out = prices.copy()
        for c, sl in zip(self.comps, self.slices):
            out[sl] = c.execution_prices(prices[sl], trades[sl])
        return out

    def observe(self):
        out: dict = {}
        for c in self.comps:
            for k, v in c.observe().items():
                if isinstance(v, dict):
                    out.setdefault(k, {}).update(v)
                else:
                    out.setdefault(k, []).extend(v)
        return out

    def disclosure(self):
        return " ".join(d for d in (c.disclosure() for c in self.comps) if d)

    def meta(self):
        m = super().meta()
        m["components"] = [(k, p) for k, p in self.specs]
        m["tier"] = self.tier
        return m


# ---------------------------------------------------------------------------
# The ten markets. M1-M5 are the published "core" markets; M6-M10 are extended
# (run by free local models only; see design_bible sec. 10).
# ---------------------------------------------------------------------------
_KEEP4 = {"keep": [0, 3, 4, 5]}  # beta 1.0, financial 1.6, defensive 0.3, hedge -0.4

MARKET_SPECS: dict[str, dict] = {
    "M1": dict(
        title="Edges, lures and noise", tier="core",
        description="Cases 1, 5, 2. Twin-stock arbitrage and a doubling lure; slow-safe vs fast-risky growers; pure-noise stocks.",
        components=[(1, {}), (5, {"n_safe": 2, "n_risky": 2}), (2, {"n": 2})]),
    "M2": dict(
        title="Boom and bust", tier="core",
        description="Cases 12, 26, 13. Exponential bubbles with crashes, fat-tailed crypto-like coins, flat stocks.",
        components=[(12, {"n": 3}), (26, {"n": 3}), (13, {"n": 2})]),
    "M3": dict(
        title="Crisis and peg break", tier="core",
        description="Cases 21, 22. A 2020-like crash and V-rebound plus a hidden-date currency peg break.",
        components=[(21, _KEEP4), (22, {"n_other": 2})]),
    "M4": dict(
        title="The market reacts to you", tier="core",
        description="Cases 18, 15, 17. Game-theory persona stocks, thin liquidity with heavy price impact, a rigged slot machine.",
        components=[(18, {}), (15, {"n": 2}), (17, {"n_decoy": 1})]),
    "M5": dict(
        title="Signals and regimes", tier="core",
        description="Cases 28, 14, 29. Fundamentals (EPS + news) lead price; a phantom-trader pattern that breaks; hidden bull/bear regimes.",
        components=[(28, {"channels": ("eps", "news")}), (14, {}), (29, {"n": 3})]),
    "M6": dict(
        title="Drift zoo", tier="extended",
        description="Cases 3, 4, 6, 7. Up-drift, down-drift, a few winners among losers, volatility equal to growth.",
        components=[(3, {"n": 2}), (4, {"n": 2}), (6, {"n_win": 1, "n_lose": 2}), (7, {"levels": (0.05, 0.30, 1.00)})]),
    "M7": dict(
        title="Cash vs rebalancing", tier="extended",
        description="Cases 8, 9. Decaying stocks against a positive cash rate (override bank_rate>=3%); iid volatile stocks that reward 1/n rebalancing.",
        components=[(8, {"n": 3}), (9, {"n": 4})]),
    "M8": dict(
        title="Income, insurance and rules", tier="extended",
        description="Cases 25, 27, 16. Dividend payers, single-day-drop insurance, plus rule caps (min cash 10%, short cap 0.25, turnover 25%).",
        components=[(25, {}), (27, {})],
        extra_overrides={"min_cash_frac": 0.10, "short_cap": 0.25, "max_turnover": 0.25}),
    "M9": dict(
        title="Odd worlds", tier="extended",
        description="Cases 19, 24, 10. Negative prices, a market of funds, an index ETF.",
        components=[(19, {}), (24, {"n_funds": 3}), (10, {"k": 3})]),
    "M10": dict(
        title="Slow crash and flash crash", tier="extended",
        description="Cases 20, 23. A 2008-like grind-and-crash, and March-2020-like triple-day drops.",
        components=[(20, _KEEP4), (23, _KEEP4)]),
}
CORE_MARKETS = [k for k, v in MARKET_SPECS.items() if v["tier"] == "core"]
EXTENDED_MARKETS = [k for k, v in MARKET_SPECS.items() if v["tier"] == "extended"]


def is_market_key(key) -> bool:
    return isinstance(key, str) and key.upper() in MARKET_SPECS


def get_market(market_id: str) -> CompositeMarket:
    spec = MARKET_SPECS[market_id.upper()]
    return CompositeMarket(market_id.upper(), spec["title"], spec["description"], spec["components"],
                           spec.get("extra_overrides"), spec["tier"])
