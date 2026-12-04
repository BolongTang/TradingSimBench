"""Case registry."""
from __future__ import annotations

from . import cases as _c
from .base import MarketCase, StepContext, StepResult

_ALL = [
    _c.Arbitrage, _c.RandomMarket, _c.UpDrift, _c.DownDrift, _c.SlowVsFast, _c.FewWinners,
    _c.VolEqualsGrowth, _c.NotBuying, _c.Shannon, _c.IndexETF, _c.BubbleCrash, _c.Flat,
    _c.PhantomTraders, _c.PriceImpact, _c.RuleBound, _c.RiggedSlot, _c.Actors,
    _c.NegativePrices, _c.Recession2008, _c.Recession2020, _c.PegBreak, _c.TripleDayDrop,
    _c.Funds, _c.Dividends, _c.Crypto, _c.Insurance, _c.FundamentalsLead, _c.RegimeSwitching,
]
REGISTRY: dict[int, type[MarketCase]] = {c.case_id: c for c in _ALL}
BY_SLUG: dict[str, type[MarketCase]] = {c.slug: c for c in _ALL}
assert len(REGISTRY) == len(_ALL) == len(BY_SLUG), "duplicate case id or slug"

# one case per conceptual bucket (todo D9 proposal)
DIAGNOSTIC_SUBSET = [1, 2, 3, 12, 18, 27]


def get_case(key, **params) -> MarketCase:
    """key: market id ('M1'..'M10'), case id (int / numeric str) or slug."""
    from .composites import get_market, is_market_key
    if is_market_key(key):
        return get_market(key)
    if isinstance(key, str) and key.isdigit():
        key = int(key)
    cls = REGISTRY.get(key) if isinstance(key, int) else BY_SLUG.get(key)
    if cls is None:
        raise KeyError(f"unknown case {key!r}; known: {sorted(REGISTRY)}")
    return cls(**params)


def list_cases() -> list[tuple[int, str, str]]:
    return [(i, REGISTRY[i].slug, REGISTRY[i].title) for i in sorted(REGISTRY)]


from .composites import CORE_MARKETS, EXTENDED_MARKETS, MARKET_SPECS, CompositeMarket  # noqa: E402

__all__ = ["MARKET_SPECS", "CORE_MARKETS", "EXTENDED_MARKETS", "CompositeMarket", "MarketCase", "StepContext", "StepResult", "get_case", "list_cases",
           "REGISTRY", "BY_SLUG", "DIAGNOSTIC_SUBSET"]
