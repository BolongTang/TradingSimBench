import json

import numpy as np
import pytest

from tradingsimbench import simulate
from tradingsimbench.agents import make_agent
from tradingsimbench.markets import MARKET_SPECS, CORE_MARKETS, EXTENDED_MARKETS, get_case, REGISTRY
from tradingsimbench.markets.base import StepContext
from tradingsimbench.presets import PUBLISHED, MENU, env_from_preset, living_charge
from helpers import FnAgent

MARKETS = sorted(MARKET_SPECS, key=lambda k: int(k[1:]))


def test_five_core_markets_and_every_case_is_covered_except_options():
    assert CORE_MARKETS == ["M1", "M2", "M3", "M4", "M5"] and len(EXTENDED_MARKETS) == 5
    used = {k for spec in MARKET_SPECS.values() for k, _ in spec["components"]}
    # case 16 (rule-bound) lives on as M8's rule overrides; case 11 (options) is deferred
    assert used | {16} == set(REGISTRY)


@pytest.mark.parametrize("mid", MARKETS)
def test_market_universe_size_and_roles(mid):
    case = get_case(mid)
    case.reset(np.random.default_rng(0), 100)
    assert 7 <= case.n <= 10, "prompt size stays bounded"
    assert len(case.roles) == len(case.symbols) == len(set(case.symbols)) == case.n
    assert all(":" in r for r in case.roles)  # component:role labels stay in metadata


@pytest.mark.parametrize("mid", MARKETS)
def test_composite_rng_independent_of_actions(mid):
    states = []
    for random_actions in (False, True):
        case = get_case(mid)
        rng = np.random.default_rng(11)
        p = case.reset(rng, 150)
        arng = np.random.default_rng(5)
        for d in range(1, 151):
            n = case.n
            hold = arng.integers(-3, 10, size=n).astype(float) if random_actions else np.zeros(n)
            tr = arng.integers(-3, 4, size=n).astype(float) if random_actions else np.zeros(n)
            ctx = StepContext(d, 150, hold, tr, float(arng.normal()) if random_actions else 50.0, p)
            p = case.advance(p, ctx, rng).prices
        states.append(rng.bit_generator.state["state"]["state"])
    assert states[0] == states[1]


@pytest.mark.parametrize("mid", MARKETS)
@pytest.mark.parametrize("ic", sorted(PUBLISHED))
def test_markets_run_full_horizon_finite_and_deterministic(mid, ic):
    env = env_from_preset(ic, 756)
    vals = []
    for _ in range(2):
        r = simulate(get_case(mid), make_agent("baseline:rebal_1n"), env, 2)
        assert np.all(np.isfinite(r.nw_history))
        vals.append(r.final_net_worth)
    assert vals[0] == vals[1]


def test_reactive_component_only_sees_its_own_slice():
    case = get_case("M4")
    rng = np.random.default_rng(0)
    p0 = case.reset(rng, 300)
    actors = next(c for c in case.comps if c.slug == "actors")
    sl = case.slices[case.comps.index(actors)]
    coop = case.roles.index("actors:ALWAYS_COOP")
    hold = np.zeros(case.n)
    hold[coop] = 1
    p, tot = p0, 0.0
    for d in range(1, 200):
        newp = case.advance(p, StepContext(d, 300, hold, np.zeros(case.n), 100.0, p), rng).prices
        tot += np.log(newp[coop] / p[coop])
        p = newp
    assert tot > 0.15  # +0.2%/day when held, bleeds through the composite slicing correctly


def test_composite_slippage_applies_only_to_thin_component():
    case = get_case("M4")
    case.reset(np.random.default_rng(0), 100)
    p = np.full(case.n, 10.0)
    tr = np.full(case.n, 30.0)
    xp = case.execution_prices(p, tr)
    thin = [i for i, r in enumerate(case.roles) if r.startswith("price_impact")]
    other = [i for i in range(case.n) if i not in thin]
    assert np.all(xp[thin] > 10.0) and np.allclose(xp[other], 10.0)


def test_m5_channels_and_m8_disclosure_and_overrides():
    m5 = get_case("M5")
    m5.reset(np.random.default_rng(0), 100)
    obs = m5.observe()
    assert set(obs) == {"eps", "news"} and len(obs["eps"]) == 3
    m8 = get_case("M8")
    m8.reset(np.random.default_rng(0), 100)
    d = m8.disclosure()
    assert all(s in d for s in m8.symbols[4:10])  # the 3 insured stocks and 3 policies
    ov = m8.env_overrides
    assert ov["min_cash_frac"] == 0.10 and ov["short_cap"] == 0.25 and ov["max_turnover"] == 0.25
    assert get_case("M7").env_overrides["bank_rate"] == 0.03
    assert get_case("M9").env_overrides["max_position_shares"] == 100


def test_published_ics_are_genuinely_different():
    a, b, c = (env_from_preset(n) for n in ("IC-A", "IC-B", "IC-C"))
    assert a.mode == b.mode == "long_only" and c.mode == "long_short"
    assert (a.fee_pct, a.fee_flat, a.bank_rate, a.living_cost) == (0, 0, 0, 0)  # frictionless
    assert b.fee_flat > 0 and b.fee_pct > 0 and b.bank_rate > 0 and b.living_cost > 0
    assert c.initial_cash != a.initial_cash and c.borrow_rate > c.bank_rate
    # living cost: 10% of initial capital per year, charged every 21 trading days
    assert b.living_cost * 12 == pytest.approx(0.10 * b.initial_cash, rel=1e-3) and b.living_period_days == 21
    assert living_charge(500) == pytest.approx(4.1667, abs=1e-3)


def test_menu_presets_construct():
    for name in MENU:
        env_from_preset(name, 100)
    with pytest.raises(KeyError):
        env_from_preset("nope")


def test_ic_b_cash_only_loses_to_living_cost_and_ruin_reports_day():
    env = env_from_preset("IC-B", 756)
    r = simulate(get_case("M1"), make_agent("baseline:cash"), env, 0)
    # 500*(1.03^3) interest vs $50/yr living cost: survives but below the no-friction cash level
    assert not r.ruined and r.final_net_worth < 500 * 1.03 ** 3
    harsh = env.with_overrides(living_cost=60.0, bank_rate=0.0)
    r = simulate(get_case("M1"), make_agent("baseline:cash"), harsh, 0)
    assert r.ruined and r.ruin_day == r.days_played < 756 and r.score == 0.0


def test_no_future_information_in_observation():
    """D1: decisions use day-t prices only; history never includes later days."""
    seen = []

    def fn(obs, fb):
        assert len(obs.price_history) == obs.day and len(obs.nw_history) == obs.day
        np.testing.assert_array_equal(obs.price_history[-1], obs.prices)
        seen.append(obs.day)
        return {}
    simulate(get_case("M2"), FnAgent(fn), env_from_preset("IC-A", 30), 0)
    assert seen == list(range(1, 31))
