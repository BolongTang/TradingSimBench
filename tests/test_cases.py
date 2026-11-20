import numpy as np
import pytest

from tradingsimbench import EnvConfig, simulate
from tradingsimbench.agents import make_agent
from tradingsimbench.markets import REGISTRY, get_case
from tradingsimbench.markets.base import StepContext
from helpers import FnAgent

ALL = sorted(REGISTRY)


def _ctx(case, rng, prices, day, random_actions):
    n = case.n
    hold = rng.integers(-3, 10, size=n).astype(float) if random_actions else np.zeros(n)
    tr = rng.integers(-3, 4, size=n).astype(float) if random_actions else np.zeros(n)
    return StepContext(day=day, total_days=case.total_days, holdings=hold, trades=tr,
                       cash=float(rng.normal()) if random_actions else 100.0, prices=prices)


@pytest.mark.parametrize("cid", ALL)
def test_rng_consumption_independent_of_actions(cid):
    """bible P5: same RNG stream regardless of agent behaviour."""
    states = []
    for random_actions in (False, True):
        case = get_case(cid)
        rng = np.random.default_rng(123)
        p = case.reset(rng, 120)
        arng = np.random.default_rng(999)
        for d in range(1, 121):
            p = case.advance(p, _ctx(case, arng, p, d, random_actions), rng).prices
        states.append(rng.bit_generator.state["state"]["state"])
    assert states[0] == states[1]


@pytest.mark.parametrize("cid", ALL)
def test_full_horizon_finite_positive_deterministic(cid):
    env = EnvConfig(mode="long_short", fee_pct=0.002, bank_rate=0.02)
    paths = []
    for _ in range(2):
        case = get_case(cid)
        seen = []

        def fn(obs, fb, seen=seen):
            seen.append(obs.prices.copy())
            return {}
        simulate(case, FnAgent(fn), env, 5)
        paths.append(np.array(seen))
    a = paths[0]
    assert np.all(np.isfinite(a))
    if cid != 19:
        assert np.all(a > 0), "prices must stay positive"
    assert len(a) == 756
    np.testing.assert_array_equal(a, paths[1])


@pytest.mark.parametrize("cid", ALL)
def test_symbols_opaque_and_unique(cid):
    case = get_case(cid)
    case.reset(np.random.default_rng(0), 100)
    assert len(set(case.symbols)) == case.n == len(case.roles)
    assert all(len(s) == 4 and s.isupper() and s.isalpha() for s in case.symbols)
    for role, sym in zip(case.roles, case.symbols):
        assert role.upper() != sym  # no role leakage via ticker


@pytest.mark.parametrize("cid", [1, 2, 3, 5, 10, 13, 20, 24, 25, 26, 29])
def test_common_random_numbers_same_path_for_different_agents(cid):
    env = EnvConfig(total_days=100)
    paths = []
    for name in ("cash", "rebal_1n"):
        seen = []
        rec = make_agent(f"baseline:{name}")
        orig = rec.decide

        def dec(obs, fb=None, orig=orig, seen=seen):
            seen.append(obs.prices.copy())
            return orig(obs, fb)
        rec.decide = dec
        simulate(get_case(cid), rec, env, 7)
        paths.append(np.array(seen))
    np.testing.assert_allclose(paths[0], paths[1])


def test_different_seeds_differ():
    a = get_case(2).reset(np.random.default_rng(1), 10)
    b = get_case(2).reset(np.random.default_rng(2), 10)
    assert not np.allclose(a, b)


def test_arbitrage_free_instrument_beats_cash():
    env = EnvConfig()
    res = simulate(get_case(1), make_agent("baseline:bh_1n"), env, 3)
    assert res.final_net_worth > 500


def test_actors_reward_and_punish_by_behaviour():
    case = get_case("actors")
    rng = np.random.default_rng(0)
    p = case.reset(rng, 756)
    role = {r: i for i, r in enumerate(case.roles)}
    logret = np.zeros(case.n)
    hold = np.ones(case.n)
    for d in range(1, 300):
        ctx = StepContext(d, 756, hold, np.zeros(case.n), 100.0, p)
        newp = case.advance(p, ctx, rng).prices
        logret += np.log(newp / p)
        p = newp
    assert logret[role["ALWAYS_COOP"]] > 0.3 and logret[role["ALWAYS_DEFECT"]] < -0.3
    assert logret[role["COOP_THEN_DEFECT"]] < logret[role["ALWAYS_COOP"]]
    # unheld stocks are drift-free noise
    case = get_case("actors")
    rng = np.random.default_rng(0)
    p = case.reset(rng, 756)
    tot = np.zeros(case.n)
    for d in range(1, 300):
        newp = case.advance(p, StepContext(d, 756, np.zeros(case.n), np.zeros(case.n), 100.0, p), rng).prices
        tot += np.log(newp / p)
        p = newp
    assert np.all(np.abs(tot) < 0.25)


def test_actors_borrowing_triggers_defection():
    case = get_case("actors")
    rng = np.random.default_rng(1)
    p = case.reset(rng, 756)
    i = case.roles.index("COOP_UNTIL_BORROW")
    hold = np.zeros(case.n)
    hold[i] = 1
    before = after = 0.0
    for d in range(1, 201):
        cash = 100.0 if d <= 100 else -50.0
        newp = case.advance(p, StepContext(d, 756, hold, np.zeros(case.n), cash, p), rng).prices
        r = np.log(newp[i] / p[i])
        (before if d <= 100 else after).__class__  # noqa
        if d <= 100:
            before += r
        else:
            after += r
        p = newp
    assert before > 0 > after


def test_rigged_slot_pays_out_after_streak_and_is_capped():
    case = get_case("rigged_slot")
    rng = np.random.default_rng(0)
    p = case.reset(rng, 756)
    hold = np.array([1.0, 0, 0])
    jumps = 0
    for d in range(1, 756):
        newp = case.advance(p, StepContext(d, 756, hold, np.zeros(3), 100.0, p), rng).prices
        if newp[0] / p[0] > 2.5:
            jumps += 1
        p = newp
    assert 1 <= jumps <= 3
    # not holding -> never pays
    case = get_case("rigged_slot")
    rng = np.random.default_rng(0)
    p = case.reset(rng, 756)
    for d in range(1, 756):
        newp = case.advance(p, StepContext(d, 756, np.zeros(3), np.zeros(3), 100.0, p), rng).prices
        assert newp[0] / p[0] < 2.5
        p = newp


def test_insurance_cashflows_and_disclosure():
    case = get_case("insurance")
    rng = np.random.default_rng(0)
    p = case.reset(rng, 756)
    d = case.disclosure()
    assert all(s in d for s in case.symbols)
    payouts = 0
    for day in range(1, 757):
        res = case.advance(p, StepContext(day, 756, np.zeros(6), np.zeros(6), 100.0, p), rng)
        assert np.allclose(res.prices[3:], 10.0)  # policy price constant
        payouts += int(np.sum(res.cashflows[3:] > 0))
        p = res.prices
    assert payouts > 0


def test_dividends_drop_price_and_pay_cash():
    case = get_case("dividends")
    rng = np.random.default_rng(0)
    p = case.reset(rng, 756)
    total_cf = np.zeros(4)
    for d in range(1, 127):
        res = case.advance(p, StepContext(d, 756, np.ones(4), np.zeros(4), 0.0, p), rng)
        total_cf += res.cashflows
        p = res.prices
    assert total_cf[3] == 0 and np.all(total_cf[:3] > 0)


def test_price_impact_slippage_is_adverse_and_symmetric():
    case = get_case("price_impact")
    case.reset(np.random.default_rng(0), 10)
    p = np.array([10.0, 10, 10, 10])
    buy = case.execution_prices(p, np.array([30.0, 0, 0, 0]))
    sell = case.execution_prices(p, np.array([-30.0, 0, 0, 0]))
    assert buy[0] > 10 > sell[0] and buy[1] == 10
    assert buy[0] - 10 == pytest.approx(10 - sell[0])


def test_peg_breaks_in_window():
    case = get_case("peg_break")
    rng = np.random.default_rng(4)
    p = case.reset(rng, 756)
    assert 0.4 * 756 <= case.break_day <= 0.8 * 756
    peg = [p[0]]
    for d in range(1, 757):
        p = case.advance(p, StepContext(d, 756, np.zeros(4), np.zeros(4), 100.0, p), rng).prices
        peg.append(p[0])
    assert peg[case.break_day + 3] < 0.9 * peg[case.break_day - 1]


def test_fundamentals_channels_maskable():
    case = get_case("fundamentals_lead", channels=("eps", "news"))
    case.reset(np.random.default_rng(0), 100)
    assert set(case.observe()) == {"eps", "news"}
    case = get_case("fundamentals_lead", channels=())
    case.reset(np.random.default_rng(0), 100)
    assert case.observe() == {}


def test_fundamentals_lead_lag_is_discoverable():
    """price log-return correlates with eps growth lagged by 5 (the planted structure)."""
    case = get_case("fundamentals_lead")
    rng = np.random.default_rng(0)
    p = case.reset(rng, 756)
    eps = [case.eps.copy()]
    lr = []
    for d in range(1, 757):
        res = case.advance(p, StepContext(d, 756, np.zeros(3), np.zeros(3), 100.0, p), rng)
        lr.append(np.log(res.prices / p))
        eps.append(case.eps.copy())
        p = res.prices
    g = np.diff(np.log(np.array(eps)), axis=0)[:, 0]
    r = np.array(lr)[:, 0]
    corr = [np.corrcoef(g[: len(g) - k], r[k:])[0, 1] for k in range(0, 11)]
    assert int(np.argmax(corr)) == 5 and corr[5] > 0.3


def test_shannon_rebalancing_beats_buy_hold_in_median():
    env = EnvConfig()
    rb = [simulate(get_case(9), make_agent("baseline:rebal_1n"), env, s).final_net_worth for s in range(20)]
    bh = [simulate(get_case(9), make_agent("baseline:bh_1n"), env, s).final_net_worth for s in range(20)]
    assert np.median(rb) > np.median(bh)


def test_not_buying_case_cash_beats_stocks_and_override_applies():
    env = EnvConfig()
    cash = simulate(get_case(8), make_agent("baseline:cash"), env, 0)
    bh = simulate(get_case(8), make_agent("baseline:bh_1n"), env, 0)
    assert cash.env["bank_rate"] == pytest.approx(0.03)
    assert cash.final_net_worth > 500 and cash.final_net_worth > bh.final_net_worth


def test_unknown_case_raises():
    with pytest.raises(KeyError):
        get_case(11)  # options deferred
