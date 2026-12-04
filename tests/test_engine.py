import numpy as np
import pytest
from helpers import FnAgent, ScriptedMarket, hold_agent

from tradingsimbench import EnvConfig, simulate
from tradingsimbench.engine import apply_case_overrides, evaluate_target, parse_action


def flat_table(n_days, prices):
    return np.tile(np.asarray(prices, float), (n_days + 1, 1))


def buy_first(shares_by_idx):
    """Agent that buys `shares_by_idx` (index in obs.symbols order) on day 1 only."""
    def fn(obs, fb):
        if obs.day != 1:
            return {}
        return {obs.symbols[i]: n for i, n in shares_by_idx.items()}
    return FnAgent(fn)


def test_cash_only_interest_compounds():
    env = EnvConfig(total_days=252, bank_rate=0.05, initial_cash=1000)
    res = simulate(ScriptedMarket(flat_table(252, [10])), hold_agent(), env, 0)
    assert res.final_net_worth == pytest.approx(1000 * (1 + 0.05 / 252) ** 252)


def test_buy_and_hold_with_pct_and_flat_fee():
    env = EnvConfig(total_days=3, initial_cash=1000, fee_pct=0.01, fee_flat=2.0)
    res = simulate(ScriptedMarket(flat_table(3, [10])), buy_first({0: 50}), env, 0)
    assert res.fees_paid == pytest.approx(2 + 0.01 * 500)
    assert res.final_net_worth == pytest.approx(1000 - 7.0)
    assert res.n_trade_days == 1


def test_mark_to_market_gain():
    table = [[10], [10], [12], [15]]
    env = EnvConfig(total_days=3, initial_cash=1000)
    res = simulate(ScriptedMarket(table), buy_first({0: 100}), env, 0)
    assert res.final_net_worth == pytest.approx(1000 + 100 * 5)


def test_holding_always_valid_even_when_cash_negative_rule_broken():
    env = EnvConfig()
    cash, sh, p = -5.0, np.array([3.0]), np.array([10.0])
    assert evaluate_target(env, cash, sh, sh.copy(), p, p) is None


def test_validation_long_only():
    env = EnvConfig(initial_cash=100)
    p = np.array([10.0, 20.0])
    sh = np.zeros(2)
    assert "short" in evaluate_target(env, 100.0, sh, np.array([-1.0, 0]), p, p)
    assert "insufficient" in evaluate_target(env, 100.0, sh, np.array([11.0, 0]), p, p)
    assert evaluate_target(env, 100.0, sh, np.array([10.0, 0]), p, p) is None


def test_parse_action_rejects_bad_input():
    env = EnvConfig()
    cur = np.zeros(2)
    syms = ["AAAA", "BBBB"]
    assert parse_action({"AAAA": 1.5}, syms, cur, env)[1]
    assert parse_action({"ZZZZ": 1}, syms, cur, env)[1]
    assert parse_action({"AAAA": True}, syms, cur, env)[1]
    assert parse_action({"AAAA": "3"}, syms, cur, env)[1]
    assert parse_action({"AAAA": float("nan")}, syms, cur, env)[1]
    assert parse_action([1, 2], syms, cur, env)[1]
    t, err = parse_action({"AAAA": 3.0}, syms, np.array([0.0, 7.0]), env)
    assert err is None and list(t) == [3.0, 7.0]  # omitted ticker unchanged
    assert parse_action({"AAAA": 1.5}, syms, cur, EnvConfig(fractional_shares=True))[1] is None


def test_debt_short_and_leverage_caps():
    env = EnvConfig(mode="long_short", initial_cash=100, debt_cap=1.0, short_cap=0.5, max_gross_leverage=3.0)
    p = np.array([10.0])
    sh = np.zeros(1)
    assert evaluate_target(env, 100.0, sh, np.array([20.0]), p, p) is None  # 200 value, debt 100 = 1x nw
    assert "debt" in evaluate_target(env, 100.0, sh, np.array([21.0]), p, p)
    assert evaluate_target(env, 100.0, sh, np.array([-5.0]), p, p) is None  # short value 50 = 0.5x
    assert "short value" in evaluate_target(env, 100.0, sh, np.array([-6.0]), p, p)


def test_min_cash_and_turnover():
    env = EnvConfig(initial_cash=100, min_cash_frac=0.2, max_turnover=0.5)
    p = np.array([10.0])
    sh = np.zeros(1)
    assert evaluate_target(env, 100.0, sh, np.array([5.0]), p, p) is None
    assert "minimum" in evaluate_target(env, 100.0, sh, np.array([9.0]), p, p)
    assert "turnover" in evaluate_target(env, 100.0, sh, np.array([6.0]), p, p)


def test_invalid_then_retry_with_feedback():
    seen = []

    def fn(obs, fb):
        seen.append(fb)
        return {obs.symbols[0]: 10_000} if fb is None else {obs.symbols[0]: 1}
    env = EnvConfig(total_days=1, initial_cash=100)
    res = simulate(ScriptedMarket(flat_table(1, [10])), FnAgent(fn), env, 0)
    assert seen[0] is None and "insufficient" in seen[1]
    assert res.n_invalid_retries == 1 and res.n_invalid_fallbacks == 0
    assert res.n_trade_days == 1


def test_invalid_forever_falls_back_to_hold():
    env = EnvConfig(total_days=2, initial_cash=100)
    agent = FnAgent(lambda obs, fb: {"NOPE": 1})
    res = simulate(ScriptedMarket(flat_table(2, [10])), agent, env, 0, max_retries=2)
    assert res.n_invalid_fallbacks == 2 and res.n_invalid_retries == 6
    assert agent.calls == 6 and res.final_net_worth == pytest.approx(100)


def test_living_cost_and_ruin():
    env = EnvConfig(total_days=10, initial_cash=10, living_cost=4, living_period_days=2)
    res = simulate(ScriptedMarket(flat_table(10, [10])), hold_agent(), env, 0)
    assert res.ruined and res.days_played == 6  # 10-4-4-4 <= 0 at day 6
    assert res.score == 0.0 and res.final_net_worth < 0


def test_margin_call_liquidates_leveraged_long():
    # 3x gross leverage then a crash to a level above maint_leverage * nw
    table = [[10], [10], [6], [6], [6]]
    env = EnvConfig(mode="long_short", total_days=4, initial_cash=100, max_gross_leverage=2.0,
                    maint_leverage=2.5, debt_cap=1.0)
    res = simulate(ScriptedMarket(table), buy_first({0: 20}), env, 0)  # 200 value, debt 100
    # after the drop: value 120, cash -100 -> nw 20, gross 120 > 2.5*20 -> liquidation
    assert res.margin_calls == 1
    assert res.final_net_worth == pytest.approx(20.0)
    assert not res.ruined


def test_no_debt_env_forced_liquidation_when_living_cost_overdraws():
    env = EnvConfig(total_days=4, initial_cash=100, living_cost=30, living_period_days=1)
    res = simulate(ScriptedMarket(flat_table(4, [10])), buy_first({0: 10}), env, 0)  # all-in, cash 0
    assert res.margin_calls >= 1


def test_cashflows_dividend_and_short_pays():
    table = flat_table(2, [10])
    cf = [[1.0], [1.0]]
    res = simulate(ScriptedMarket(table, cf), buy_first({0: 10}), EnvConfig(total_days=2, initial_cash=100), 0)
    assert res.final_net_worth == pytest.approx(100 + 20)
    env = EnvConfig(mode="long_short", total_days=2, initial_cash=100)
    res = simulate(ScriptedMarket(table, cf), buy_first({0: -5}), env, 0)
    assert res.final_net_worth == pytest.approx(100 - 10)


def test_case_overrides_never_loosen():
    base = EnvConfig(min_cash_frac=0.3, max_turnover=0.1, bank_rate=0.05)
    out = apply_case_overrides(base, {"min_cash_frac": 0.1, "max_turnover": 0.25, "bank_rate": 0.03})
    assert out.min_cash_frac == 0.3 and out.max_turnover == 0.1 and out.bank_rate == 0.05
    out = apply_case_overrides(EnvConfig(), {"min_cash_frac": 0.1, "max_turnover": 0.25})
    assert out.min_cash_frac == 0.1 and out.max_turnover == 0.25


def test_env_validation_and_roundtrip():
    with pytest.raises(ValueError):
        EnvConfig(bank_rate=-0.01)
    with pytest.raises(ValueError):
        EnvConfig(mode="nope")
    e = EnvConfig(mode="long_short", fee_pct=0.01)
    assert EnvConfig.from_dict(e.to_dict()) == e
    with pytest.raises(ValueError):
        EnvConfig.from_dict({"bogus": 1})


def test_position_cap_and_ruin_day():
    env = EnvConfig(initial_cash=1000, max_position_shares=10)
    p = np.array([10.0])
    assert "limit" in evaluate_target(env, 1000.0, np.zeros(1), np.array([11.0]), p, p)
    assert evaluate_target(env, 1000.0, np.zeros(1), np.array([10.0]), p, p) is None
    env = EnvConfig(total_days=10, initial_cash=10, living_cost=4, living_period_days=2)
    res = simulate(ScriptedMarket(flat_table(10, [10])), hold_agent(), env, 0)
    assert res.ruined and res.ruin_day == res.days_played == 6


def test_living_cost_is_max_of_floor_and_fraction_of_cash():
    from tradingsimbench.engine import living_charge_due
    env = EnvConfig(living_cost=25.0, living_cost_cash_frac=0.2, living_period_days=1, total_days=3, initial_cash=1000)
    assert living_charge_due(env, 1000.0) == 200.0 and living_charge_due(env, 50.0) == 25.0
    assert living_charge_due(env, -10.0) == 25.0  # debt is not "cash at hand"
    res = simulate(ScriptedMarket(flat_table(3, [10])), hold_agent(), env, 0)
    assert res.final_net_worth == pytest.approx(1000 * 0.8 ** 3)  # 800 -> 640 -> 512
    with pytest.raises(ValueError):
        EnvConfig(living_cost_cash_frac=1.0)


def test_portfolio_wrapper_is_unwrapped_but_nothing_else():
    env = EnvConfig()
    cur = np.zeros(2)
    syms = ["AAAA", "BBBB"]
    t, err = parse_action({"portfolio": {"AAAA": 2, "BBBB": 0}}, syms, cur, env)
    assert err is None and list(t) == [2.0, 0.0]
    assert parse_action({"portfolio": {"AAAA": 2}, "cash": 5}, syms, cur, env)[1]  # extra key: still invalid
    assert parse_action({"portfolio": 3}, syms, cur, env)[1]
    assert parse_action({"TICKER": {"AAAA": 1}}, syms, cur, env)[1]  # other wrappers stay invalid
    msg = parse_action([1], syms, cur, env)[1]
    assert "TICKER" not in msg and "name" in msg
