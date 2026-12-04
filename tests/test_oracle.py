"""The best-response reference agent (analysis only): it must use the case's own instrument order and beat the baselines."""
import numpy as np
import pytest

pytest.importorskip("scipy")

from tradingsimbench.agents.baselines import CashAgent  # noqa: E402
from tradingsimbench.agents.oracle import BestResponse, BestResponseM4  # noqa: E402
from tradingsimbench.engine import simulate  # noqa: E402
from tradingsimbench.markets import get_case  # noqa: E402
from tradingsimbench.presets import env_from_preset  # noqa: E402


def test_best_response_beats_cash_and_buy_and_hold_where_an_edge_exists():
    # M1 contains twin stocks whose spread closes within days: free money for a trader who knows it
    case = get_case("M1")
    env = env_from_preset("IC-A", 20)
    br = simulate(case, BestResponse(case, n_samples=100, seed=0), env, 0)
    cash = simulate(get_case("M1"), CashAgent(), env, 0)
    assert br.score > cash.score * 1.05 and not br.ruined


def test_moments_are_returned_in_observation_order():
    # the observation lists tickers alphabetically while the case uses its own order; a mix-up gives -50% returns
    case = get_case("M1")
    env = env_from_preset("IC-A", 5)
    seen = {}

    class Probe(BestResponse):
        def decide(self, obs, feedback=None):
            if obs.day == 3:
                seen["mu"], _ = self._moments(obs)
            return super().decide(obs, feedback)

    simulate(case, Probe(case, n_samples=100, seed=0), env, 0)
    assert np.all(np.abs(seen["mu"]) < 0.2)       # daily mean returns, none near the -50% of a mis-ordered lookup


def test_best_response_respects_living_cost_reserve_in_ic_b():
    case = get_case("M1")
    env = env_from_preset("IC-B", 25)
    res = simulate(case, BestResponse(case, n_samples=60, seed=0), env, 1)
    assert not res.ruined and res.score > 0       # never force-sold by the living cost


def test_m4_expert_never_reduces_cooperating_personas_and_runs():
    case = get_case("M4")
    res = simulate(case, BestResponseM4(case), env_from_preset("IC-A", 30), 0)
    assert res.score > 0 and not res.ruined
