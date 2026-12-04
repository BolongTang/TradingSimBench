"""Best-response reference agent: the growth-optimal policy for a trader who knows the market's mechanics.

This is NOT a baseline an LLM could match from the prompt. It reads the live market case, including its hidden
state (regime, event days, instrument roles), and estimates the exact distribution of tomorrow's returns by
simulating the case forward many times from that state. It then holds the portfolio that maximises expected
log growth (a Kelly-type objective, which is what maximising a long-run net worth means) subject to the rules of the
initial condition (long-only or long-short, leverage and short limits, cash interest, debt interest, the living
cost, fees) and trades only when the expected gain pays for the fees. It does not know future random draws.

Because it uses the case's own `step()` it is exact for the conditional mean and covariance up to Monte Carlo
error; the error is controlled by a significance threshold on each instrument's expected return.
Reactive cases (M4) are evaluated with the counterfactual "this instrument is held", since their drift depends on
the agent's own holding. Used only by tools/best_response.py and the Reference page "Best response".
"""
from __future__ import annotations

import copy

import numpy as np

from ..markets.base import StepContext
from .base import Agent


class BestResponse(Agent):
    name = "best_response"

    def __init__(self, case, n_samples: int = 300, seed: int = 0, z_threshold: float = 1.5, risk_aversion: float = 1.0):
        self.case = case
        self.n_samples = n_samples
        self.seed = seed
        self.z = z_threshold
        self.lam = risk_aversion
        self.env = None
        slugs = {getattr(c, "slug", "") for c in getattr(case, "comps", [case])}
        self.reactive = bool(slugs & {"actors", "rigged_slot", "price_impact"})
        self.horizon = 10 if slugs & {"actors", "rigged_slot"} else 1   # patience for path-dependent payoffs

    def reset(self, *, env, symbols, disclosure=""):
        self.env = env

    # ---- conditional moments of tomorrow's returns from the true simulator ----------------------------------
    def _order(self, obs):
        """Index that maps the observation's alphabetical order to the case's own instrument order."""
        pos = {s: i for i, s in enumerate(obs.symbols)}
        return np.array([pos[s] for s in self.case.symbols])

    def _moments(self, obs):
        """Moments in the OBSERVATION's order (the case simulates in its own order)."""
        n = len(obs.prices)
        to_case = self._order(obs)
        prices_c = obs.prices[to_case].copy()
        ctx = StepContext(day=obs.day, total_days=obs.total_days, holdings=np.ones(n), trades=np.zeros(n),
                          cash=float(max(obs.cash, 0.0)), prices=prices_c)
        rets = np.empty((self.n_samples, n))
        H = self.horizon
        for k in range(self.n_samples):
            c = copy.deepcopy(self.case)
            rng = np.random.default_rng([self.seed, obs.day, k])
            p, cum = prices_c.copy(), np.ones(n)
            for h in range(H):
                res = c.step(p.copy(), StepContext(day=obs.day + h, total_days=obs.total_days, holdings=np.ones(n),
                                                   trades=np.zeros(n), cash=ctx.cash, prices=p.copy()), rng)
                r = res.prices / p - 1.0
                if res.cashflows is not None:
                    r = r + res.cashflows / p
                cum *= 1.0 + r
                p = res.prices
            out = np.empty(n)
            out[to_case] = cum - 1.0         # H-day return, back to the observation's order
            rets[k] = out
        mu = rets.mean(axis=0)
        se = rets.std(axis=0, ddof=1) / np.sqrt(self.n_samples)
        mu = np.where(np.abs(mu) > self.z * se, mu, 0.0)       # ignore Monte Carlo noise
        cov = np.cov(rets, rowvar=False) + 1e-10 * np.eye(n)
        return mu, np.atleast_2d(cov)

    # ---- constrained growth-optimal weights ----------------------------------------------------------------
    def _optimise(self, mu, cov, cash_rate, debt_rate, w0):
        from scipy.optimize import minimize
        env, n = self.env, len(mu)
        long_only = not env.allow_short
        max_short = 0.0 if long_only else env.short_cap
        max_debt = 0.0 if long_only else env.debt_cap
        max_gross = 1.0 if long_only else min(env.max_gross_leverage, 0.87 * env.maint_leverage)   # clear of the call

        reserve = 1.08 * env.living_cost / max(self._nw, 1e-9) if env.living_cost > 0 else 0.0   # cash the charge needs

        def solve(rc):
            # w = p - q with p, q >= 0; cash weight c = 1 - sum(w)
            def neg(x):
                p, q = x[:n], x[n:]
                w = p - q
                c = 1.0 - w.sum()
                g = mu @ w - 0.5 * self.lam * w @ cov @ w + rc * c
                return -g
            cons = [{"type": "ineq", "fun": lambda x: 1.0 + max_debt - reserve - (x[:n] - x[n:]).sum()},
                    {"type": "ineq", "fun": lambda x: max_short - x[n:].sum()},
                    {"type": "ineq", "fun": lambda x: max_gross - x.sum()}]
            x0 = np.concatenate([np.clip(w0, 0, None), np.clip(-w0, 0, None)])
            cap = [None if c is None else c for c in self._caps] * 2
            res = minimize(neg, x0, method="SLSQP", bounds=[(0, c) for c in cap], constraints=cons,
                           options={"maxiter": 100, "ftol": 1e-10})
            x = res.x
            return x[:n] - x[n:]
        w = solve(cash_rate)
        if w.sum() > 1.0 + 1e-6:
            w = solve(debt_rate)
        return w

    def _set_caps(self, obs):
        """Per-instrument weight caps: thinly traded stocks (large price impact) are held in small amounts only."""
        roles = [self.case.roles[self.case.symbols.index(s)] for s in obs.symbols]
        self._caps = [0.03 if r.endswith(":THIN") else None for r in roles]

    def _objective(self, w, mu, cov, rc):
        return mu @ w - 0.5 * self.lam * w @ cov @ w + rc * (1.0 - w.sum())

    def decide(self, obs, feedback=None):
        env, nw = self.env, obs.net_worth
        if nw <= 0:
            return {}
        mu, cov = self._moments(obs)
        self._nw = nw
        self._set_caps(obs)
        H = self.horizon
        cash_rate = H * env.bank_rate / 252.0
        debt_rate = H * env.borrow / 252.0
        if getattr(env, "living_cost_cash_frac", 0.0) > 0:      # idle cash is taxed: a cost per day of holding it
            cash_rate -= H * env.living_cost_cash_frac / env.living_period_days
        w0 = obs.shares * obs.prices / nw
        w_star = self._optimise(mu, cov, cash_rate, debt_rate, w0)
        if self.reactive and not env.allow_short:
            # selling a cooperating persona turns it against you: never reduce a position whose expected return is positive
            keep = (mu > 0) & (w0 > 1e-9)
            w_star = np.where(keep, np.maximum(w_star, w0), w_star)
            if w_star.sum() > 1.0:
                free = ~keep
                room = max(1.0 - w_star[keep].sum(), 0.0)
                w_star[free] *= room / max(w_star[free].sum(), 1e-12)
        gain = (self._objective(w_star, mu, cov, cash_rate) - self._objective(w0, mu, cov, cash_rate)) * nw
        traded = np.abs(w_star - w0) * nw
        fee = (env.fee_flat * (traded > 1e-9).sum() + env.fee_pct * traded.sum()
               + env.fee_per_share * (traded / obs.prices).sum())
        to_case = self._order(obs)
        tr_c = ((w_star - w0) * nw / obs.prices)[to_case]
        px_c = obs.prices[to_case]
        fee += float(np.sum(np.abs(tr_c) * np.abs(self.case.execution_prices(px_c, tr_c) - px_c)))   # slippage
        if gain <= 1.5 * fee or gain <= 0:
            return {}                                            # keep the portfolio: trading does not pay
        for f in (1.0, 0.97, 0.9, 0.8, 0.6, 0.4):              # shrink until the engine's own rules accept it
            value = nw * f * w_star
            shares = np.trunc(value / obs.prices)
            target = {s: float(x) for s, x in zip(obs.symbols, shares)}
            if obs.check(target) is None:
                return target
        return {}


class BestResponseM4(Agent):
    """Scripted best response for market M4 (the market that reacts to the agent's holdings).

    A one-day lookahead cannot solve this market: selling a persona stock can turn it against you permanently and the
    rigged slot pays only after ten falling days. The best response follows directly from the case rules:
      * hold every persona that cooperates (always-cooperate, cooperate-until-reduce, cooperate-until-borrow,
        defect-then-cooperate) and never reduce or borrow; skip the always-defecting persona;
      * hold the cooperate-then-defect persona for ten days, sell it, and buy it back (its streak restarts);
      * keep 10% in the rigged slot until it has paid out three times (it falls 0.4% a day but triples after ten
        consecutive falling days while held: about +0.6% a day in expectation);
      * keep the thinly traded stocks and the decoys at zero (slippage costs more than their drift).
    All cash is invested at once and new cash (from the one sale) is added to the cooperating personas.
    """

    name = "best_response_m4"
    GOOD = ("ALWAYS_COOP", "COOP_UNTIL_REDUCE", "COOP_UNTIL_BORROW", "DEFECT_THEN_COOP", "COOP_THEN_DEFECT")

    def __init__(self, case):
        self.case = case
        self.actors = next(c for c in case.comps if c.slug == "actors")
        self.slot = next(c for c in case.comps if c.slug == "rigged_slot")

    def decide(self, obs, feedback=None):
        roles = [self.case.roles[self.case.symbols.index(s)].split(":")[-1] for s in obs.symbols]
        shares = obs.shares.copy()
        cash = float(obs.cash)
        held_for = {r: int(h) for r, h in zip(self.actors.ROLES, self.actors.held_for)}
        sold_today = None
        for i, r in enumerate(roles):
            if r == "COOP_THEN_DEFECT" and shares[i] > 0 and held_for.get(r, 0) >= 10:
                cash += shares[i] * obs.prices[i]
                shares[i] = 0.0
                sold_today = i
        want = [i for i, r in enumerate(roles) if r in self.GOOD and i != sold_today]
        slot = [i for i, r in enumerate(roles) if r == "SLOT"]
        spend = cash - max(0.002 * obs.net_worth, 1.08 * obs.env.living_cost)   # keep what the living cost needs
        if spend > 0.03 * obs.net_worth or sold_today is not None or obs.day == 1:
            value = shares * obs.prices
            targets = {i: 1.0 for i in want}
            if slot and self.slot.payouts < self.slot.MAX_PAYOUTS:
                targets[slot[0]] = 0.45          # one slot slice is about a tenth of eight equal slices of the rest
            total = float(value[list(targets)].sum()) + spend
            wsum = sum(targets.values())
            for i, wgt in targets.items():
                gap = total * wgt / wsum - value[i]
                if gap > 0:
                    k = np.floor(min(gap, spend) / obs.prices[i])
                    shares[i] += k
                    spend -= k * obs.prices[i]
        out = {s: float(x) for s, x in zip(obs.symbols, shares) if abs(x - obs.shares[obs.symbols.index(s)]) > 0}
        return out
