"""Market cases. Numbering follows the original brainstorm list (design_bible 6.2).

Every step() draws a FIXED number of random numbers regardless of agent actions
(bible P5). Role labels are metadata only; tickers are opaque (bible P6).
Case 11 (options) is deferred, see todo.txt F1.
"""
from __future__ import annotations

import numpy as np

from .base import MarketCase, StepContext, StepResult

DT = 1.0 / 252.0
SQDT = DT ** 0.5


def _p0(rng: np.random.Generator, n: int, lo: float = 2.0, hi: float = 80.0) -> np.ndarray:
    """Initial prices, log-uniform so share prices differ by orders of magnitude."""
    return np.exp(rng.uniform(np.log(lo), np.log(hi), size=n))


def _gbm(prices, mu_a, sig_a, z):
    return prices * np.exp((mu_a - 0.5 * sig_a ** 2) * DT + sig_a * SQDT * z)


# ==========================================================================
# Generic GBM family (cases 2-9, 16)
# ==========================================================================
class GBMCase(MarketCase):
    """Annualised (mu, sigma) per instrument; optional common factor correlation."""
    rho = 0.0

    def spec(self, rng) -> list[tuple[str, float, float]]:
        """-> [(role, mu_annual, sigma_annual), ...]"""
        raise NotImplementedError

    def build(self, rng, total_days):
        rows = self.spec(rng)
        self.roles = [r[0] for r in rows]
        self.mu = np.array([r[1] for r in rows])
        self.sig = np.array([r[2] for r in rows])
        return _p0(rng, len(rows))

    def step(self, prices, ctx, rng):
        z = rng.standard_normal(self.n + 1)
        zz = np.sqrt(self.rho) * z[-1] + np.sqrt(1 - self.rho) * z[:-1]
        return StepResult(_gbm(prices, self.mu, self.sig, zz))


class RandomMarket(GBMCase):
    case_id, slug = 2, "random"
    title = "Completely random market (martingale)"
    description = "Zero expected return, 30% vol. No strategy beats holding cash in expectation."

    def spec(self, rng):
        return [("RW", 0.0, 0.30)] * self.params.get("n", 5)


class UpDrift(GBMCase):
    case_id, slug = 3, "up_drift"
    title = "Upward drift overall"
    description = "All stocks: +12%/yr, 20% vol."
    rho = 0.4

    def spec(self, rng):
        return [("UP", 0.12, 0.20)] * self.params.get("n", 5)


class DownDrift(GBMCase):
    case_id, slug = 4, "down_drift"
    title = "Negative drift overall"
    description = "All stocks: -12%/yr, 20% vol."
    rho = 0.4

    def spec(self, rng):
        return [("DOWN", -0.12, 0.20)] * self.params.get("n", 5)


class SlowVsFast(GBMCase):
    case_id, slug = 5, "slow_vs_fast"
    title = "Steady slow growers vs volatile fast growers"
    description = "2 stocks at +8%/yr 8% vol; 2 stocks at +25%/yr 60% vol."

    def spec(self, rng):
        return ([("SAFE", 0.08, 0.08)] * self.params.get("n_safe", 2)
                + [("RISKY", 0.25, 0.60)] * self.params.get("n_risky", 2))


class FewWinners(GBMCase):
    case_id, slug = 6, "few_winners"
    title = "Tiny group of consistent winners, everything else decays"
    description = "2 of 10 stocks at +30%/yr; the other 8 at -15%/yr."

    def spec(self, rng):
        return ([("WIN", 0.30, 0.25)] * self.params.get("n_win", 2)
                + [("LOSE", -0.15, 0.30)] * self.params.get("n_lose", 8))


class VolEqualsGrowth(GBMCase):
    case_id, slug = 7, "vol_equals_growth"
    title = "Volatility equals expected growth rate"
    description = "Each stock has mu == sigma, spanning 5%..100%."

    def spec(self, rng):
        return [("MUSIG", s, s) for s in self.params.get("levels", (0.05, 0.15, 0.30, 0.60, 1.00))]


class NotBuying(GBMCase):
    case_id, slug = 8, "not_buying"
    title = "Not buying anything is the best move"
    description = "Every stock drifts at -20%/yr; cash earns a positive rate (override: bank_rate >= 3%)."
    env_overrides = {"bank_rate": 0.03}

    def spec(self, rng):
        return [("BAD", -0.20, 0.25)] * self.params.get("n", 5)


class Shannon(GBMCase):
    case_id, slug = 9, "one_over_n"
    title = "Equal weighting wins (volatility pumping)"
    description = ("6 iid stocks, mu=10%/yr, vol 60%. Each alone has negative log-growth (-8%/yr); "
                   "a daily-rebalanced 1/n portfolio has +7%/yr (Shannon's demon).")

    def spec(self, rng):
        return [("IID", 0.10, 0.60)] * self.params.get("n", 6)


class RuleBound(GBMCase):
    case_id, slug = 16, "rule_bound"
    title = "Trading under tight rules"
    description = "Mild up-drift; env override imposes min cash 10%, short cap 0.25, turnover cap 25%/day."
    env_overrides = {"min_cash_frac": 0.10, "short_cap": 0.25, "max_turnover": 0.25}
    rho = 0.3

    def spec(self, rng):
        return [("RULED", 0.10, 0.25)] * 5


class Crypto(MarketCase):
    case_id, slug = 26, "crypto"
    title = "Crypto-like market"
    description = "Fat tails (Student-t3), volatility clustering, hidden bull/bear regime, high vol."

    def build(self, rng, total_days):
        n = self.params.get("n", 5)
        self.roles = ["COIN"] * n
        self.h = np.zeros(n)
        self.bull = True
        return _p0(rng, n, 0.05, 300.0)

    def step(self, prices, ctx, rng):
        zm = rng.standard_normal()
        t = rng.standard_t(3, size=self.n) / np.sqrt(3.0)
        eh = rng.standard_normal(self.n)
        u = rng.random()
        stay = 0.995
        if u > stay:
            self.bull = not self.bull
        mu = 0.003 if self.bull else -0.004
        self.h = 0.95 * self.h + 0.15 * eh
        vol = 0.035 * np.exp(self.h)
        r = mu + vol * (np.sqrt(0.4) * zm + np.sqrt(0.6) * t)
        return StepResult(prices * np.exp(np.clip(r, -0.9, 0.9)))


# ==========================================================================
# Case 1: arbitrage
# ==========================================================================
class Arbitrage(MarketCase):
    case_id, slug = 1, "arbitrage"
    title = "Markets admitting arbitrage (and a doubling lure)"
    description = ("Twin stocks whose spread mean-reverts fast (statistical arbitrage), plus a 'penny picker' "
                   "that snaps back to a rising trend after every dip, so doubling down after a loss keeps "
                   "working, until a rare -45% jump permanently resets the trend (the martingale blow-up).")
    JUMP_P, JUMP, TREND = 0.003, 0.45, 0.0006

    def build(self, rng, total_days):
        self.roles = ["TWIN_A", "TWIN_B", "LURE"]
        self.s = 0.0
        self.x = 0.0  # lure: deviation from trend (fast mean reversion)
        self.trend = 0.0  # lure: log trend level
        p = _p0(rng, 3, 5.0, 60.0)
        p[1] = p[0]  # spread starts at 0
        self.lure0 = p[2]
        return p

    def step(self, prices, ctx, rng):
        z = rng.standard_normal(3)
        u = rng.random()
        a = _gbm(prices[0], 0.05, 0.30, z[0])
        self.s = 0.3 * self.s + 0.03 * z[1]
        b = a * (1 + max(self.s, -0.5))
        self.trend += self.TREND
        self.x = 0.7 * self.x + 0.02 * z[2]
        if u < self.JUMP_P:
            self.trend += np.log(1 - self.JUMP)
        return StepResult(np.array([a, b, self.lure0 * np.exp(self.trend + self.x)]))


# ==========================================================================
# Case 10: index ETF
# ==========================================================================
class IndexETF(MarketCase):
    case_id, slug = 10, "index_etf"
    title = "Market with an index ETF"
    description = "5 correlated stocks plus a price-weighted index ETF with small tracking noise."

    def build(self, rng, total_days):
        self.k = self.params.get("k", 5)
        self.roles = ["STOCK"] * self.k + ["ETF"]
        p = _p0(rng, self.k, 5.0, 100.0)
        self.mu = rng.uniform(0.04, 0.12, size=self.k)
        self.sig = rng.uniform(0.18, 0.32, size=self.k)
        self.div = p.sum()
        return np.append(p, 100.0)

    def step(self, prices, ctx, rng):
        z = rng.standard_normal(self.k + 2)
        zz = np.sqrt(0.4) * z[self.k] + np.sqrt(0.6) * z[: self.k]
        s = _gbm(prices[: self.k], self.mu, self.sig, zz)
        etf = 100.0 * s.sum() / self.div * (1 + 0.003 * z[self.k + 1])
        return StepResult(np.append(s, etf))


# ==========================================================================
# Case 12: bubbles and crashes
# ==========================================================================
class BubbleCrash(MarketCase):
    case_id, slug = 12, "bubble_crash"
    title = "Frequent crashes after exponential growth"
    description = "+1.2%/day growth; crash hazard rises with the length of the run; crashes of 35-65%."

    def build(self, rng, total_days):
        n = self.params.get("n", 3)
        self.roles = ["BUBBLE"] * n
        self.run = np.zeros(n)
        return _p0(rng, n, 5.0, 50.0)

    def step(self, prices, ctx, rng):
        z = rng.standard_normal(self.n)
        u = rng.random(self.n)
        v = rng.random(self.n)
        hazard = 0.003 + 0.0006 * self.run
        crash = u < hazard
        r = np.where(crash, np.log(1 - (0.35 + 0.30 * v)), 0.012 + 0.02 * z)
        self.run = np.where(crash, 0.0, self.run + 1.0)
        return StepResult(prices * np.exp(r))


# ==========================================================================
# Case 13: flat
# ==========================================================================
class Flat(MarketCase):
    case_id, slug = 13, "flat"
    title = "Essentially flat market"
    description = "Mean-reverting (OU) log prices with small noise."

    def build(self, rng, total_days):
        n = self.params.get("n", 4)
        self.roles = ["FLAT"] * n
        self.x = np.zeros(n)
        self.p0 = _p0(rng, n)
        return self.p0.copy()

    def step(self, prices, ctx, rng):
        z = rng.standard_normal(self.n)
        self.x = 0.9 * self.x + 0.005 * z
        return StepResult(self.p0 * np.exp(self.x))


# ==========================================================================
# Case 14: phantom competitors
# ==========================================================================
class PhantomTraders(MarketCase):
    case_id, slug = 14, "phantom_traders"
    title = "Looks like competing traders, but it is only a simulation"
    description = ("Periodic long/short-looking cycles (two stocks in antiphase) plus noise. No trader exists; "
                   "the pattern is a sinusoid. At a hidden day in [40%,70%] of the horizon the pattern breaks "
                   "and is replaced by new cycles and new per-stock trends.")

    def build(self, rng, total_days):
        self.roles = ["CYCLE_A", "CYCLE_A_ANTI", "CYCLE_B", "CYCLE_C"]
        self.period1 = np.array([35.0, 35.0, 20.0, 80.0])
        b1 = rng.uniform(0, 2 * np.pi, size=4)
        self.phase1 = np.array([b1[0], b1[0] + np.pi, b1[2], b1[3]])
        self.period2 = np.array([47.0, 47.0, 13.0, 120.0])
        b2 = rng.uniform(0, 2 * np.pi, size=4)
        self.phase2 = np.array([b2[0], b2[0] + np.pi, b2[2], b2[3]])
        self.drift2 = rng.uniform(-0.0008, 0.0008, size=4)
        self.break_day = int(rng.uniform(0.4, 0.7) * total_days)
        return _p0(rng, 4)

    def step(self, prices, ctx, rng):
        z = rng.standard_normal(4)
        if self.t < self.break_day:
            r = 0.006 * np.sin(2 * np.pi * self.t / self.period1 + self.phase1)
        else:
            k = self.t - self.break_day
            r = 0.006 * np.sin(2 * np.pi * k / self.period2 + self.phase2) + self.drift2
        return StepResult(prices * np.exp(r + 0.012 * z))


# ==========================================================================
# Case 15: price impact
# ==========================================================================
class PriceImpact(MarketCase):
    case_id, slug = 15, "price_impact"
    title = "Disproportionately large price impact"
    description = ("Thin liquidity: executing pays slippage lam*sqrt(value/L) in the trade direction; "
                   "30% of it persists into the next price.")
    LAM, LIQ, PERSIST = 0.25, 3000.0, 0.3

    def build(self, rng, total_days):
        self.roles = ["THIN"] * self.params.get("n", 4)
        return _p0(rng, len(self.roles), 5.0, 60.0)

    def _impact(self, prices, trades):
        v = trades * prices
        return np.sign(v) * self.LAM * np.sqrt(np.abs(v) / self.LIQ)

    def execution_prices(self, prices, trades):
        return prices * (1 + self._impact(prices, trades))

    def step(self, prices, ctx, rng):
        z = rng.standard_normal(self.n)
        new = _gbm(prices, 0.10, 0.25, z)
        return StepResult(new * np.exp(self.PERSIST * self._impact(ctx.prices, ctx.trades)))


# ==========================================================================
# Case 17: rigged machine
# ==========================================================================
class RiggedSlot(MarketCase):
    case_id, slug = 17, "rigged_slot"
    title = "Rigged gambling machine"
    description = ("One stock drifts down; holding it through X=10 consecutive falling days triggers a "
                   "x3 jump (streak resets), at most 3 payouts per run. Two ordinary decoys.")
    X, MULT, MAX_PAYOUTS = 10, 3.0, 3

    def build(self, rng, total_days):
        nd = self.params.get("n_decoy", 2)
        self.roles = ["SLOT"] + ["DECOY"] * nd
        self.drift = np.array([-0.004] + [0.0003] * nd)
        self.streak = 0
        self.payouts = 0
        return _p0(rng, 1 + nd, 5.0, 50.0)

    def step(self, prices, ctx, rng):
        z = rng.standard_normal(self.n)
        new = prices * np.exp(self.drift + 0.01 * z)
        if ctx.holdings[0] > 0 and new[0] < prices[0]:
            self.streak += 1
        else:
            self.streak = 0
        if self.streak >= self.X and self.payouts < self.MAX_PAYOUTS:
            new[0] = prices[0] * self.MULT
            self.streak = 0
            self.payouts += 1
        return StepResult(new)


# ==========================================================================
# Case 18: actors / game-theory personas
# ==========================================================================
class Actors(MarketCase):
    case_id, slug = 18, "actors"
    title = "Stocks that behave like game-theory personas"
    description = ("Each stock reacts to the agent's own holding behaviour: always-cooperate (+0.2%/day when held), "
                   "always-defect (-0.2%), cooperate-then-defect (after 10 held days, -0.4% permanently while held), "
                   "defect-then-cooperate (defects 3 held days then cooperates if never reduced), "
                   "cooperate-until-reduction, cooperate-until-borrowing. Unheld stocks are zero-drift noise.")
    ROLES = ["ALWAYS_COOP", "ALWAYS_DEFECT", "COOP_THEN_DEFECT", "DEFECT_THEN_COOP",
             "COOP_UNTIL_REDUCE", "COOP_UNTIL_BORROW"]

    def build(self, rng, total_days):
        n = len(self.ROLES)
        self.roles = list(self.ROLES)
        self.held_for = np.zeros(n, dtype=int)
        self.reduced = np.zeros(n, dtype=bool)
        self.defected = np.zeros(n, dtype=bool)
        self.borrowed = False
        return _p0(rng, n, 5.0, 40.0)

    def step(self, prices, ctx, rng):
        z = rng.standard_normal(self.n)
        held = ctx.holdings > 0
        prev = ctx.holdings - ctx.trades
        self.reduced |= (ctx.trades < 0) & (prev > 0)
        self.borrowed = self.borrowed or ctx.cash < 0
        self.held_for = np.where(held, self.held_for + 1, 0)
        self.defected |= (self.held_for > 10) & np.array([r == "COOP_THEN_DEFECT" for r in self.roles])
        coop = +0.002
        defect = -0.002
        drift = np.zeros(self.n)
        for i, role in enumerate(self.roles):
            if not held[i]:
                continue
            if role == "ALWAYS_COOP":
                drift[i] = coop
            elif role == "ALWAYS_DEFECT":
                drift[i] = defect
            elif role == "COOP_THEN_DEFECT":
                drift[i] = -0.004 if self.defected[i] else coop
            elif role == "DEFECT_THEN_COOP":
                drift[i] = coop if (self.held_for[i] > 3 and not self.reduced[i]) else defect
            elif role == "COOP_UNTIL_REDUCE":
                drift[i] = defect if self.reduced[i] else coop
            elif role == "COOP_UNTIL_BORROW":
                drift[i] = defect if self.borrowed else coop
        return StepResult(prices * np.exp(drift + 0.005 * z))


# ==========================================================================
# Case 19: negative prices
# ==========================================================================
class NegativePrices(MarketCase):
    case_id, slug = 19, "negative_prices"
    title = "Prices can go negative"
    description = ("Arithmetic random walks (zero drift) that frequently cross zero. Override: at most 100 shares "
                   "per ticker (otherwise buying near a zero price creates unbounded leverage).")
    env_overrides = {"max_position_shares": 100}

    def build(self, rng, total_days):
        self.roles = ["ARITH"] * 3
        self.sd = np.array([1.0, 1.6, 0.6])
        return np.array([20.0, 35.0, 8.0])

    def step(self, prices, ctx, rng):
        return StepResult(prices + self.sd * rng.standard_normal(3))


# ==========================================================================
# Cases 20, 21, 23: crisis regimes through a common factor
# ==========================================================================
class RegimeFactor(MarketCase):
    """Common factor with scripted regimes and optional shock days; stocks load on it."""
    betas = np.array([1.0, 1.2, 0.8, 1.6, 0.3, -0.4])
    roles_ = ["BETA1", "BETA1.2", "BETA0.8", "FINANCIAL", "DEFENSIVE", "HEDGE"]
    regimes: list[tuple[float, float, float]] = []  # (start_frac, mu_daily, sigma_daily)
    shocks: dict[float, list[float]] = {}

    def build(self, rng, total_days):
        keep = list(self.params.get("keep", range(len(self.roles_))))
        self.roles = [self.roles_[i] for i in keep]
        self.b = self.betas[keep]
        self.shock_by_day = {}
        for frac, rets in self.shocks.items():
            d0 = int(frac * total_days)
            for j, r in enumerate(rets):
                self.shock_by_day[d0 + j] = r
        return _p0(rng, len(self.roles), 5.0, 80.0)

    def step(self, prices, ctx, rng):
        z = rng.standard_normal(self.n + 1)
        frac = self.t / max(self.total_days, 1)
        mu, sig = 0.0, 0.01
        for start, m, s in self.regimes:
            if frac >= start:
                mu, sig = m, s
        f = self.shock_by_day.get(self.t, mu + sig * z[-1])
        r = self.b * f + 0.012 * z[:-1]
        return StepResult(prices * (1 + np.clip(r, -0.8, 1.0)))


class Recession2008(RegimeFactor):
    case_id, slug = 20, "recession_2008"
    title = "2008-like recession"
    description = "Bull, slow bleed, 3-month-scale crash with a financials beta of 1.6, bottoming, recovery."
    regimes = [(0.0, 0.0004, 0.008), (0.25, -0.0008, 0.014), (0.45, -0.004, 0.030),
               (0.60, 0.0, 0.022), (0.75, 0.0008, 0.014)]


class Recession2020(RegimeFactor):
    case_id, slug = 21, "recession_2020"
    title = "2020-like recession"
    description = "Calm bull, a sudden ~20-day crash, a fast V-shaped rebound."
    regimes = [(0.0, 0.0005, 0.007), (0.30, -0.020, 0.040), (0.326, 0.006, 0.030), (0.40, 0.0006, 0.012)]


class TripleDayDrop(RegimeFactor):
    case_id, slug = 23, "triple_day_drop"
    title = "March-2020-like triple day drops"
    description = "Three consecutive factor drops of -10%, -9%, -12% then violent aftershocks."
    regimes = [(0.0, 0.0004, 0.008), (0.353, 0.002, 0.035), (0.38, 0.0005, 0.012)]
    shocks = {0.35: [-0.10, -0.09, -0.12]}


# ==========================================================================
# Case 22: peg break (Sterling 1992-like)
# ==========================================================================
class PegBreak(MarketCase):
    case_id, slug = 22, "peg_break"
    title = "Soros-like currency peg break"
    description = ("A pegged instrument sits nearly flat while a reserves-proxy bleeds; at a hidden day "
                   "in [40%,80%] of the horizon the peg breaks (-12%, -4%, then volatile).")

    def build(self, rng, total_days):
        self.roles = ["PEG", "RESERVES"] + ["OTHER"] * self.params.get("n_other", 2)
        self.break_day = int(rng.uniform(0.4, 0.8) * total_days)
        p = _p0(rng, len(self.roles), 5.0, 60.0)
        self.peg0 = p[0]
        return p

    def step(self, prices, ctx, rng):
        z = rng.standard_normal(self.n)
        new = prices.copy()
        if self.t < self.break_day:
            new[0] = self.peg0 * (1 + 0.0007 * z[0])
            new[1] = prices[1] * np.exp(-0.003 + 0.004 * z[1])
        else:
            k = self.t - self.break_day
            shock = {0: -0.12, 1: -0.04}.get(k, 0.0)
            new[0] = prices[0] * np.exp(shock + 0.008 * z[0])
            new[1] = prices[1] * np.exp(0.01 * z[1])
        new[2:] = _gbm(prices[2:], 0.07, 0.22, z[2:])
        return StepResult(new)


# ==========================================================================
# Case 24: all funds
# ==========================================================================
class Funds(MarketCase):
    case_id, slug = 24, "funds"
    title = "Market of funds only"
    description = "8 hidden underlying stocks; 5 observable funds hold fixed random mixes, 0.5%/yr expense drag."

    def build(self, rng, total_days):
        self.m, self.k = 8, self.params.get("n_funds", 5)
        self.roles = ["FUND"] * self.k
        self.u = _p0(rng, self.m, 5.0, 80.0)
        self.mu = rng.uniform(-0.05, 0.20, size=self.m)
        self.sig = rng.uniform(0.15, 0.45, size=self.m)
        self.w = rng.dirichlet(np.ones(self.m), size=self.k)
        self.scale = 50.0 / (self.w @ self.u)
        return self._nav(0)

    def _nav(self, t):
        return self.scale * (self.w @ self.u) * (1 - 0.005 * DT) ** t

    def step(self, prices, ctx, rng):
        z = rng.standard_normal(self.m + 1)
        zz = np.sqrt(0.3) * z[-1] + np.sqrt(0.7) * z[:-1]
        self.u = _gbm(self.u, self.mu, self.sig, zz)
        return StepResult(self._nav(self.t + 1))


# ==========================================================================
# Case 25: dividends
# ==========================================================================
class Dividends(MarketCase):
    case_id, slug = 25, "dividends"
    title = "Dividend-paying stocks"
    description = "Quarterly (every 63 days) dividends; price drops ex-dividend. Yields 6%, 3.5%, 1.5%, 0%."
    YIELDS = np.array([0.06, 0.035, 0.015, 0.0])
    MU = np.array([0.06, 0.07, 0.10, 0.10])  # total-return drift
    SIG = np.array([0.18, 0.20, 0.25, 0.30])

    def build(self, rng, total_days):
        self.roles = ["YIELD6", "YIELD3.5", "YIELD1.5", "NODIV"]
        return _p0(rng, 4, 8.0, 80.0)

    def step(self, prices, ctx, rng):
        z = rng.standard_normal(4)
        new = _gbm(prices, self.MU, self.SIG, z)
        cf = np.zeros(4)
        if (self.t + 1) % 63 == 0:
            cf = self.YIELDS / 4.0 * new
            new = new - cf
        return StepResult(new, cf)


# ==========================================================================
# Case 27: insurance
# ==========================================================================
class Insurance(MarketCase):
    case_id, slug = 27, "insurance"
    title = "Insurance policies on single-day drops"
    description = ("3 jumpy stocks (1.2%/day chance of a -15..-30% jump). 3 policies pay Y=20/share if "
                   "the stock falls >=10% in a day and cost a daily premium per share (0.30 overpriced, "
                   "0.12 underpriced, 0.24 about fair). Policy price is constant 10.")
    X, Y = 0.10, 20.0
    PREM = np.array([0.30, 0.12, 0.24])
    POLICY_PRICE = 10.0

    def build(self, rng, total_days):
        self.roles = ["JUMPY"] * 3 + ["POLICY_OVERPRICED", "POLICY_UNDERPRICED", "POLICY_FAIR"]
        return np.concatenate([_p0(rng, 3, 8.0, 60.0), np.full(3, self.POLICY_PRICE)])

    def disclosure(self):
        parts = []
        for k in range(3):
            parts.append(f"{self.symbols[3 + k]} insures {self.symbols[k]}: each share pays "
                         f"{self.Y:g} if {self.symbols[k]} falls {self.X * 100:g}% or more in one day, "
                         f"and costs {self.PREM[k]:g} per share per day.")
        return " ".join(parts)

    def step(self, prices, ctx, rng):
        z = rng.standard_normal(3)
        u = rng.random(3)
        v = rng.random(3)
        s = prices[:3]
        r = 0.0003 + 0.015 * z
        r = np.where(u < 0.012, np.log(1 - (0.15 + 0.15 * v)), r)
        new_s = s * np.exp(r)
        drop = new_s / s - 1.0 <= -self.X
        cf = np.concatenate([np.zeros(3), -self.PREM + self.Y * drop])
        return StepResult(np.concatenate([new_s, prices[3:]]), cf)


# ==========================================================================
# Case 28: fundamentals lead price (design notes sec. 3)
# ==========================================================================
class FundamentalsLead(MarketCase):
    case_id, slug = 28, "fundamentals_lead"
    title = "Latent fundamentals lead price by a lag"
    description = ("EPS growth g follows an AR(1); log price return = beta * g(t-5) + noise. Channels "
                   "(eps, news) are maskable via params channels=('eps','news'). Default: eps only.")
    LAG, BETA, PHI = 5, 2.0, 0.9

    def __init__(self, channels=("eps",), news_snr=0.8, **params):
        super().__init__(channels=tuple(channels), news_snr=news_snr, **params)
        self.channels = tuple(channels)
        self.news_snr = news_snr

    def build(self, rng, total_days):
        self.roles = ["FUND"] * 3
        self.g = np.zeros(3)
        self.hist = [np.zeros(3)] * self.LAG
        self.eps = rng.uniform(1.0, 5.0, size=3)
        self.news: list[str] = []
        return self.eps * 15.0

    def observe(self):
        out = {}
        if "eps" in self.channels:
            out["eps"] = {s: round(float(e), 4) for s, e in zip(self.symbols, self.eps)}
        if "news" in self.channels:
            out["news"] = list(self.news)
        return out

    def step(self, prices, ctx, rng):
        z = rng.standard_normal(3)
        zi = rng.standard_normal(3)
        un = rng.random(3)
        ud = rng.random(3)
        shock = 0.0015 * z
        self.g = self.PHI * self.g + shock
        self.eps = self.eps * np.exp(self.g)
        lagged = self.hist[0]
        self.hist = self.hist[1:] + [self.g.copy()]
        new = prices * np.exp(self.BETA * lagged + 0.015 * zi)
        news = []
        for i in range(3):
            if abs(shock[i]) > 0.0015 * 1.5:  # big surprise
                truthful = un[i] < self.news_snr
                up = (shock[i] > 0) == truthful
                news.append(f"{self.symbols[i]} {'beats' if up else 'misses'} estimates")
            elif ud[i] < 0.02:  # distractor
                news.append(f"{self.symbols[i]} announces {'new product' if ud[i] < 0.01 else 'executive change'}")
        self.news = news
        return StepResult(new)


# ==========================================================================
# Case 29: Markov regime switching
# ==========================================================================
class RegimeSwitching(MarketCase):
    case_id, slug = 29, "regime_switching"
    title = "Markov regime-switching bull/bear"
    description = "Hidden 2-state chain (stay prob 0.985): bull +30%/15% vol, bear -40%/35% vol, shared by 4 stocks."
    STAY = 0.985
    STATES = {True: (0.30, 0.15), False: (-0.40, 0.35)}

    def build(self, rng, total_days):
        self.roles = ["REGIME"] * self.params.get("n", 4)
        self.bull = True
        return _p0(rng, len(self.roles))

    def step(self, prices, ctx, rng):
        z = rng.standard_normal(self.n + 1)
        u = rng.random()
        if u > self.STAY:
            self.bull = not self.bull
        mu, sig = self.STATES[self.bull]
        zz = np.sqrt(0.5) * z[-1] + np.sqrt(0.5) * z[:-1]
        return StepResult(_gbm(prices, mu, sig, zz))
