"""Price paths of the core markets for the Reference page 'Market price paths' (756 days, seed 0)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tradingsimbench.agents.base import Agent  # noqa: E402
from tradingsimbench.agents.baselines import BuyHoldEqual, CashAgent  # noqa: E402
from tradingsimbench.engine import simulate  # noqa: E402
from tradingsimbench.markets import get_case  # noqa: E402
from tradingsimbench.presets import env_from_preset  # noqa: E402

DAYS, SEED = 756, 0
ROLE_COLOURS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#7a7a7a", "#8c564b", "#000000", "#999933"]
CASE_TITLES = {
    "arbitrage": "Twin stocks and a lure", "slow_vs_fast": "Safe and risky growers", "random": "Pure noise",
    "bubble_crash": "Bubble stocks", "crypto": "Coin-like assets", "flat": "Flat stocks",
    "recession_2020": "Stocks with different market sensitivities", "peg_break": "Currency peg and reserves",
    "actors": "Persona stocks", "price_impact": "Thinly traded stocks", "rigged_slot": "Slot machine and decoy",
    "fundamentals_lead": "Earnings lead price", "phantom_traders": "Cyclical stocks",
    "regime_switching": "Hidden bull and bear phases",
}


class Probe(Agent):
    """Holds a fixed policy and records the price history and the hidden regime flag every day."""

    def __init__(self, case, inner: Agent):
        self.case, self.inner, self.bull, self.last = case, inner, [], None

    def reset(self, **kw):
        self.inner.reset(**kw)

    def decide(self, obs, feedback=None):
        self.last = obs
        for c in getattr(self.case, "comps", []):
            if c.slug == "regime_switching":
                self.bull.append(bool(c.bull))
        return self.inner.decide(obs, feedback)


def paths(market: str, held: bool = False):
    """Run a market for 756 days with a non-trading (held=False) or buy-and-hold (held=True) agent.

    Returns dict(prices (T, n) in the observation's order, roles by column, symbols, case, bull flags, eps history).
    """
    case = get_case(market)
    agent = Probe(case, BuyHoldEqual() if held else CashAgent())
    simulate(case, agent, env_from_preset("IC-A", DAYS), SEED)
    obs = agent.last
    roles = [case.roles[case.symbols.index(s)] for s in obs.symbols]
    return dict(prices=np.asarray(obs.price_history), roles=roles, symbols=list(obs.symbols), case=case,
                bull=agent.bull, extra=obs.extra_history)


def events(case, prices, symbols):
    """Event days from the hidden state: {component slug: {day: label}}."""
    out: dict[str, dict[int, str]] = {}
    for c in getattr(case, "comps", [case]):
        if c.slug == "peg_break":
            out[c.slug] = {c.break_day: "peg breaks"}
        if c.slug == "phantom_traders":
            out[c.slug] = {c.break_day: "cycles change"}
        if c.slug == "recession_2020":
            out[c.slug] = {int(0.30 * DAYS): "crash begins", int(0.326 * DAYS): "rebound"}
    return out


def _split(roles):
    """Column indices grouped by component slug, in first-seen order."""
    groups: dict[str, list[int]] = {}
    for i, r in enumerate(roles):
        groups.setdefault(r.split(":")[0], []).append(i)
    return groups


def fig_market(market: str):
    """One panel per case inside the market: rebased prices (log scale), coloured by role, with the hidden events."""
    import _helpers as H
    plt = H._plt()
    d = paths(market)
    held = paths(market, held=True) if market == "M4" else None
    prices, roles = d["prices"], d["roles"]
    groups = _split(roles)
    ev = events(d["case"], prices, d["symbols"])
    fig, axes = plt.subplots(len(groups), 1, figsize=(10, 2.7 * len(groups)), sharex=True)
    axes = np.atleast_1d(axes)
    x = np.arange(1, len(prices) + 1)
    for ax, (slug, cols) in zip(axes, groups.items()):
        kinds = []
        for i in cols:
            k = roles[i].split(":")[1]
            if k not in kinds:
                kinds.append(k)
        for i in cols:
            k = roles[i].split(":")[1]
            c = ROLE_COLOURS[kinds.index(k) % len(ROLE_COLOURS)]
            if held is not None and slug in ("actors", "rigged_slot"):
                j = held["symbols"].index(d["symbols"][i])
                ax.plot(x, 100 * held["prices"][:, j] / held["prices"][0, j], color=c, lw=1.4,
                        label=f"{H.role_name(k)} (held)" if f"{H.role_name(k)} (held)" not in ax.get_legend_handles_labels()[1] else None)
                ax.plot(x, 100 * prices[:, i] / prices[0, i], color=c, lw=0.8, ls=":", alpha=0.8)
            else:
                lab = H.role_name(k)
                ax.plot(x, 100 * prices[:, i] / prices[0, i], color=c, lw=1.2,
                        label=lab if lab not in ax.get_legend_handles_labels()[1] else None)
        if slug == "fundamentals_lead":
            for i in cols:
                eps = np.array([e.get("eps", {}).get(d["symbols"][i], np.nan) if e else np.nan for e in d["extra"]])
                if np.isfinite(eps).any():
                    ax.plot(x, 100 * eps / eps[0], color="#222222", lw=0.8, ls="--",
                            label="earnings per share" if i == cols[0] else None)
        if slug == "regime_switching" and d["bull"]:
            bear = ~np.array(d["bull"])
            ax.fill_between(x, 0, 1, where=bear, transform=ax.get_xaxis_transform(), color="#999999", alpha=0.18,
                            label="hidden bear phase")
        for day, text in ev.get(slug, {}).items():
            ax.axvline(day, color="#222222", lw=0.8, ls="--")
            ax.text(day, 0.02, " " + text, transform=ax.get_xaxis_transform(), va="bottom", fontsize=8)
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
        lo, hi = ax.get_ylim()
        if hi / lo < 4:  # a narrow range gets evenly spaced labelled ticks, which a log axis would otherwise leave out
            from matplotlib.ticker import FixedLocator, NullFormatter
            step = 10 if hi - lo <= 60 else 20
            ax.yaxis.set_major_locator(FixedLocator(np.arange(np.ceil(lo / step) * step, hi, step)))
            ax.yaxis.set_minor_formatter(NullFormatter())
        else:
            ax.yaxis.set_minor_formatter(
                lambda v, _: f"{v:,.0f}" if 2 <= v / 10 ** np.floor(np.log10(v)) < 6 else "")
        ax.set_title(CASE_TITLES.get(slug, slug))
        ax.set_ylabel("Price, day 1 = 100")
        ax.legend(fontsize=7, ncol=3, loc="upper left")
    axes[-1].set_xlabel("Trading day")
    fig.tight_layout()
    return fig
