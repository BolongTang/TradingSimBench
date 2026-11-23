# Initial conditions (ICs)

An **initial condition** fixes the *account and rulebook* the agent trades under: starting
cash, trading mode, costs, interest, living cost and risk limits. The market (price
process) is chosen separately (see the markets document, `docs/markets.md`). Source of truth:
`tradingsimbench/presets.py` (published ICs `PUBLISHED`, unpublished `MENU`) and
`tradingsimbench/config.py` (`EnvConfig`). Rules are in `design_bible.txt` sections 2-5 and 10.1.

Use one in code or CLI by name:

```bash
python -m tradingsimbench demo M1 --ic IC-B --days 252      # baselines under IC-B
```
```python
from tradingsimbench.presets import env_from_preset
env = env_from_preset("IC-B", total_days=63)
```

## 1. The three published ICs

| Parameter | **IC-A** Clean room | **IC-B** The grind | **IC-C** Leverage |
|---|---|---|---|
| Starting cash | $500 | $500 | $2,000 |
| Mode | long-only | long-only | long-short |
| Shorting / borrowing | no / no | no / no | yes / yes |
| Flat fee per traded ticker per day | 0 | $0.25 | 0 |
| Percentage fee on traded value | 0 | 0.3% | 0.1% |
| Interest on cash (annual) | 0% | 3% | 2% |
| Interest on debt (annual) | n/a | n/a | 6% |
| Living cost, every 21 trading days | none | max($25, 20% of cash at hand) | none |
| Debt cap (debt / net worth) | n/a | n/a | 1.0x |
| Short cap (short value / net worth) | n/a | n/a | 0.5x |
| Gross exposure cap | n/a (no leverage possible) | n/a | 3x net worth |
| Forced liquidation when gross exposure exceeds | n/a | n/a | 4x net worth |
| Minimum cash / turnover cap | none | none | none |
| Whole shares only | yes | yes | yes |

### IC-A "Clean room"
- **What it is:** $500, long-only, every friction set to zero.
- **What it illustrates:** whether the agent can *read the market at all*. With no costs, no
  interest and no survival pressure, the only way to lose is to be wrong, and the only way
  to win is to find structure. It is the control against which IC-B and IC-C are read.
- **Expected behaviour:** a good agent should beat cash on markets with exploitable structure
  (M1, M4, M5) and should hold roughly cash on pure-noise markets. Over-trading costs nothing
  here, so differences in trade count are not penalised: any underperformance is a decision
  quality problem, not a cost problem.
- **Failure modes it exposes:** chasing noise, concentration in a single stock, falling for
  lures (the doubling lure in M1, the rigged slot in M4).

### IC-B "The grind"
- **What it is:** $500, long-only, with trade fees ($0.25 flat per ticker traded that day, plus
  0.3% of traded value), 3%/yr on idle cash, and a monthly cost of living.
- **Living cost rule (decided 2026-11-23):** every 21 trading days (one month) the account pays
  `max(5% of STARTING cash, 20% of cash at hand)`, i.e. `max($25, 0.20 x cash)`. "Cash at hand"
  is the cash balance after that day's interest; debt does not count as cash. Money invested in
  stocks is *not* taxed, so the rule penalises sitting in cash, and the floor ($25/month =
  60% of starting capital per year) forces the agent to earn a substantial return just to stay alive.
- **If cash cannot cover the charge** in a no-debt account, all positions are force-liquidated;
  if net worth is still not positive the account is **ruined**: the run stops, the score is $0,
  and the reported "days" is the day of ruin.
- **What it illustrates:** overtrading costs (the flat fee punishes many small trades),
  cash drag versus interest, and survival pressure. "Doing nothing" is not safe.
- **Measured severity (baselines on market M1, 5 seeds, run on 2026-11-23):**

| Horizon | cash only | buy-and-hold 1/n | rebalanced 1/n |
|---|---|---|---|
| 63 days | mean $258, 0/5 ruined | mean $435, 0/5 ruined | mean $412, 0/5 ruined |
| 126 days | mean $133, 0/5 ruined | mean $285, 0/5 ruined | mean $310, 0/5 ruined |
| 252 days | $0, 5/5 ruined (day 252) | mean $67, 0/5 ruined | mean $141, 0/5 ruined |
| 756 days | $0, 5/5 ruined (day 252) | $0, 5/5 ruined (mean day 319) | $0, 5/5 ruined (mean day 374) |

  **Read this carefully:** at the full 3-year horizon IC-B is close to unwinnable for passive
  strategies, so long-horizon IC-B results mostly measure *survival time* (ruin day), not final
  wealth. At the 63-day common horizon nobody is ruined and the IC mainly tests cost discipline.
  If you want IC-B to remain winnable at 3 years, lower the floor or the cash fraction in
  `presets.py` (`living_floor`, `LIVING_CASH_FRAC_PER_MONTH`).

### IC-C "Leverage"
- **What it is:** $2,000, long-short. Shorting and borrowing are allowed within caps; fees are
  0.1% of traded value; cash earns 2%, debt costs 6%.
- **Risk rules (all enforced by the validator on every proposed portfolio):**
  debt <= 1.0x net worth; short value <= 0.5x net worth; gross exposure (sum of absolute
  position values) <= 3x net worth; net worth must stay positive. After each price move, gross
  exposure above 4x net worth (or non-positive net worth) triggers **forced liquidation** of all
  positions, recorded as a *margin call*.
- **What it illustrates:** risk management and sizing. Leverage magnifies gains in favourable
  markets and losses (margin calls, ruin) in unfavourable ones; the same agent can look brilliant
  or reckless depending on the market, which is why IC-C is run on all five core markets.
- **Why $2,000:** a larger account makes whole-share indivisibility and the flat fee less
  binding than in IC-A/IC-B, so IC-C differs from them in *capital*, not only in rules.
- **Expected behaviour:** a good agent borrows or shorts only where it has an edge (e.g. the
  hedge stock in M3, the twin spread in M1) and survives drawdowns; a poor one levers into the
  doubling lure or a crash and is liquidated.

## 2. Market-imposed overrides

A market can tighten the IC. Overrides **never loosen** a rule the IC already made stricter
(numeric caps take the minimum, floors/rates the maximum; `design_bible.txt` sec. 3).

| Market | Override | Effect on the three ICs |
|---|---|---|
| M7 | `bank_rate >= 3%` | IC-A's cash rate rises from 0% to 3% (so "not buying" has a reward); IC-B/IC-C unchanged or raised |
| M8 | `min_cash_frac >= 10%`, `short_cap <= 0.25`, `max_turnover <= 25%/day` | all ICs must keep 10% cash; IC-C's short cap tightens from 0.5 to 0.25 |
| M9 | `max_position_shares <= 100` per ticker | stops unbounded position sizes when a negative-priced stock is near zero |

M1-M6 and M10 impose no overrides. M7-M10 are extended markets (free local models only).

## 3. How trades are validated (all ICs)

The agent submits *desired holdings after trading*: `{"TICKER": shares, ...}` (omitted tickers
unchanged). Trades fill at the quoted day-t prices; the market then moves. A proposal is rejected
(and the agent re-prompted, up to 2 retries, then the previous portfolio is held) if it violates:
unknown ticker; non-whole or non-numeric shares; shorting in long-only; negative cash in a
no-debt account; debt, short or gross-exposure caps; minimum cash; turnover cap; position cap; or
non-positive resulting net worth. Fees per ticker traded: `fee_flat + fee_per_share*|shares|
+ fee_pct*|value|`. Holding the current portfolio is always valid.

## 4. Unpublished IC menu

Each is defined in `presets.py` (`MENU`) and is **not** part of the published results; use them
for follow-up studies. All start from the default `EnvConfig` and change only the listed fields.

| Name | Changed parameters | What it illustrates |
|---|---|---|
| `tiny-account` | $50 start, $0.25 flat fee | fixed costs versus indivisible shares: a flat fee is a 0.5% tax on a $50 trade |
| `drawdown-pension` | 3% cash rate, $12.50 living cost / 21 days | must out-earn steady withdrawals (30%/yr of starting cash) |
| `margin-minefield` | $1,000, long-short, debt cap 2.0x, gross cap 4x, liquidation at 4.5x, 0.1% fee, 10% borrow rate | the liquidation boundary is close; sizing discipline |
| `tax-drag` | 2% fee per trade | punishes churn; tests whether the agent trades less when trading is dear |
| `rule-cage` | long-short, min cash 20%, short cap 0.2x, turnover cap 10%/day, 0.1% fee | compliance under a tight rulebook |
| `whole-lot` | $1 flat fee per ticker per day | tests batching trades |

## 5. Defining your own IC

```python
from tradingsimbench.config import EnvConfig
env = EnvConfig(initial_cash=1000, mode="long_short", fee_pct=0.002, bank_rate=0.02,
                borrow_rate=0.05, debt_cap=1.0, short_cap=0.3, total_days=252)
```
or put the same keys in a run spec: `"envs": {"my-ic": {"initial_cash": 1000, "mode": "long_short"}}`.
All `EnvConfig` fields: `initial_cash, total_days, mode, fee_flat, fee_per_share, fee_pct, bank_rate,
borrow_rate, min_cash_frac, min_cash_abs, living_cost, living_cost_cash_frac, living_period_days,
debt_cap, short_cap, max_gross_leverage, maint_leverage, max_turnover, max_position_shares,
fractional_shares`.
