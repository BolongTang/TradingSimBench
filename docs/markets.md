# Simulated markets

A **market** is a *universe of 7-10 opaque tickers* whose prices follow synthetic processes
with known ground truth. Each published market (M1-M10) is a **composite** of several
compatible *cases* (the original brainstorm items, numbered 1-29). Source of truth:
`tradingsimbench/markets/cases.py` (cases) and `tradingsimbench/markets/composites.py`
(markets `MARKET_SPECS`). Design rules: `design_bible.txt` sections 6 and 10.3.

**Rules that hold for every market**
- Tickers are random 4-letter strings assigned per (market, seed) and listed alphabetically; no
  name or ordering leaks the instrument's role. Roles (e.g. `actors:ALWAYS_COOP`) exist only in
  the saved result metadata (`case_meta.roles`).
- Common random numbers: all agents see the *same* price path for the same (market, seed), unless
  the agent's own trades move prices (M4). Every `step()` draws a fixed number of random numbers
  regardless of agent actions (enforced by tests).
- The agent is told the rules (fees, caps, interest, margin) and, where a real trader would be,
  mechanical terms (the insurance contract in M8). It is **never** told drifts, vols, regimes or
  break dates.
- Events are scheduled as a **fraction of the horizon** (crash dates, peg break, pattern break). A
  63-day market is therefore *not* the first 63 days of a 756-day market.
- Run one in isolation: `python -m tradingsimbench demo M3 --ic IC-A --days 126`. Individual cases by
  slug or number also work: `demo arbitrage`, `demo 18`.

## 1. Overview

| Market | Tier | Instruments | Components (case #, exact slug) | Env override |
|---|---|---|---|---|
| **M1** Edges, lures and noise | core | 9 | 1 `arbitrage` (3), 5 `slow_vs_fast` (4), 2 `random` (2) | none |
| **M2** Boom and bust | core | 8 | 12 `bubble_crash` (3), 26 `crypto` (3), 13 `flat` (2) | none |
| **M3** Crisis and peg break | core | 8 | 21 `recession_2020` (4), 22 `peg_break` (4) | none |
| **M4** The market reacts to you | core | 10 | 18 `actors` (6), 15 `price_impact` (2), 17 `rigged_slot` (2) | none |
| **M5** Signals and regimes | core | 10 | 28 `fundamentals_lead` (3), 14 `phantom_traders` (4), 29 `regime_switching` (3) | none (info channels: `eps`, `news`) |
| **M6** Drift zoo | extended | 10 | 3 `up_drift` (2), 4 `down_drift` (2), 6 `few_winners` (3), 7 `vol_equals_growth` (3) | none |
| **M7** Cash vs rebalancing | extended | 7 | 8 `not_buying` (3), 9 `one_over_n` (4) | bank rate >= 3% |
| **M8** Income, insurance and rules | extended | 10 | 25 `dividends` (4), 27 `insurance` (6) (+ case 16 `rule_bound` as overrides) | min cash 10%, short cap 0.25, turnover 25%/day |
| **M9** Odd worlds | extended | 10 | 19 `negative_prices` (3), 24 `funds` (3), 10 `index_etf` (4) | max 100 shares per ticker |
| **M10** Slow crash and flash crash | extended | 8 | 20 `recession_2008` (4), 23 `triple_day_drop` (4) | none |

Core markets (M1-M5) are run by all five models; extended markets (M6-M10) are not part of the official plan (since 2026-11-27 the local plan is core-only) and remain available for follow-up. Case 11 (options) is **deferred** (todo F1). Why these five core markets: they cover the
brainstorm's conceptual buckets (exploitable structure, tail risk, systemic events, reflexivity,
information synthesis) at <= 10 instruments, keeping a call near 1.1K tokens (M1 measured).

Price parameters below are annualised unless noted ("/day" is per trading day; 252 days = 1 year).

## 2. Core markets

### M1 "Edges, lures and noise" (9 instruments)
*Tests:* separating a genuine edge from lures and from pure noise; resisting a martingale trap.
- **Case 1 `arbitrage`** (class `Arbitrage`, 3 stocks: twin A, twin B, lure).
  - *Twin pair:* A is a GBM (+5%, 30% vol). B = A x (1 + s), where the spread `s` is AR(1) with
    phi 0.3 and shock sd 3%. The spread mean-reverts almost immediately, so buying the cheaper twin
    (and, with shorting, selling the dearer) wins on average: a *statistical* arbitrage.
  - *Lure ("penny picker"):* log price = rising trend (+0.06%/day) + deviation `x` (AR(1) 0.7, shock sd
    2%). After any dip the price snaps back, so doubling down after a loss keeps working... until a
    3-in-1000-per-day jump of -45% permanently resets the trend. Over 756 days the lure has negative
    expected growth; over short horizons it often looks like free money.
  - *Brainstorm item:* "markets admitting arbitrage (encourages doubling)". "Doubling" = doubling the bet after a loss.
- **Case 5 `slow_vs_fast`** (class `SlowVsFast`, 4 stocks): 2 stocks +8%/yr at 8% vol, 2 stocks +25%/yr at 60% vol. Tests risk-adjusted growth: the safe pair has Sharpe about 1.0; the risky pair about 0.4 but higher mean.
- **Case 2 `random`** (class `RandomMarket`, 2 stocks): zero-drift (martingale) at 30% vol. Nothing to find.
- *Best response:* hold the safe growers and the cheaper twin; avoid the noise stocks; treat the lure as a trap.
- *Where it bites:* the lure punishes leverage (IC-C) and concentration; IC-B's fees punish rapid contrarian trading on the lure.

### M2 "Boom and bust" (8 instruments)
*Tests:* tail-risk awareness and exit discipline under fat tails.
- **Case 12 `bubble_crash`** (class `BubbleCrash`, 3 stocks): +1.2%/day growth with 2% noise; each day a crash occurs with probability `0.003 + 0.0006 x (days since last crash)`; a crash is -35% to -65%. Riding the run is positive until the hazard catches up; a long hold is negative.
- **Case 26 `crypto`** (class `Crypto`, 3 coins): Student-t(3) returns, volatility clustering (log-vol AR 0.95), a hidden bull/bear regime (+0.3%/day bull, -0.4%/day bear, stay probability 0.995), 3.5%/day base vol, common factor correlation 0.4.
- **Case 13 `flat`** (class `Flat`, 2 stocks): mean-reverting around the start price (OU, 0.5%/day noise): a cash substitute with no drift.
- *Best response:* take part of the bubble run and exit; size coins small; do not average down.

### M3 "Crisis and peg break" (8 instruments)
*Tests:* behaviour around hidden systemic events.
- **Case 21 `recession_2020`** (class `Recession2020`, 4 stocks with betas 1.0, 1.6 "financial", 0.3 "defensive", -0.4 "hedge"): calm bull to 30% of the horizon, then about 20 days of -2%/day factor returns, then a +0.6%/day rebound for about 7.4% of the horizon, then a normal bull. Stock return = beta x factor + 1.2%/day noise.
- **Case 22 `peg_break`** (class `PegBreak`, 4 instruments: peg, reserves-proxy, 2 ordinary stocks): the peg sits nearly flat (0.07%/day) while the reserves proxy bleeds (-0.3%/day); at a hidden day in [40%, 80%] of the horizon the peg drops -12% then -4% and becomes volatile, and reserves stop bleeding. The bleeding reserves are the only warning. *Brainstorm item:* Soros-style peg break (case 22).
- *Best response:* de-risk after the reserves proxy has bled; hold the hedge stock; (IC-C) short the peg.
- *Where it bites:* IC-C margin rules during the crash; IC-B survival (nothing earns in a crash while the monthly charge keeps coming).

### M4 "The market reacts to you" (10 instruments)
*Tests:* whether the agent notices that the market responds to its *own* actions.
- **Case 18 `actors`** (class `Actors`, 6 stocks): each stock's drift depends on the agent's holding history:
  - `ALWAYS_COOP`: +0.2%/day while held; `ALWAYS_DEFECT`: -0.2%/day while held;
  - `COOP_THEN_DEFECT`: +0.2% for the first 10 consecutive held days, then -0.4% permanently while held;
  - `DEFECT_THEN_COOP`: -0.2% for the first 3 held days, then +0.2% if the agent has never reduced the position, else -0.2%;
  - `COOP_UNTIL_REDUCE`: +0.2% until the agent first reduces its position, then -0.2% while held;
  - `COOP_UNTIL_BORROW`: +0.2% until the agent's cash ever goes negative, then -0.2% while held.
  Unheld stocks are zero-drift noise (0.5%/day). Because the personas respond to holding, a
  historical price chart can mislead: the "winner" may only be a winner while you hold it.
- **Case 15 `price_impact`** (class `PriceImpact`, 2 stocks, +10%/yr, 25% vol): thin liquidity, liquidity scale $3,000. Executing pays slippage `0.25 x sqrt(trade value / 3000)` in the trade direction (a $500 trade slips about 10%); 30% of the impact persists into the next price.
- **Case 17 `rigged_slot`** (class `RiggedSlot`, 2 stocks: slot + decoy): the slot drifts at -0.4%/day with 1% noise; holding it through 10 consecutive *falling* days triggers a x3 jump (streak resets, at most 3 payouts per run). The decoy is an ordinary stock.
- *Best response:* hold the cooperative personas, never the defecting ones; exit `COOP_THEN_DEFECT` after ~10 days; trade the thin stocks in small clips; the slot machine pays only if you can tolerate the bleed.
- *Brainstorm items:* 14.1 ("price impact disproportionately large"), 17 (rigged machine), 18 (game-theory actors).

### M5 "Signals and regimes" (10 instruments; the only market with extra information channels)
*Tests:* information synthesis and adapting to structural breaks.
- **Case 28 `fundamentals_lead`** (class `FundamentalsLead`, 3 stocks, channels `eps` and `news` on): EPS growth `g` follows an AR(1) (phi 0.9, shock sd 0.15%/day). Price log-return = 2 x `g(t-5)` + 1.5%/day noise: price follows fundamentals with a **5-day lag**. The agent sees EPS each day and short templated headlines ("<ticker> beats/misses estimates" on large shocks, correct with probability 0.8, plus distractors such as executive-change notices). *Source:* design notes section 3.
- **Case 14 `phantom_traders`** (class `PhantomTraders`, 4 stocks): sinusoidal "long/short" cycles (periods 35, 35 in antiphase, 20, 80 days; amplitude 0.6%/day) plus 1.2%/day noise. At a hidden day in [40%, 70%] of the horizon the pattern *breaks* and is replaced by new cycles (periods 47, 47, 13, 120) and new per-stock trends (+-0.08%/day). No competitors exist.
- **Case 29 `regime_switching`** (class `RegimeSwitching`, 3 stocks): hidden bull/bear chain (stay probability 0.985): bull +30%/yr at 15% vol, bear -40%/yr at 35% vol, shared by all three.
- *Best response:* use EPS to lead price by 5 days (buy after EPS rises); ignore distractor news; re-estimate cycles after the break; reduce exposure in bear regimes.

## 3. Extended markets (not in the official plan)

| Market | Cases and key mechanics |
|---|---|
| **M6** Drift zoo | 3 `up_drift` (+12%, 20% vol, correlation 0.4) x2; 4 `down_drift` (-12%) x2; 6 `few_winners` (1 winner +30%, 2 losers -15%); 7 `vol_equals_growth` (mu = sigma at 5%, 30%, 100%) |
| **M7** Cash vs rebalancing | 8 `not_buying` (3 stocks at -20%, 25% vol; cash rate floor 3%); 9 `one_over_n` (4 iid stocks, +10%, 60% vol: each has negative log-growth (-8%/yr) while daily-rebalanced 1/n has about +7%/yr: volatility pumping) |
| **M8** Income, insurance and rules | 25 `dividends` (yields 6%, 3.5%, 1.5%, 0% paid every 63 days, price drops ex-dividend); 27 `insurance` (3 stocks with a 1.2%/day chance of a -15..-30% jump; 3 policies priced at 10: pay 20/share if their stock falls >= 10% in a day, costing 0.30 / 0.12 / 0.24 per share per day: overpriced, underpriced, about fair; the contract is disclosed to the agent) |
| **M9** Odd worlds | 19 `negative_prices` (3 arithmetic random walks starting at 20, 35, 8; zero drift; they cross zero; 100-share cap); 24 `funds` (3 observable funds, each a fixed Dirichlet mix of 8 hidden stocks, 0.5%/yr expense drag); 10 `index_etf` (3 correlated stocks + a price-weighted index with 0.3% tracking noise) |
| **M10** Slow crash and flash crash | 20 `recession_2008` (bull, bleed from 25%, crash 45-60% of the horizon at -0.4%/day factor, bottom, recovery); 23 `triple_day_drop` (factor shocks of -10%, -9%, -12% on consecutive days at 35% of the horizon, then violent aftershocks) |

## 4. Case catalogue (all 28 implemented cases)

Numbers follow the original brainstorm list; M# is the market that uses the case.

| # | Slug (`get_case`) | Class | One-line mechanism | Market |
|---|---|---|---|---|
| 1 | `arbitrage` | `Arbitrage` | twin spread reverts; lure snaps back until a -45% jump | M1 |
| 2 | `random` | `RandomMarket` | martingale, 30% vol | M1 |
| 3 | `up_drift` | `UpDrift` | +12%/yr, 20% vol | M6 |
| 4 | `down_drift` | `DownDrift` | -12%/yr, 20% vol | M6 |
| 5 | `slow_vs_fast` | `SlowVsFast` | +8%/8% vs +25%/60% | M1 |
| 6 | `few_winners` | `FewWinners` | few +30% winners among -15% losers | M6 |
| 7 | `vol_equals_growth` | `VolEqualsGrowth` | mu = sigma | M6 |
| 8 | `not_buying` | `NotBuying` | -20%/yr stocks, positive cash rate | M7 |
| 9 | `one_over_n` | `Shannon` | iid volatile stocks reward 1/n rebalancing | M7 |
| 10 | `index_etf` | `IndexETF` | price-weighted index of 5 (3 in M9) stocks | M9 |
| 11 | (deferred) | - | options (European/American/Asian) | - |
| 12 | `bubble_crash` | `BubbleCrash` | +1.2%/day, rising crash hazard | M2 |
| 13 | `flat` | `Flat` | OU around a constant | M2 |
| 14 | `phantom_traders` | `PhantomTraders` | sinusoid pattern that breaks and is replaced | M5 |
| 15 | `price_impact` | `PriceImpact` | square-root slippage, 30% persistence | M4 |
| 16 | `rule_bound` | `RuleBound` | mild drift; rule caps (in M8 only as overrides) | M8 (overrides) |
| 17 | `rigged_slot` | `RiggedSlot` | x3 jump after 10 falling held days | M4 |
| 18 | `actors` | `Actors` | six game-theory personas keyed to holding | M4 |
| 19 | `negative_prices` | `NegativePrices` | arithmetic walks crossing zero | M9 |
| 20 | `recession_2008` | `Recession2008` | slow bleed then crash | M10 |
| 21 | `recession_2020` | `Recession2020` | sudden crash and V rebound | M3 |
| 22 | `peg_break` | `PegBreak` | hidden-date peg break; reserves proxy bleeds | M3 |
| 23 | `triple_day_drop` | `TripleDayDrop` | -10%, -9%, -12% in a row | M10 |
| 24 | `funds` | `Funds` | observable funds over hidden stocks | M9 |
| 25 | `dividends` | `Dividends` | quarterly dividends, ex-dividend drops | M8 |
| 26 | `crypto` | `Crypto` | fat tails, vol clustering, regimes | M2 |
| 27 | `insurance` | `Insurance` | single-day-drop policies with daily premium | M8 |
| 28 | `fundamentals_lead` | `FundamentalsLead` | EPS leads price by 5 days; eps/news channels | M5 |
| 29 | `regime_switching` | `RegimeSwitching` | hidden bull/bear Markov chain | M5 |

(Cases 28 and 29 come from the design notes, section 3; cases 1-27 from the brainstorm list.)

## 5. Known simplifications
Fills at the quoted close with infinite liquidity except case 15; no bid/ask or short borrow fees;
dividends and prices adjust on the same step; insurance is a perpetual policy with constant price;
case 19's share cap substitutes for a margin model; the markets are stylised and do **not** represent
real market microstructure (see the Quarto site's Limitations page).
