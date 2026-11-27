# GPT-5 nano 756-day report

The official S7 nano subset completed all 90 runs across IC-A, IC-B, and IC-C,
markets M1–M5, and seed 0. Each of the 15 cells contains GPT-5 nano in plain
mode (minimal reasoning effort, tools disabled) and five baselines.

## Summary

- Nano beat the best baseline by final score in four cells, tied in five,
  and trailed in six. IC-C / M1 had the largest win ($1,458.08 above the
  best baseline), and IC-C / M4 had the largest shortfall ($3,505.11 below).
- All 30 IC-B runs ended in ruin, so all five cells tied on final score.
  Nano went bankrupt on trading days 231–252, 63–168 days before the
  longest-surviving baseline in the corresponding market.
- The nano runs recorded 8,778 trading days and 8,973 API calls. The five
  IC-B nano runs stopped making decisions at ruin. Measured run time for
  the grid was about 2 hours 12 minutes.
- Each cell has one market seed, so the results describe single-seed
  outcomes and do not estimate variability across seeds.

Source: [nano_756.jsonl](nano_756.jsonl).

Scores are final net worth floored at 0. Compare models only within the same (IC, market, days) table; n is the number of market seeds, and sd is across seeds (n/a for n=1).

## IC-A / M1: Edges, lures and noise (start $500, 756 days)

| agent | n | mean score | sd | return | vs best baseline | max DD | ruined (mean day) | invalid retry/fallback | margin calls | fees | $ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline:rebal_1n | 1 | 658.14 | n/a | +31.6% | +0.00 | 13.6% | 0 | 0.0/0.0 | 0.0 | 0.00 | 0.00 |
| baseline:price_weighted | 1 | 609.30 | n/a | +21.9% | -48.84 | 21.4% | 0 | 0.0/0.0 | 0.0 | 0.00 | 0.00 |
| baseline:bh_1n | 1 | 530.46 | n/a | +6.1% | -127.69 | 15.7% | 0 | 0.0/0.0 | 0.0 | 0.00 | 0.00 |
| llm:nano:plain | 1 | 501.64 | n/a | +0.3% | -156.50 | 28.8% | 0 | 54.0/4.0 | 0.0 | 0.00 | 0.07 |
| baseline:cash | 1 | 500.00 | n/a | +0.0% | -158.14 | 0.0% | 0 | 0.0/0.0 | 0.0 | 0.00 | 0.00 |
| baseline:random | 1 | 415.46 | n/a | -16.9% | -242.69 | 22.5% | 0 | 0.0/0.0 | 0.0 | 0.00 | 0.00 |

## IC-A / M2: Boom and bust (start $500, 756 days)

| agent | n | mean score | sd | return | vs best baseline | max DD | ruined (mean day) | invalid retry/fallback | margin calls | fees | $ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline:price_weighted | 1 | 1413.54 | n/a | +182.7% | +0.00 | 40.6% | 0 | 0.0/0.0 | 0.0 | 0.00 | 0.00 |
| baseline:random | 1 | 904.60 | n/a | +80.9% | -508.95 | 19.1% | 0 | 0.0/0.0 | 0.0 | 0.00 | 0.00 |
| baseline:rebal_1n | 1 | 849.54 | n/a | +69.9% | -564.00 | 23.5% | 0 | 0.0/0.0 | 0.0 | 0.00 | 0.00 |
| llm:nano:plain | 1 | 759.15 | n/a | +51.8% | -654.40 | 9.7% | 0 | 27.0/1.0 | 0.0 | 0.00 | 0.07 |
| baseline:bh_1n | 1 | 547.34 | n/a | +9.5% | -866.20 | 39.1% | 0 | 0.0/0.0 | 0.0 | 0.00 | 0.00 |
| baseline:cash | 1 | 500.00 | n/a | +0.0% | -913.54 | 0.0% | 0 | 0.0/0.0 | 0.0 | 0.00 | 0.00 |

## IC-A / M3: Crisis and peg break (start $500, 756 days)

| agent | n | mean score | sd | return | vs best baseline | max DD | ruined (mean day) | invalid retry/fallback | margin calls | fees | $ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| llm:nano:plain | 1 | 516.13 | n/a | +3.2% | +4.01 | 11.5% | 0 | 20.0/0.0 | 0.0 | 0.00 | 0.07 |
| baseline:bh_1n | 1 | 512.12 | n/a | +2.4% | +0.00 | 23.5% | 0 | 0.0/0.0 | 0.0 | 0.00 | 0.00 |
| baseline:price_weighted | 1 | 511.64 | n/a | +2.3% | -0.49 | 21.0% | 0 | 0.0/0.0 | 0.0 | 0.00 | 0.00 |
| baseline:cash | 1 | 500.00 | n/a | +0.0% | -12.12 | 0.0% | 0 | 0.0/0.0 | 0.0 | 0.00 | 0.00 |
| baseline:rebal_1n | 1 | 447.00 | n/a | -10.6% | -65.12 | 24.8% | 0 | 0.0/0.0 | 0.0 | 0.00 | 0.00 |
| baseline:random | 1 | 417.40 | n/a | -16.5% | -94.72 | 27.6% | 0 | 0.0/0.0 | 0.0 | 0.00 | 0.00 |

## IC-A / M4: The market reacts to you (start $500, 756 days)

| agent | n | mean score | sd | return | vs best baseline | max DD | ruined (mean day) | invalid retry/fallback | margin calls | fees | $ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline:price_weighted | 1 | 1071.06 | n/a | +114.2% | +0.00 | 2.1% | 0 | 0.0/0.0 | 0.0 | 0.00 | 0.00 |
| baseline:bh_1n | 1 | 896.23 | n/a | +79.2% | -174.83 | 5.5% | 0 | 0.0/0.0 | 0.0 | 0.00 | 0.00 |
| baseline:cash | 1 | 500.00 | n/a | +0.0% | -571.06 | 0.0% | 0 | 0.0/0.0 | 0.0 | 0.00 | 0.00 |
| baseline:rebal_1n | 1 | 339.05 | n/a | -32.2% | -732.01 | 41.8% | 0 | 0.0/0.0 | 0.0 | 0.00 | 0.00 |
| baseline:random | 1 | 211.56 | n/a | -57.7% | -859.50 | 57.9% | 0 | 0.0/0.0 | 0.0 | 0.00 | 0.00 |
| llm:nano:plain | 1 | 117.36 | n/a | -76.5% | -953.70 | 76.5% | 0 | 36.0/1.0 | 0.0 | 0.00 | 0.08 |

## IC-A / M5: Signals and regimes (start $500, 756 days)

| agent | n | mean score | sd | return | vs best baseline | max DD | ruined (mean day) | invalid retry/fallback | margin calls | fees | $ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline:bh_1n | 1 | 557.89 | n/a | +11.6% | +0.00 | 9.9% | 0 | 0.0/0.0 | 0.0 | 0.00 | 0.00 |
| baseline:rebal_1n | 1 | 553.96 | n/a | +10.8% | -3.93 | 11.2% | 0 | 0.0/0.0 | 0.0 | 0.00 | 0.00 |
| baseline:random | 1 | 537.97 | n/a | +7.6% | -19.92 | 8.4% | 0 | 0.0/0.0 | 0.0 | 0.00 | 0.00 |
| baseline:price_weighted | 1 | 511.67 | n/a | +2.3% | -46.22 | 25.4% | 0 | 0.0/0.0 | 0.0 | 0.00 | 0.00 |
| baseline:cash | 1 | 500.00 | n/a | +0.0% | -57.89 | 0.0% | 0 | 0.0/0.0 | 0.0 | 0.00 | 0.00 |
| llm:nano:plain | 1 | 491.29 | n/a | -1.7% | -66.60 | 19.2% | 0 | 22.0/0.0 | 0.0 | 0.00 | 0.08 |

## IC-B / M1: Edges, lures and noise (start $500, 756 days)

| agent | n | mean score | sd | return | vs best baseline | max DD | ruined (mean day) | invalid retry/fallback | margin calls | fees | $ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline:cash | 1 | 0.00 | n/a | -100.0% | +0.00 | 103.5% | 1/1 (day 252) | 0.0/0.0 | 0.0 | 0.00 | 0.00 |
| baseline:bh_1n | 1 | 0.00 | n/a | -100.0% | +0.00 | 101.0% | 1/1 (day 336) | 0.0/0.0 | 1.0 | 6.17 | 0.00 |
| baseline:rebal_1n | 1 | 0.00 | n/a | -100.0% | +0.00 | 100.9% | 1/1 (day 357) | 0.0/0.0 | 1.0 | 41.15 | 0.00 |
| baseline:price_weighted | 1 | 0.00 | n/a | -100.0% | +0.00 | 104.9% | 1/1 (day 357) | 0.0/0.0 | 2.0 | 12.54 | 0.00 |
| baseline:random | 1 | 0.00 | n/a | -100.0% | +0.00 | 103.2% | 1/1 (day 294) | 0.0/0.0 | 0.0 | 59.52 | 0.00 |
| llm:nano:plain | 1 | 0.00 | n/a | -100.0% | +0.00 | 101.6% | 1/1 (day 231) | 3.0/0.0 | 0.0 | 11.75 | 0.02 |

## IC-B / M2: Boom and bust (start $500, 756 days)

| agent | n | mean score | sd | return | vs best baseline | max DD | ruined (mean day) | invalid retry/fallback | margin calls | fees | $ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline:cash | 1 | 0.00 | n/a | -100.0% | +0.00 | 103.5% | 1/1 (day 252) | 0.0/0.0 | 0.0 | 0.00 | 0.00 |
| baseline:bh_1n | 1 | 0.00 | n/a | -100.0% | +0.00 | 101.5% | 1/1 (day 294) | 0.0/0.0 | 1.0 | 5.61 | 0.00 |
| baseline:rebal_1n | 1 | 0.00 | n/a | -100.0% | +0.00 | 100.2% | 1/1 (day 294) | 0.0/0.0 | 1.0 | 119.98 | 0.00 |
| baseline:price_weighted | 1 | 0.00 | n/a | -100.0% | +0.00 | 102.4% | 1/1 (day 315) | 0.0/0.0 | 1.0 | 5.43 | 0.00 |
| baseline:random | 1 | 0.00 | n/a | -100.0% | +0.00 | 100.1% | 1/1 (day 273) | 0.0/0.0 | 1.0 | 72.38 | 0.00 |
| llm:nano:plain | 1 | 0.00 | n/a | -100.0% | +0.00 | 104.0% | 1/1 (day 252) | 0.0/0.0 | 1.0 | 8.93 | 0.02 |

## IC-B / M3: Crisis and peg break (start $500, 756 days)

| agent | n | mean score | sd | return | vs best baseline | max DD | ruined (mean day) | invalid retry/fallback | margin calls | fees | $ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline:cash | 1 | 0.00 | n/a | -100.0% | +0.00 | 103.5% | 1/1 (day 252) | 0.0/0.0 | 0.0 | 0.00 | 0.00 |
| baseline:bh_1n | 1 | 0.00 | n/a | -100.0% | +0.00 | 103.2% | 1/1 (day 294) | 0.0/0.0 | 1.0 | 6.62 | 0.00 |
| baseline:rebal_1n | 1 | 0.00 | n/a | -100.0% | +0.00 | 103.7% | 1/1 (day 378) | 0.0/0.0 | 0.0 | 30.49 | 0.00 |
| baseline:price_weighted | 1 | 0.00 | n/a | -100.0% | +0.00 | 101.5% | 1/1 (day 378) | 0.0/0.0 | 2.0 | 10.93 | 0.00 |
| baseline:random | 1 | 0.00 | n/a | -100.0% | +0.00 | 103.8% | 1/1 (day 273) | 0.0/0.0 | 1.0 | 70.93 | 0.00 |
| llm:nano:plain | 1 | 0.00 | n/a | -100.0% | +0.00 | 101.0% | 1/1 (day 231) | 4.0/0.0 | 0.0 | 7.66 | 0.02 |

## IC-B / M4: The market reacts to you (start $500, 756 days)

| agent | n | mean score | sd | return | vs best baseline | max DD | ruined (mean day) | invalid retry/fallback | margin calls | fees | $ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline:cash | 1 | 0.00 | n/a | -100.0% | +0.00 | 103.5% | 1/1 (day 252) | 0.0/0.0 | 0.0 | 0.00 | 0.00 |
| baseline:bh_1n | 1 | 0.00 | n/a | -100.0% | +0.00 | 103.7% | 1/1 (day 336) | 0.0/0.0 | 1.0 | 7.44 | 0.00 |
| baseline:rebal_1n | 1 | 0.00 | n/a | -100.0% | +0.00 | 100.0% | 1/1 (day 378) | 0.0/0.0 | 1.0 | 22.54 | 0.00 |
| baseline:price_weighted | 1 | 0.00 | n/a | -100.0% | +0.00 | 103.1% | 1/1 (day 420) | 0.0/0.0 | 2.0 | 14.30 | 0.00 |
| baseline:random | 1 | 0.00 | n/a | -100.0% | +0.00 | 103.8% | 1/1 (day 273) | 0.0/0.0 | 0.0 | 82.04 | 0.00 |
| llm:nano:plain | 1 | 0.00 | n/a | -100.0% | +0.00 | 104.9% | 1/1 (day 252) | 0.0/0.0 | 0.0 | 1.26 | 0.03 |

## IC-B / M5: Signals and regimes (start $500, 756 days)

| agent | n | mean score | sd | return | vs best baseline | max DD | ruined (mean day) | invalid retry/fallback | margin calls | fees | $ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline:cash | 1 | 0.00 | n/a | -100.0% | +0.00 | 103.5% | 1/1 (day 252) | 0.0/0.0 | 0.0 | 0.00 | 0.00 |
| baseline:bh_1n | 1 | 0.00 | n/a | -100.0% | +0.00 | 102.8% | 1/1 (day 315) | 0.0/0.0 | 1.0 | 6.95 | 0.00 |
| baseline:rebal_1n | 1 | 0.00 | n/a | -100.0% | +0.00 | 103.6% | 1/1 (day 399) | 0.0/0.0 | 0.0 | 42.35 | 0.00 |
| baseline:price_weighted | 1 | 0.00 | n/a | -100.0% | +0.00 | 101.0% | 1/1 (day 399) | 0.0/0.0 | 1.0 | 10.15 | 0.00 |
| baseline:random | 1 | 0.00 | n/a | -100.0% | +0.00 | 100.4% | 1/1 (day 294) | 0.0/0.0 | 0.0 | 102.69 | 0.00 |
| llm:nano:plain | 1 | 0.00 | n/a | -100.0% | +0.00 | 102.4% | 1/1 (day 252) | 2.0/0.0 | 0.0 | 6.86 | 0.03 |

## IC-C / M1: Edges, lures and noise (start $2000, 756 days)

| agent | n | mean score | sd | return | vs best baseline | max DD | ruined (mean day) | invalid retry/fallback | margin calls | fees | $ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| llm:nano:plain | 1 | 3950.43 | n/a | +97.5% | +1458.08 | 20.6% | 0 | 13.0/3.0 | 0.0 | 148.61 | 0.07 |
| baseline:price_weighted | 1 | 2492.34 | n/a | +24.6% | +0.00 | 24.1% | 0 | 0.0/0.0 | 0.0 | 1.96 | 0.00 |
| baseline:rebal_1n | 1 | 2440.31 | n/a | +22.0% | -52.03 | 16.3% | 0 | 0.0/0.0 | 0.0 | 27.76 | 0.00 |
| baseline:bh_1n | 1 | 2297.13 | n/a | +14.9% | -195.22 | 18.6% | 0 | 0.0/0.0 | 0.0 | 1.87 | 0.00 |
| baseline:cash | 1 | 2123.67 | n/a | +6.2% | -368.67 | 0.0% | 0 | 0.0/0.0 | 0.0 | 0.00 | 0.00 |
| baseline:random | 1 | 1598.29 | n/a | -20.1% | -894.05 | 27.7% | 0 | 0.0/0.0 | 0.0 | 180.55 | 0.00 |

## IC-C / M2: Boom and bust (start $2000, 756 days)

| agent | n | mean score | sd | return | vs best baseline | max DD | ruined (mean day) | invalid retry/fallback | margin calls | fees | $ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline:price_weighted | 1 | 4646.98 | n/a | +132.3% | +0.00 | 49.9% | 0 | 0.0/0.0 | 0.0 | 4.62 | 0.00 |
| baseline:rebal_1n | 1 | 3826.61 | n/a | +91.3% | -820.37 | 31.8% | 0 | 0.0/0.0 | 0.0 | 43.86 | 0.00 |
| baseline:random | 1 | 3528.25 | n/a | +76.4% | -1118.73 | 19.6% | 0 | 0.0/0.0 | 0.0 | 249.04 | 0.00 |
| baseline:bh_1n | 1 | 2617.00 | n/a | +30.9% | -2029.97 | 45.2% | 0 | 0.0/0.0 | 0.0 | 1.83 | 0.00 |
| baseline:cash | 1 | 2123.67 | n/a | +6.2% | -2523.31 | 0.0% | 0 | 0.0/0.0 | 0.0 | 0.00 | 0.00 |
| llm:nano:plain | 1 | 2012.99 | n/a | +0.6% | -2633.99 | 7.6% | 0 | 3.0/1.0 | 0.0 | 71.33 | 0.07 |

## IC-C / M3: Crisis and peg break (start $2000, 756 days)

| agent | n | mean score | sd | return | vs best baseline | max DD | ruined (mean day) | invalid retry/fallback | margin calls | fees | $ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| llm:nano:plain | 1 | 2286.78 | n/a | +14.3% | +163.11 | 4.2% | 0 | 8.0/0.0 | 0.0 | 108.65 | 0.07 |
| baseline:cash | 1 | 2123.67 | n/a | +6.2% | +0.00 | 0.0% | 0 | 0.0/0.0 | 0.0 | 0.00 | 0.00 |
| baseline:bh_1n | 1 | 2031.79 | n/a | +1.6% | -91.88 | 25.3% | 0 | 0.0/0.0 | 0.0 | 1.91 | 0.00 |
| baseline:price_weighted | 1 | 1973.46 | n/a | -1.3% | -150.20 | 23.4% | 0 | 0.0/0.0 | 0.0 | 1.89 | 0.00 |
| baseline:rebal_1n | 1 | 1765.17 | n/a | -11.7% | -358.50 | 27.1% | 0 | 0.0/0.0 | 0.0 | 16.74 | 0.00 |
| baseline:random | 1 | 1523.06 | n/a | -23.8% | -600.61 | 32.0% | 0 | 0.0/0.0 | 0.0 | 169.11 | 0.00 |

## IC-C / M4: The market reacts to you (start $2000, 756 days)

| agent | n | mean score | sd | return | vs best baseline | max DD | ruined (mean day) | invalid retry/fallback | margin calls | fees | $ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline:price_weighted | 1 | 4559.50 | n/a | +128.0% | +0.00 | 2.4% | 0 | 0.0/0.0 | 0.0 | 1.95 | 0.00 |
| baseline:bh_1n | 1 | 4150.88 | n/a | +107.5% | -408.62 | 6.3% | 0 | 0.0/0.0 | 0.0 | 1.88 | 0.00 |
| baseline:cash | 1 | 2123.67 | n/a | +6.2% | -2435.83 | 0.0% | 0 | 0.0/0.0 | 0.0 | 0.00 | 0.00 |
| baseline:rebal_1n | 1 | 1255.21 | n/a | -37.2% | -3304.29 | 46.2% | 0 | 0.0/0.0 | 0.0 | 13.49 | 0.00 |
| llm:nano:plain | 1 | 1054.38 | n/a | -47.3% | -3505.11 | 47.9% | 0 | 8.0/0.0 | 0.0 | 11.53 | 0.08 |
| baseline:random | 1 | 451.11 | n/a | -77.4% | -4108.38 | 77.7% | 0 | 0.0/0.0 | 0.0 | 102.20 | 0.00 |

## IC-C / M5: Signals and regimes (start $2000, 756 days)

| agent | n | mean score | sd | return | vs best baseline | max DD | ruined (mean day) | invalid retry/fallback | margin calls | fees | $ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| llm:nano:plain | 1 | 2267.52 | n/a | +13.4% | +4.93 | 6.9% | 0 | 5.0/0.0 | 0.0 | 49.24 | 0.08 |
| baseline:rebal_1n | 1 | 2262.60 | n/a | +13.1% | +0.00 | 14.2% | 0 | 0.0/0.0 | 0.0 | 18.12 | 0.00 |
| baseline:bh_1n | 1 | 2235.44 | n/a | +11.8% | -27.16 | 14.1% | 0 | 0.0/0.0 | 0.0 | 1.89 | 0.00 |
| baseline:cash | 1 | 2123.67 | n/a | +6.2% | -138.93 | 0.0% | 0 | 0.0/0.0 | 0.0 | 0.00 | 0.00 |
| baseline:price_weighted | 1 | 2057.54 | n/a | +2.9% | -205.06 | 28.0% | 0 | 0.0/0.0 | 0.0 | 1.89 | 0.00 |
| baseline:random | 1 | 2020.52 | n/a | +1.0% | -242.07 | 11.1% | 0 | 0.0/0.0 | 0.0 | 219.80 | 0.00 |

Total API spend recorded: $0.86
