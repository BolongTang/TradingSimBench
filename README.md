# TradingSimBench

A synthetic benchmark of market simulations that tests whether LLM agents can trade.
Agents see only prices (plus any explicitly declared channel), rebalance daily, and are
scored on final net worth. MIT licensed.

- **`design_bible.txt`**: the rulebook the code answers to (amend sparingly).
- **`todo.txt`**: what still needs the owner (confirmations, how to run, risks, deferred work).

## The published experiment

| | |
|---|---|
| **3 initial conditions** | IC-A clean room ($500, long-only, no frictions) · IC-B the grind ($500, fees, 3% cash rate, living cost 10%/yr of initial capital) · IC-C leverage ($2,000, long-short, margin, 6% debt) |
| **5 core markets** | M1 edges/lures/noise · M2 boom and bust · M3 crisis and peg break · M4 the market reacts to you · M5 signals and regimes (M6-M10 extended, local models only) |
| **5 models** | qwen2.5:0.5b and deepseek-r1:1.5b (Ollama, free) · gpt-5-nano · claude-haiku-5-5 · claude-opus-5-5 |
| **Variants** | plain · reasoning · tools · both |
| **Budget** | hard cap **$50**, set by the env var `TSB_MAX_BUDGET_USD` (default 50); estimated spend about $34 |

Details and rationale: design_bible sections 10-11. Horizons shrink with model cost
(local 252 days, cheap API 126, Opus 63) and baselines are re-run at each horizon, so
only compare within one (IC, market, days) table.

## Quick start

```bash
pip install -e .[dev]
python -m pytest -q
python -m tradingsimbench list-cases                          # markets, cases, ICs
python -m tradingsimbench demo M1 --ic IC-B --days 252        # baselines on one market
python -m tradingsimbench budget configs/official.json --models configs/models.json
python -m tradingsimbench run configs/official.json --models configs/models.json
python -m tradingsimbench report results/official/official.jsonl
```

Environment variables:

| Variable | Purpose |
|---|---|
| `TSB_MAX_BUDGET_USD` | global hard spend cap across all paid models (default `50`); rebuilt from the results file on resume |
| `OPENAI_API_KEY` | gpt-5-nano |
| `ANTHROPIC_API_KEY` | claude-haiku-5-5, claude-opus-5-5 |

Local models need an Ollama server on `localhost:11434` with `qwen2.5:0.5b` and
`deepseek-r1:1.5b` pulled. Per-model caps live in `configs/models.json` (`budget_usd`).

## Layout

| Path | What |
|---|---|
| `tradingsimbench/config.py`, `presets.py` | `EnvConfig`; the 3 published ICs and an unpublished menu |
| `tradingsimbench/engine.py` | accounting, validator, risk/ruin rules, `simulate()` |
| `tradingsimbench/markets/cases.py`, `composites.py` | 28 cases, composed into markets M1-M10 |
| `tradingsimbench/agents/` | baselines, LLM agent, provider adapters, python-tool sandbox |
| `tradingsimbench/runner.py`, `budget.py`, `report.py`, `cli.py` | staged resumable runner, cost planner, report, CLI |
| `configs/` | `models.json`, `official.json`, `pilot.json` |
| `results/` | committed results and gzipped transcripts |

## Status / honesty notes

- Engine, cases, composites and harness are unit-tested (216 tests), including RNG-stream
  independence from agent actions and full-horizon finiteness for every market x IC.
- Provider adapters are tested only against payload construction and scripted clients;
  they have **not** been run against live endpoints. Do a 3-day smoke run per model first.
- No paid or local-model results exist yet; running them needs your keys and Ollama (todo R1-R5).
- Opus 5.5 cannot disable thinking, so its "plain" run is lowest effort.
- Case 11 (options), futures/swaps and multi-agent play are deferred.
