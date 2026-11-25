# TradingSimBench

A synthetic benchmark of market simulations that tests whether LLM agents can trade.
Agents see only prices (plus any explicitly declared channel), rebalance daily, and are
scored on final net worth. MIT licensed.

- **`design_bible.txt`**: the rulebook the code answers to (amend sparingly).
- **`todo.txt`**: what still needs the owner (confirmations, how to run, risks, deferred work).

## The published experiment

| | |
|---|---|
| **3 initial conditions** | IC-A clean room ($500, long-only, no frictions) · IC-B the grind ($500, fees, 3% cash rate, living cost every 21 days = max($25, 20% of cash)) · IC-C leverage ($2,000, long-short, margin, 6% debt) |
| **5 core markets** | M1 edges/lures/noise · M2 boom and bust · M3 crisis and peg break · M4 the market reacts to you · M5 signals and regimes (M6-M10 extended, local models only) |
| **5 models** | qwen2.5:0.5b and deepseek-r1:1.5b (Ollama, free) · gpt-5-nano · claude-haiku-5-5 · claude-opus-5-5 |
| **Variants** | plain · reasoning · tools · both |
| **Horizons** | 63 days = the common horizon every model runs; 756 days (3 years) for local models and the two cheap API models; Opus never runs 3 years |
| **Budget** | hard cap **$50**, set by the env var `TSB_MAX_BUDGET_USD` (default 50); estimated spend about $33 |

Compare models only within one (IC, market, days) table. IC-B is very harsh at 3 years by design:
a cash-only account is ruined on day 252, and all passive baselines are ruined within 756 days.

## Run only the Ollama models (no API keys, no cost)

```bash
ollama pull qwen2.5:0.5b && ollama pull deepseek-r1:1.5b      # server on localhost:11434
python -m tradingsimbench ping qwen && python -m tradingsimbench ping deepseek --reasoning
python -m tradingsimbench run configs/local_quick.json --models configs/models.json   # ~7.5k calls
python -m tradingsimbench report results/local/quick.jsonl
python -m tradingsimbench run configs/local.json --models configs/models.json         # full local plan, ~190k calls
```

`local_quick.json` (63 days, core markets, 2 seeds) writes to `results/local/quick.jsonl`.
`local.json` is exactly the local stages of the official plan and shares its results file, so an
official run later resumes instead of repeating. Both are resumable and never need API keys.

## Documentation

| Document | Where |
|---|---|
| Rulebook | `design_bible.txt` |
| How to test with a real model (Overleaf, local + API) | `docs/overleaf/main.tex`, `testing_with_real_models.zip`, `main.pdf` |
| Initial conditions | `docs/initial_conditions.md` |
| Simulated markets (exact case names) | `docs/markets.md` |
| Models and costs | `docs/models.md` |
| Results website (Quarto, placeholders until results are committed) | `site/` (`cd site && quarto render`) |
| Open items | `todo.txt` |

## Quick start

```bash
pip install -e .[dev]
python -m pytest -q
python -m tradingsimbench list-cases                          # markets, cases, ICs
python -m tradingsimbench demo M1 --ic IC-B --days 252        # baselines on one market
python -m tradingsimbench ping nano                           # one tiny request per model
python -m tradingsimbench run configs/smoke.json --models configs/models.json   # 3-day smoke test
python -m tradingsimbench budget configs/official.json --models configs/models.json
python -m tradingsimbench run configs/official.json --models configs/models.json
python -m tradingsimbench report results/official/official.jsonl
```

## GPT-5 nano

Nano runs stay on the `gpt-5-nano` branch and write to `results/nano/`, not into another model's results.
Setup, cost estimates, and the pause/resume commands are in `docs/gpt5_nano.md`. Short form, after `OPENAI_API_KEY` is set:

```bash
python -m tradingsimbench ping nano --models configs/models_nano.json
python -m tradingsimbench run configs/smoke_nano.json --models configs/models_nano.json
python -m tradingsimbench status configs/smoke_nano.json
python -m tradingsimbench resume configs/smoke_nano.json --models configs/models_nano.json
```

Ctrl+C once finishes the current request and stops before the next one. Run the same command to continue.

Environment variables:

| Variable | Purpose |
|---|---|
| `TSB_MAX_BUDGET_USD` | global hard spend cap across all paid models (default `50`); rebuilt from the usage ledger, and from older result files, on resume |
| `TSB_BUDGET_MARGIN_USD` | stop while this many dollars of the cap are still unused (default `0`) |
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
| `configs/` | `models.json`, `official.json`, `smoke.json`, `pilot.json` |
| `docs/`, `site/` | reference documents, Overleaf sheet, Quarto website |
| `results/` | committed results and gzipped transcripts |

## Status / honesty notes

- Engine, cases, composites and harness are unit-tested (228 tests), including RNG-stream
  independence from agent actions and full-horizon finiteness for every market x IC.
- Provider adapters are tested only against payload construction and scripted clients;
  they have **not** been run against live endpoints. Do a 3-day smoke run per model first.
- No paid or local-model results exist yet; running them needs your keys and Ollama (todo R1-R5).
- Opus 5.5 cannot disable thinking, so its "plain" run is lowest effort.
- Case 11 (options), futures/swaps and multi-agent play are deferred.
