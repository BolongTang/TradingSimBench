# TradingSimBench

A synthetic benchmark of market simulations that tests whether LLM agents can trade.
Agents see only prices (plus any explicitly declared channel), rebalance daily, and are
scored on final net worth over a horizon (default 756 days = 3 years).

- **`design_bible.txt`**: the rulebook the code answers to (amend sparingly).
- **`todo.txt`**: open decisions for the project owner and explicitly deferred features.

## Quick start

```bash
pip install -e .[dev]
python -m pytest -q
python -m tradingsimbench list-cases
python -m tradingsimbench demo 9                       # baselines on one case
python -m tradingsimbench run configs/pilot.json       # baseline grid -> results/pilot.jsonl
python -m tradingsimbench report results/pilot.jsonl   # markdown tables
python -m tradingsimbench estimate-cost --price-in 4 --price-out 20
```

LLM runs: copy `configs/models.example.json`, fill in model strings / prices / reasoning knobs,
add agents like `llm:cheap:plain`, `llm:cheap:reasoning`, `llm:cheap:tools`, `llm:cheap:both`
to a spec, then `python -m tradingsimbench run spec.json --models my_models.json`.
Per-model `budget_usd` is a hard cap shared across the whole grid.

## Layout

| Path | What |
|---|---|
| `tradingsimbench/config.py` | `EnvConfig`: cash, fees, rates, caps, living cost, horizon |
| `tradingsimbench/engine.py` | accounting, validator, risk/ruin rules, `simulate()` |
| `tradingsimbench/markets/cases.py` | 28 market cases (numbered per the brainstorm; 11 deferred) |
| `tradingsimbench/agents/` | baselines, LLM agent, provider adapters, python-tool sandbox |
| `tradingsimbench/runner.py`, `report.py`, `cli.py` | grid runner (resumable), report, CLI |

## Status / honesty notes

- Engine, cases and harness are unit-tested (146 tests), including RNG-stream independence from
  agent actions and full-horizon finiteness for every case.
- Provider adapters are tested only against payload construction and a scripted client;
  they have **not** been run against live endpoints (see todo F6).
- The python tool sandbox is resource-limited, not a security boundary.
- Case 11 (options), futures/swaps, multi-agent play are deferred (todo F1-F3).
