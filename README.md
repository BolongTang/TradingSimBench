# TradingSimBench

TradingSimBench tests AI agents’ daily rebalancing abilities over long horizons on internally consistent simulated market data. It distinguishes agents with high risk awareness and decision intelligence from the rest, measured by the terminal net worth, with its 3 initial conditions and 5 core markets built from 14 price processes. Its default 756-trading-day (three-year) horizon allows models to detect long-term dynamics that are inspired by real markets. It is especially suitable for researchers and traders who wish to choose and stress-test their agents on data without historical-price leakage. It furthermore stands out from similar baselines by measuring the extent to which each agent understands the market by comparing it to the best responses defined according to the designed market dynamics. Note that the benchmark does not forecast profit in live markets and is not investment advice.

- **`design_bible.txt`**: the rulebook the code answers to (amend sparingly).
- **`todo.txt`**: what still needs the owner (confirmations, how to run, risks, deferred work).
- **`expansion.txt`**: the plan for turning the project into a workshop paper (claims, gaps, work packages, costs, timeline).

## The published experiment

| | |
|---|---|
| **3 initial conditions** | IC-A clean room ($500, long-only, no frictions) · IC-B the grind ($500, fees, 3% cash rate, living cost every 21 days = max($25, 20% of cash)) · IC-C leverage ($2,000, long-short, margin, 6% debt) |
| **5 core markets** | M1 edges/lures/noise · M2 boom and bust · M3 crisis and peg break · M4 the market reacts to you · M5 signals and regimes (M6-M10 are extended markets, not in the official plan) |
| **5 models** | qwen3.5:4b and gemma4:e4b (Ollama, free) · gpt-5-nano (low reasoning effort) · claude-haiku-5-5 · claude-opus-5 (thinking off); plus two supplementary free gemma4:26b runs |
| **Variants** | plain · reasoning · tools · both |
| **Horizons** | 63 days = the common horizon every model runs; 756 days (3 years) only for nano and haiku (the local 4B models and Opus never run it) |
| **Budget** | hard cap **$50**, set by the env var `TSB_MAX_BUDGET_USD` (default 50); about $40 spent including failed attempts and diagnostics ($32.60 on the published runs) |

Compare models only within one (IC, market, days) table. IC-B is very harsh at 3 years by design:
a cash-only account is ruined on day 252, and all passive baselines are ruined within 756 days.

## Run only the Ollama models (no API keys, no cost)

```bash
ollama pull qwen3.5:4b && ollama pull gemma4:e4b      # server on localhost:11434 (OLLAMA_CONTEXT_LENGTH=16384)
python -m tradingsimbench ping qwen35 && python -m tradingsimbench ping gemma4 --reasoning
python -m tradingsimbench run configs/local_quick.json --models configs/models.json   # 10 days, IC-A, M1+M5: minutes to hours
python -m tradingsimbench report results/local/quick.jsonl
python -m tradingsimbench run configs/local.json --models configs/models.json         # full local plan, ~10.4k calls (~45-48 h in total on an M4 Pro; seed 0 alone ~28 h)
```

`local_quick.json` (10 days, IC-A, markets M1 and M5, plain and tools) writes to `results/local/quick.jsonl`.
`local.json` is exactly the 9 local stages of the official plan (restaged from the local-models-4b branch) and shares its
results file, so an official run later resumes instead of repeating. Both are resumable and never need API keys.
The original tiny models (qwen2.5:0.5b, deepseek-r1:1.5b) are retired; their entries are in `configs/models_tiny_legacy.json`.

## Prompt A/B before the official run (format example)

```bash
python -m tradingsimbench budget configs/ab_example.json --models configs/models_ab.json   # about $1.50 total
python -m tradingsimbench run configs/ab_example.json --models configs/models_ab.json
python -m tradingsimbench report results/official/official.jsonl
```

Compares `nano`/`haiku` (with the zero-share format example) against `nano_noex`/`haiku_noex` (no example) at
63 days. The with-example arm uses the official keys, so the official run reuses it; only the no-example arm is
extra (about $0.75).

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
| `ANTHROPIC_API_KEY` | claude-haiku-5-5, claude-opus-5 |

Local models need an Ollama server on `localhost:11434` with `qwen3.5:4b` and
`gemma4:e4b` pulled. Per-model caps live in `configs/models.json` (`budget_usd`).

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

## Results, website and reproducibility

- **Results.** `results/official/official.jsonl` is the one canonical file (1,355 completed runs; transcripts in
  `results/official/transcripts/`). Rebuild it with `python tools/build_official_results.py`; `results/README.md` says
  which other result directories are sources or historical.
- **Website.** `cd site && quarto render` (Python 3.13 and the packages in `site/requirements.txt`; Quarto 1.11).
  The site reads only the canonical results file. References are in `site/references.bib`.
- **Seeds.** Every market path is a pure function of (market, initial condition, seed); bootstrap figures use the fixed
  seed in `site/_helpers.py`. Model outputs are not exactly repeatable (provider updates, hardware).
- **Paths and setup.** No absolute paths; everything is relative to the repository. No package is installed from code.
  Install with `pip install -e ".[dev]"`, test with `python -m pytest -q` (283 tests), lint with `ruff check .`
  (configuration in `pyproject.toml`).
- **Checks.** `python tools/check_site.py` verifies citations against the BibTeX file and lists words the prose rules forbid.

## Authors

Bolong Tang, Siyi Zhu, Yi Zhi (Harry) Zhang and Jingwen Zhong. Repository: https://github.com/BolongTang/TradingSimBench

## Use of AI tools

**Models evaluated** (the subjects of the benchmark, queried through their APIs or locally; not used to write the project):
`claude-opus-5` (Anthropic API, runs 2026-11-28 to 2026-11-29), `claude-haiku-5-5` (Anthropic API, 2026-11-23 to 2026-11-25),
`gpt-5-nano` (OpenAI API, 2026-11-25 to 2026-11-28), `qwen3.5:4b`, `gemma4:e4b` and `gemma4:26b` (Ollama, 2026-11-24 to 2026-11-27). Exact settings of each run are in `configs/models.json` and the result files.

**Models used to build the project.** Code, tests, documentation, the cost planner, the Quarto site scaffolding and the
writing instructions on the website were produced with Claude Code (Anthropic's coding agent, run in the terminal and in the
cloud), using `claude-sonnet-5-5` in the sessions of 2026-11-29 and other Claude models in earlier sessions.
The team reviewed the code and the design decisions.

**By team member.**

- **Bolong Tang** (Entire infrastructure, Opus 5 runs, pages: Expectations, Conclusions, Overview, Card). Used Claude Code from 2026-11-20 to 2026-12-4 to  design and implement ICs and markets, create testing pipelines, debug, and design and modify the Quarto website. Writing the Opus run config
  (`configs/opus.json`), launching and monitoring the Opus runs; analysing the Opus results. Draft instructions for human writers for each paragraph, checked grammar, ensured consistency. I handwrote the entirety of Expectations, Conclusions, and the first paragraphs of Overview and Card, based on drafting instructions Claude provided.

- **Siyi Zhu** (GPT-5-nano runs, pages: Uncertainty, Overview, Card). Used OpenAI Codex on 2026-11-27 to run the 756-day experiments and write a script to check their progress.

- **Jingwen Zhong** (Claude Haiku 5.5 runs, pages: Methods, Overview, Card). Used Claude Code (VS Code extension) with
  `claude-opus-5-5`, sessions of 2026-11-23 to 2026-11-30, for: writing the Haiku run configs
  (`configs/haiku_63.json`, `configs/haiku_756.json`), launching and monitoring the Haiku runs, the macOS
  sandbox fix for the Python tool, raising the reply budget to 1,000 tokens and adding the daily tool reminder
  (`tradingsimbench/agents/llm.py`); the analysis of the Haiku results. Claude explained concepts and suggested example wording for the Method paragraphs, which I rewrote. The Haiku paragraphs in Results, Uncertainty and Limitations were drafted by Claude as notes and are rewritten by hand.

- **Yi Zhi (Harry) Zhang** (open-weight local models: qwen3.5:4b, gemma4:e4b and the supplementary gemma4:26b runs;
  pages: Limitations, Overview, Card). Used Claude (Anthropic's Claude desktop and web app, which ran commands in the repository folder on
  my laptop through the desktop app) with `claude-opus-5-5`, sessions of 2026-11-24 to 2026-12-01, for: choosing the
  local models and the run plan; the local-model support in the harness (reasoning on/off, seed and temperature on every
  call, cut-off reply counts in `tradingsimbench/agents/clients.py` and `llm.py`, machine records in
  `tradingsimbench/local_env.py`, configs in `configs/models_local_small.json`, tests in `tests/test_local_models.py`);
  the Colab notebook for the gemma4:26b runs (`tools/colab_gemma26.ipynb`); setting up, launching and monitoring the
  runs on my laptop and on Colab; the analysis script `tools/analyze_open_models.py`; converting the results to the
  official format; and adding references and fixing section headings on the site. Claude explained concepts, checked
  figures against the result files and suggested example wording for my paragraphs in Results (local models and
  gemma4:26b), Limitations, the Overview and the Benchmark card, which were rewritten by hand.

## Status / honesty notes

- Engine, cases, composites and harness are unit-tested (283 tests), including RNG-stream
  independence from agent actions and full-horizon finiteness for every market x IC.
- All five published models and the supplementary gemma4:26b runs have been run live; the plan is complete (1,355 runs, none missing).
- Known protocol gap: tool results for Haiku, nano and the local models predate the per-day `info` history in the sandbox,
  so M5 EPS history was unavailable through the tool (design bible v0.8; not re-run).
- Opus ran as claude-opus-5 with thinking disabled, plain variant only, one seed.
- Case 11 (options), futures/swaps and multi-agent play are deferred.
- "Leverage" is used as a technical term in finance
