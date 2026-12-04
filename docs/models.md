# Models and costs

Source of truth: `configs/models.json` (exact request settings), `tradingsimbench/agents/clients.py`
(adapters, pricing, ledger), `design_bible.txt` section 10.4 and 11. Prices are USD per million
tokens. **Every number here that depends on a provider price should be re-checked before a paid run**:
Anthropic prices and model IDs come from the Claude API model table (cached 2026-11-03);
the gpt-5-nano price ($0.05 in / $0.40 out / $0.005 cached input) was checked against OpenAI's pricing page by a teammate on 2026-11-24.

## 1. The five published models

| Key | Model (exact ID) | Where it runs | Input $/M | Output $/M | Role | Per-model cap |
|---|---|---|---|---|---|---|
| `qwen35` | `qwen3.5:4b` | Ollama, `http://localhost:11434/v1` | 0 | 0 | free, small, hybrid thinking | none (free) |
| `gemma4` | `gemma4:e4b` | Ollama, `http://localhost:11434/v1` | 0 | 0 | free, small, hybrid thinking | none (free) |
| `nano` | `gpt-5-nano` | OpenAI, `https://api.openai.com/v1` (`OPENAI_API_KEY`) | 0.05 | 0.40 | cheapest API | $11 |
| `haiku` | `claude-haiku-5-5` | Anthropic, `https://api.anthropic.com/v1` (`ANTHROPIC_API_KEY`) | 0.10 (<=100K-token prompts; 0.50 beyond) | 0.50 (2.50 beyond) | cheap, usable modern model | $15 |
| `opus` | `claude-opus-5` | Anthropic, same endpoint | 5.00 | 25.00 | the one "slightly expensive" model | $22 |

Global hard cap: **$50** via the environment variable `TSB_MAX_BUDGET_USD` (default 50). Per-model caps sum to
$48. The roster of local models changed on 2026-11-27 (see section 4): the first two tiny models were too small to follow the tool protocol. Cache pricing: Opus cache reads $0.20/M (not assumed in estimates: our stable prefix, about 300
tokens, is far below providers' minimum cacheable size); Haiku/nano cache prices are not used.

## 2. Variants and how they map to each provider

Four agent variants share the same prompt wording: **plain** (no reasoning, no tools), **reasoning**
(provider-default reasoning), **tools** (a Python tool over the full history, no reasoning), **both**.
The reasoning switch is a request-body fragment in `models.json`:

| Model | `reasoning_on` (reasoning, both) | `reasoning_off` (plain, tools) | Variants run |
|---|---|---|---|
| qwen35 | `{"reasoning_effort": "medium"}` | `{"reasoning_effort": "none"}` | plan: plain and tools; reasoning only a 10-day sample (see below) |
| gemma4 | `{"reasoning_effort": "medium"}` | `{"reasoning_effort": "none"}` | all four |
| nano | `{"reasoning_effort": "low"}` (was medium until 2026-11-27) | `{"reasoning_effort": "minimal"}` | all four |
| haiku | `{"thinking": {"type": "adaptive"}}` | `{"thinking": {"type": "disabled"}, "output_config": {"effort": "low"}}` | all four |
| opus | `{"thinking": {"type": "adaptive"}}` | `{"thinking": {"type": "disabled"}}` | plain only (3 ICs x M1-M5, 1 seed); the reasoning arm was removed 2026-11-27 for budget |

Important per-model facts:
- **Opus is claude-opus-5 with thinking disabled for plain (owner decision 2026-11-27).** Per the Claude API docs, Opus 5
  accepts `thinking: {"type": "disabled"}` at effort high or below (the default effort is high), so "plain" is a true
  no-reasoning reference; Opus 5.5 cannot disable thinking, so its plain run could only be lowest effort. Opus 5 has **not
  been called yet** (the 2026-11-27 smoke test was on Opus 5.5): repeat the ping and smoke test, and re-measure its output
  tokens per call (the planner still assumes 270, carried over from the Opus 5.5 smoke test, which included hidden thinking).
  Opus keeps the standard 20-day prompt window so it stays comparable with the other models.
- Claude 5.5 and Opus 5 models reject `budget_tokens` and non-default sampling parameters, so no temperature is sent
  to them; `thinking: adaptive` is used instead.
- **Reply budget (decided 2026-11-27):** the base is **1,000 output tokens** (was 400: Haiku and Opus wrote analysis
  before the JSON and were cut off, which produced invalid retries). Reasoning variants add `reasoning_extra_tokens`
  on top: 7,000 (nano, low effort), 3,000 (haiku, qwen35, gemma4) and 6,000 (opus). Tool variants add 600. Thinking is
  billed as output; the limit is a ceiling, so unused room costs nothing.
- **Tool reminder (decided 2026-11-27):** tools and both variants get one extra line at the end of each daily message
  ("You may first analyse the full history with Python: reply with only {"tool":"python","code":"..."} ..."). With the
  tool text only in the system prompt, Haiku made 0 tool calls in 150 runs; with the line, `haiku:tools` made 3,927 calls
  in 75 of 75 runs (`haiku:both` 51 calls in 35 of 75 runs). Source: the haiku5.5 branch's results.
- **nano uses low reasoning effort (decided 2026-11-27):** at medium, gpt-5-nano often spent its whole 4,000-4,600-token
  budget thinking and returned no JSON (retries, sometimes fallbacks). A 3-day diagnostic (one run per cell) cost
  $0.0028 at low and $0.0186 at medium, with about 3K versus 19-26K output tokens. The medium behaviour is a finding to
  report, not a bug. Source: the gpt-5-nano branch.
- **Local models:** `qwen35` and `gemma4` are hybrid-thinking: `reasoning_effort` none/medium switches thinking off/on
  on the same weights; temperature 0.6 (greedy decoding can make thinking loop). In the teammates' smoke test qwen3.5:4b
  never finished thinking inside its budget, so its reasoning variants are reported as a finding (a 10-day sample), and
  the plan runs qwen35 plain and tools only (tools on IC-A first). Local-only request options (from the local-models-4b
  branch, integrated 2026-11-29): `reasoning_fallback: false` (an empty answer is invalid; the thinking text is stored in
  transcripts but never scored), `send_seed: true` (the run seed is sent so sampling is repeatable) and
  `temperature_with_reasoning: true`. Inline `<think>` blocks are split from the answer. Local results come from mixed
  hardware (Apple M4 Pro, Colab L4, Colab G4); `python -m tradingsimbench env-info` records the setup.
- **gpt-5-nano details (from the gpt-5-nano branch):** prices were checked on 2026-11-24 against the OpenAI pricing page
  ($0.05 / $0.40 per million input/output tokens, cached input $0.005). The published id stays `gpt-5-nano` (snapshot
  `gpt-5-nano-2025-08-07`); the model page marks that alias deprecated, so do not silently switch to a newer nano id,
  because price and behaviour differ. `reasoning_effort=minimal` (plain and tools) is the lowest published setting and
  still allows reasoning tokens: it is not "reasoning off". Reasoning tokens count against `max_completion_tokens` and are
  billed as output. Ceilings sent to the API: plain 1,000, tools 1,600, reasoning 8,000, both 8,600 (set after the
  2026-11-25 five-day medium pilot: 4,000/4,600 cut off the visible JSON, 8,000/8,600 let every pilot day return a
  portfolio). OpenAI responses have no separate reasoning text field: an empty `gpt-5-nano` completion is logged as
  empty and hidden reasoning is never parsed as the portfolio.
- **nano-only retry wording:** nano's config sets `agent.truncation_retry_hint=true`: after a reply that was cut off
  (`finish_reason=length`) the retry message gets one extra sentence asking for one compact JSON object. This is the only
  per-model difference in prompt wording; everything else in the prompts is identical across models.
- A model may be listed in `variants` to restrict what can run; unsupported variants are skipped, not failed.

### Optional (legacy): structured output for the original tiny models
`configs/models_local_structured.json` adds `qwen_s` and `deepseek_s` (qwen2.5:0.5b and deepseek-r1:1.5b, now retired from the plan; their entries live in `configs/models_tiny_legacy.json`) with
`"structured_output": true`. For the *plain* variant the request carries an OpenAI-style `response_format`
JSON schema (keys = the listed tickers, values = non-negative integers, no other keys), which Ollama enforces
by constrained decoding, so format failures disappear. Not the published setup, and its invalid-action rates
carry no information. Try it with
`python -m tradingsimbench run configs/local_structured_quick.json --models configs/models_local_structured.json`.
Not applied to reasoning or tool variants, which must be able to emit other JSON. Not verified against a live Ollama here.

## 3. Cost estimates

Estimator: `python -m tradingsimbench budget configs/official.json --models configs/models.json`.
Prompt size is measured on a real prompt (market M1, IC-A: about 1,200 input tokens per plain call, 9
instruments). **Output, reasoning and tool token counts are assumptions**: plain output 12 + 8 per
instrument (about 84 tokens), reasoning +800 tokens, tools 1.5 extra rounds per day (each +200 output,
input x2.65), 3% retry overhead. Real spend comes from provider usage and is the only authority.

**Per-model overrides.** A model's entry in `configs/models.json` may carry `token_assumptions`
(keys of `tradingsimbench/budget.py` `DEFAULTS`, e.g. `plain_out_tokens`). Opus uses
`plain_out_tokens: 270` (measured in the 2026-11-27 smoke test: 892 output tokens over 4 calls; 'plain' is
lowest effort but still writes prose before the JSON, so the default of about 84 was too low). Opus runs plain only, so its
reasoning-token cost is not needed. The planner prints **OVER CAP** and a warning when a model's estimate
exceeds its `budget_usd`.

**Cost per run (market M1, IC-A prompt size, estimates):**

| Model | Variant | Input tok/call | Output tok/call | $ per 63-day run | $ per 756-day run |
|---|---|---|---|---|---|
| nano | plain | 1,168 | 84 | 0.006 | 0.07 |
| nano | reasoning | 1,168 | 1,084 | 0.032 | 0.38 |
| nano | tools | 3,182 | 384 | 0.020 | 0.24 |
| nano | both | 3,182 | 1,384 | 0.046 | 0.55 |
| haiku | plain | 1,168 | 84 | 0.010 | 0.12 |
| haiku | reasoning | 1,168 | 884 | 0.036 | 0.44 |
| haiku | tools | 3,182 | 384 | 0.033 | 0.40 |
| haiku | both | 3,182 | 1,184 | 0.059 | 0.71 |
| opus | plain | 1,168 | 270 | 0.82 | 9.80 |
| opus | reasoning | 1,168 | 1,070 | 2.11 | 25.38 |
| opus | tools | 3,182 | 570 | 1.96 | 23.48 |
| opus | both | 3,182 | 1,370 | 3.25 | 39.06 |

**Planned spend per model (configs/official.json, estimates):**

| Model | API calls | Estimated USD | Cap |
|---|---|---|---|
| qwen35 | 2,845 | 0 | - |
| gemma4 | 7,560 | 0 | - |
| nano | 30,240 | 9.01 | 11 |
| haiku | 30,240 | 12.46 | 15 |
| opus | 1,260 | 12.46 | 22 |
| **Total paid** | | **33.92** | hard cap 50 |

Why Opus has so few runs: one 756-day Opus run costs about $9.80 (plain) to $25 (reasoning) in the planner (corrected 2026-12-04; the earlier $4.7 and $17 predate the prompt changes; the measured $0.97 per 63-day plain run would scale to about $11.60), so Opus
runs only the 63-day common horizon, one seed, plain only on all ICs (the reasoning arm, planned on IC-B only, was removed on 2026-11-27 to save about $8.5 and the guesswork in its token cost). The opus reasoning/tools/both rows above are shown for reference only. Its variance
band is borrowed from the cheaper models and must be labelled as such.

## 4. Candidates considered

| Model | Price (in / out, per M) | Decision |
|---|---|---|
| qwen3.5:4b (Ollama) | free | **picked 2026-11-27**: small hybrid-thinking model; plain and tools in the plan, reasoning reported as a finding |
| gemma4:e4b (Ollama) | free | **picked 2026-11-27**: small hybrid-thinking model; all four variants (the team's main local model) |
| gemma4:26b (cloud GPU, Colab) | free to us | explored on the local-models-4b branch (all variants, 7K reasoning budget); not part of this plan |
| qwen2.5:0.5b, deepseek-r1:1.5b (Ollama) | free | **retired 2026-11-27**: too small to follow the tool protocol or finish reasoning (kept in `configs/models_tiny_legacy.json`) |
| gpt-5-nano | 0.05 / 0.40 | **picked**: cheapest API model; price checked by a teammate 2026-11-24; reasoning effort low |
| claude-haiku-5-5 | 0.10 / 0.50 | **picked**: cheap, modern, can fully disable thinking |
| claude-sonnet-5-5 | 2.00 / 10.00 | not picked: natural sixth model if the budget is raised |
| claude-opus-5 | 5.00 / 25.00 | **picked 2026-11-27**: the one pricier model; thinking can be disabled, so plain is a true no-reasoning reference |
| claude-opus-5-5 | 4.00 / 20.00 | used for the first smoke test; replaced by Opus 5 (Opus 5.5 cannot disable thinking, so its plain run could only be lowest effort) |
| claude-fable-5-2 | 8.00 / 40.00 | not picked: outside the budget |

## 4b. Local run time (from the teammates' notes, local-models-4b branch)
Per-stage estimates written into `configs/official.json` by the teammates (Apple M4 Pro; their numbers, not measured here):
gemma4 tools about 4 h, qwen35 tools on IC-A about 3 h, gemma4 both about 6 h, gemma4 reasoning about 6 h, the 10-day qwen35
reasoning sample about 0.5 h, seed 1 core comparison about 7 h, qwen35 tools make-up on IC-B and IC-C about 6 h. Those add up to
about 32.5 h; the plain stage (done earlier on their side) and the last seed-1 stage (gemma4 tools/both, qwen35 plain) have no
estimate and add roughly another 12-15 h, so the whole local plan is about 45-48 h of continuous running. Seed 0 alone
(stages 0-5 and the qwen35 make-up) is about 28 h. Speed is roughly 15 s per call for gemma4 tools and 23 s for gemma4
reasoning/both, and 34 s per call for qwen35 tools. A 756-day local run would be about 12 times longer, which is why no
local model runs the full horizon. Record the setup (Ollama version, model digests, quantization, context length, chip) next to the results; that
`env-info` command is on the local-models-4b branch and is not integrated here yet.

## 5. Reproducibility notes per model
Record in every result file: model ID string, variant, `reasoning_on/off` payloads, date of the run,
provider-reported usage (`usage` and `run_usd` fields). Provider model versions can change under the same
ID; the date of the run is part of the experiment record. Transcripts (gzipped) are kept for paid models.

## 6. Local models for the deadline plan (added 2026-11-24, pending team sign-off)
`configs/models_local_small.json` replaces the local half of the published setup for the 5-day plan:

| Key | Model | Variants run | Why |
|---|---|---|---|
| `gemma4` | `gemma4:e4b` | all four | hybrid thinking: `reasoning_effort` `none`/`medium` switches thinking off/on on the same weights; finishes thinking within the budget |
| `qwen35` | `qwen3.5:4b` | plain, tools (+ a reasoning sample on IC-A/M1) | same switch, but in the smoke test all reasoning replies were cut off at the 3,000-token budget, so its reasoning variants are reported as a finding |
| `qwen`, `deepseek` | `qwen2.5:0.5b`, `deepseek-r1:1.5b` | not in the plan | original tiny models; kept in the config only for the optional `local_day.json` |

Local-only request settings (all keys of `models_local_small.json`):
- `reasoning_fallback: false`: the thinking text is stored in transcripts (`reasoning`) but never scored; an
  empty answer is invalid. (`models.json` keeps the legacy fallback for comparability with earlier runs.)
- `send_seed: true`, `temperature_with_reasoning: true`: the run seed and temperature are sent on every call,
  including reasoning calls, so local runs are repeatable. Temperature 0.6 for the hybrid models (greedy decoding
  can make thinking loop).
- Reasoning gets 3,000 extra tokens on the 1,000-token base (4,000 total), the same budget as nano, haiku and deepseek in `models.json`. Tools add 600. The tool variants include the v0.4 daily tool reminder from the `haiku5.5` branch. Replies cut off at the cap are counted in
  `usage.truncated_replies` and the transcript records `finish_reason`.

Specs: `smoke_local_small.json` (3 days, timing check), `local_5day.json` (63 days, M1-M5, 3 ICs; stages in
priority order: plain, gemma4 reasoning, tools, gemma4 both, qwen35 reasoning sample, then seed 1; about 14 h for
seed 0 and 11 h for seed 1 on an M4 Pro), `local_day.json` (optional: tiny models in their native modes). Before a run, record the setup with
`python -m tradingsimbench env-info` (Ollama version, model digests, quantization, context length, chip) and
commit `results/local/env_info.json` with the results.

## 7. Supplementary local models (added 2026-11-29, integration of the local branch)
These two keys are **not** part of the five published models. They are a free, larger-model supplement run by a
teammate on a Colab GPU; they appear on the site as extra rows and never change the five-model comparison.

| Key | Model | Reasoning budget | Runs present |
|---|---|---|---|
| `gemma4_26b` | `gemma4:26b` | 1,000 base + 3,000 | plain and tools, 63 days, IC x M1-M5, seeds 0-1 (30 each); one 10-day reasoning and one 10-day both sample (IC-A, M1) |
| `gemma4_26b_7k` | `gemma4:26b` | 1,000 base + 6,000 (the "7k" ceiling) | one 10-day pilot per variant; reasoning and both, 63 days, seed 0 only (15 each) |

Same local request settings as section 6 (`reasoning_fallback: false`, `send_seed`, temperature 0.6). Cost is $0;
the budget planner counts their calls and tokens but no dollars. Hardware differs from the 4B runs (cloud GPU
versus an M4 Pro); this is recorded in `results/local/env_info.json` and noted in the design bible v0.8.
