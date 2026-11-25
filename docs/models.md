# Models and costs

Source of truth: `configs/models.json` (exact request settings), `tradingsimbench/agents/clients.py`
(adapters, pricing, ledger), `design_bible.txt` section 10.4 and 11. Prices are USD per million
tokens. **Every number here that depends on a provider price should be re-checked before a paid run**:
Anthropic prices and model IDs come from the Claude API model table (cached 2026-11-03);
the gpt-5-nano price comes from public price trackers (confirmed acceptable by the owner on 2026-11-23).

## 1. The five published models

| Key | Model (exact ID) | Where it runs | Input $/M | Output $/M | Role | Per-model cap |
|---|---|---|---|---|---|---|
| `qwen` | `qwen2.5:0.5b` | Ollama, `http://localhost:11434/v1` | 0 | 0 | free, tiny, non-reasoning | none (free) |
| `deepseek` | `deepseek-r1:1.5b` | Ollama, `http://localhost:11434/v1` | 0 | 0 | free, tiny, always-reasoning | none (free) |
| `nano` | `gpt-5-nano` | OpenAI, `https://api.openai.com/v1` (`OPENAI_API_KEY`) | 0.05 | 0.40 | cheapest API | $11 |
| `haiku` | `claude-haiku-5-5` | Anthropic, `https://api.anthropic.com/v1` (`ANTHROPIC_API_KEY`) | 0.10 (<=100K-token prompts; 0.50 beyond) | 0.50 (2.50 beyond) | cheap, usable modern model | $15 |
| `opus` | `claude-opus-5-5` | Anthropic, same endpoint | 4.00 | 20.00 | the one "slightly expensive" model | $22 |

Global hard cap: **$50** via the environment variable `TSB_MAX_BUDGET_USD` (default 50). Per-model caps sum to
$48. Cache pricing: Opus cache reads $0.20/M (not assumed in estimates: our stable prefix, about 300
tokens, is far below providers' minimum cacheable size); Haiku/nano cache prices are not used.

## 2. Variants and how they map to each provider

Four agent variants share the same prompt wording: **plain** (no reasoning, no tools), **reasoning**
(provider-default reasoning), **tools** (a Python tool over the full history, no reasoning), **both**.
The reasoning switch is a request-body fragment in `models.json`:

| Model | `reasoning_on` (reasoning, both) | `reasoning_off` (plain, tools) | Variants run |
|---|---|---|---|
| qwen | `{}` (no reasoning mode exists) | `{}` | plain, tools only |
| deepseek | `{"reasoning_effort": "medium"}` | `{"reasoning_effort": "none"}` (unverified: Ollama may ignore it) | all four |
| nano | `{"reasoning_effort": "medium"}` | `{"reasoning_effort": "minimal"}` | all four |
| haiku | `{"thinking": {"type": "adaptive"}}` | `{"thinking": {"type": "disabled"}, "output_config": {"effort": "low"}}` | all four |
| opus | `{"thinking": {"type": "adaptive"}}` | `{"output_config": {"effort": "low"}}` | plain (all ICs), reasoning (IC-B only) |

Important per-model facts:
- **Opus 5.5 cannot disable thinking.** Its "plain" run is *lowest effort* (`effort: low`), accepted by the
  owner as the "no reasoning" reference (2026-11-23). Its reasoning variant uses adaptive thinking at the
  default effort (`medium`).
- Claude 5.5 models reject `budget_tokens` and non-default sampling parameters, so no temperature is sent
  to them; `thinking: adaptive` is used instead.
- Reasoning variants get extra output room: `reasoning_extra_tokens` = 3,000 (nano, haiku, deepseek) and 6,000 (opus)
  on top of 1,000 base tokens; the tool variants get +600. Thinking is billed as output.
  (Base raised from 400 to 1,000 on 2026-11-23, before any official run: in the smoke test Haiku's plain
  replies wrote analysis before the JSON and were cut off at 400 tokens; Opus "plain" also spends its
  low-effort thinking from this budget. `max_tokens` is a ceiling, so this barely changes cost.)
- Local models use `max_tokens`, temperature 0; deepseek returns its answer in a `reasoning` field on some
  Ollama versions (handled by the adapter).
- A model may be listed in `variants` to restrict what can run; unsupported variants are skipped, not failed.

### Optional: structured output for local models
`configs/models_local_structured.json` adds `qwen_s` and `deepseek_s` (the same Ollama models) with
`"structured_output": true`. For the *plain* variant the request carries an OpenAI-style `response_format`
JSON schema (keys = the listed tickers, values = non-negative integers, no other keys), which Ollama enforces
by constrained decoding, so format failures disappear. Not the published setup, and its invalid-action rates
carry no information. Try it with
`python -m tradingsimbench run configs/local_structured_quick.json --models configs/models_local_structured.json`.
Not applied to reasoning or tool variants, which must be able to emit other JSON. Not verified against a live Ollama here.

## 3. Cost estimates

Estimator: `python -m tradingsimbench budget configs/official.json --models configs/models.json`.
Prompt size is measured on a real prompt (market M1, IC-A: about 1,100 input tokens per plain call, 9
instruments). **Output, reasoning and tool token counts are assumptions**: plain output 12 + 8 per
instrument (about 84 tokens), reasoning +800 tokens, tools 1.5 extra rounds per day (each +200 output,
input x2.65), 3% retry overhead. Real spend comes from provider usage and is the only authority.

**Cost per run (market M1, IC-A prompt size, estimates):**

| Model | Variant | Input tok/call | Output tok/call | $ per 63-day run | $ per 756-day run |
|---|---|---|---|---|---|
| nano | plain | 1,132 | 84 | 0.006 | 0.07 |
| nano | reasoning | 1,132 | 884 | 0.027 | 0.32 |
| nano | tools | 3,085 | 384 | 0.020 | 0.24 |
| nano | both | 3,085 | 1,184 | 0.041 | 0.49 |
| haiku | plain | 1,132 | 84 | 0.010 | 0.12 |
| haiku | reasoning | 1,132 | 884 | 0.036 | 0.43 |
| haiku | tools | 3,085 | 384 | 0.032 | 0.39 |
| haiku | both | 3,085 | 1,184 | 0.058 | 0.70 |
| opus | plain | 1,132 | 84 | 0.40 | 4.83 |
| opus | reasoning | 1,132 | 884 | 1.44 | 17.29 |
| opus | tools | 3,085 | 384 | 1.30 | 15.59 |
| opus | both | 3,085 | 1,184 | 2.34 | 28.05 |

**Planned spend per model (configs/official.json, estimates):**

| Model | API calls | Estimated USD | Cap |
|---|---|---|---|
| qwen | 64,260 | 0 | - |
| deepseek | 128,520 | 0 | - |
| nano | 30,240 | 8.14 | 11 |
| haiku | 30,240 | 12.29 | 15 |
| opus | 1,260 | 13.48 | 22 |
| **Total paid** | | **33.91** | hard cap 50 |

Why Opus has so few runs: one 756-day Opus run costs about $4.7 (plain) to $17+ (reasoning), so Opus
runs only the 63-day common horizon, one seed, plain on all ICs and reasoning on IC-B only. Its variance
band is borrowed from the cheaper models and must be labelled as such.

## 4. Candidates considered

| Model | Price (in / out, per M) | Decision |
|---|---|---|
| qwen2.5:0.5b (Ollama) | free | **picked**: smallest usable local model; expect many invalid answers (that is data) |
| deepseek-r1:1.5b (Ollama) | free | **picked**: small local reasoning model |
| llama3.2:1b (Ollama) | free | not picked: redundant with qwen |
| gpt-5-nano | 0.05 / 0.40 | **picked**: cheapest API model; price from trackers; owner accepted |
| claude-haiku-5-5 | 0.10 / 0.50 | **picked**: cheap, modern, can fully disable thinking |
| claude-sonnet-5-5 | 2.00 / 10.00 | not picked: natural sixth model if the budget is raised |
| claude-opus-5-5 | 4.00 / 20.00 | **picked**: the one pricier model (owner's example "Opus 5") |
| claude-fable-5-2 | 8.00 / 40.00 | not picked: outside the budget |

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
