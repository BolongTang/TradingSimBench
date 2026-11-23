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
  on top of 400 base tokens; the tool variants get +600. Thinking is billed as output.
- Local models use `max_tokens`, temperature 0; deepseek returns its answer in a `reasoning` field on some
  Ollama versions (handled by the adapter).
- A model may be listed in `variants` to restrict what can run; unsupported variants are skipped, not failed.

## 3. Cost estimates

Estimator: `python -m tradingsimbench budget configs/official.json --models configs/models.json`.
Prompt size is measured on a real prompt (market M1, IC-A: about 1,100 input tokens per plain call, 9
instruments). **Output, reasoning and tool token counts are assumptions**: plain output 12 + 8 per
instrument (about 84 tokens), reasoning +800 tokens, tools 1.5 extra rounds per day (each +200 output,
input x2.65), 3% retry overhead. Real spend comes from provider usage and is the only authority.

**Cost per run (market M1, IC-A prompt size, estimates):**

| Model | Variant | Input tok/call | Output tok/call | $ per 63-day run | $ per 756-day run |
|---|---|---|---|---|---|
| nano | plain | 1,104 | 84 | 0.006 | 0.07 |
| nano | reasoning | 1,104 | 884 | 0.027 | 0.32 |
| nano | tools | 3,008 | 384 | 0.020 | 0.24 |
| nano | both | 3,008 | 1,184 | 0.040 | 0.49 |
| haiku | plain | 1,104 | 84 | 0.010 | 0.12 |
| haiku | reasoning | 1,104 | 884 | 0.036 | 0.43 |
| haiku | tools | 3,008 | 384 | 0.032 | 0.38 |
| haiku | both | 3,008 | 1,184 | 0.058 | 0.70 |
| opus | plain | 1,104 | 84 | 0.40 | 4.75 |
| opus | reasoning | 1,104 | 884 | 1.43 | 17.21 |
| opus | tools | 3,008 | 384 | 1.28 | 15.35 |
| opus | both | 3,008 | 1,184 | 2.32 | 27.81 |

**Planned spend per model (configs/official.json, estimates):**

| Model | API calls | Estimated USD | Cap |
|---|---|---|---|
| qwen | 64,260 | 0 | - |
| deepseek | 128,520 | 0 | - |
| nano | 30,240 | 8.08 | 11 |
| haiku | 30,240 | 12.15 | 15 |
| opus | 1,260 | 13.34 | 22 |
| **Total paid** | | **33.57** | hard cap 50 |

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
