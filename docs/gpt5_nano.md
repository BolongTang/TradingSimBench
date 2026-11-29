# GPT-5 nano runs

This is the operator guide for the `gpt-5-nano` branch. It runs only `gpt-5-nano`. It does not call Claude or Ollama.

The branch is based on `haiku5.5`, which already contains the shared experiment code, the 1,000-token output ceiling, and the daily tool reminder. Results go to `results/nano/`, not into `results/official/`.

## What each variant sends

`reasoning_effort` cannot be turned off for this model. The published condition is:

| Variant | `reasoning_effort` | `max_completion_tokens` |
|---|---|---|
| `llm:nano:plain` | `minimal` | 1,000 |
| `llm:nano:tools` | `minimal` | 1,600 |
| `llm:nano:reasoning` | `low` | 8,000 |
| `llm:nano:both` | `low` | 8,600 |

The 8,000 and 8,600 ceilings are a deliberate nano setting from the 2026-11-25 five-day pilot (`results/diag/nano_medium_ceiling/`). At 4,000 and 4,600, medium reasoning often filled the budget and returned no JSON. At 8,000 and 8,600, all 10 pilot decision-days returned a portfolio. Plain and tools were not raised. On 2026-11-25 reasoning and both were switched from medium to low. The stopped medium run is kept in `results/nano/` and copied to `results/diag/nano_medium_63/`. Plain and tools stay `minimal`. The daily tool reminder is unchanged and is still sent only for `tools` and `both`. Haiku and the other models keep their own ceilings.

`minimal` still allows some reasoning tokens. Those tokens count against `max_completion_tokens` and are billed as output. The prices in `configs/models.json` were checked against the OpenAI pricing page on 2026-11-24: **$0.05 / $0.40 per million input/output tokens**, cached input **$0.005**. The request uses the published id `gpt-5-nano` (snapshot `gpt-5-nano-2025-08-07`). Do not switch to a newer nano model; the price is different.

Plain and reasoning prompts do not mention the Python tool. `tools` and `both` do, including the reminder at the end of the daily message. The harness executes a tool call. It does not invent tool calls if the model never asks.

## Install

The default `python3` on this machine has an x86_64 NumPy and cannot import it. A local virtualenv is already at `.venv` (gitignored). From the repo root:

```bash
source .venv/bin/activate
python -m pytest -q
```

If you are on another machine:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
python -m pytest -q
```

## API key and billing

ChatGPT and the API platform are billed separately. A ChatGPT subscription does not pay for these requests. Some paid ChatGPT plans can grant promotional API credits to a linked API organization; those credits expire and show up only on the API billing page. Do not assume they are there.

Do this in a browser. Do not paste the key into chat, a config file, or a commit.

1. Sign in at [platform.openai.com](https://platform.openai.com/).
2. Create a key at [API keys](https://platform.openai.com/api-keys). Copy it once; the site will not show it again.
3. Open [API billing](https://platform.openai.com/settings/organization/billing). Add a payment method, then buy prepaid credits. The minimum purchase is $5. **Turn off "Use auto-reload"** before you confirm. Auto-reload buys more credits automatically and is not a spending cap.
4. On this computer, from the repo root:

```bash
cp .env.example .env
chmod 600 .env
```

Open `.env` in an editor and set `OPENAI_API_KEY` to the key. Leave these lines as they are unless you want a different local cap:

```bash
TSB_MAX_BUDGET_USD=11
TSB_BUDGET_MARGIN_USD=1
```

`.env` is gitignored. The program loads it and never prints it. A variable already set in the shell wins over `.env`.

5. The first paid check, only after you say to run it, is one tiny request. Worst case is well under $0.01:

```bash
python -m tradingsimbench ping nano --models configs/models_nano.json
```

A successful reply looks like a short JSON object, plus `tokens in=... out=...` and `cost=$...`. `reasoning_effort` for this ping is minimal unless you add `--reasoning`.

6. Watch the real balance at [Usage](https://platform.openai.com/settings/organization/usage) and the billing overview. The numbers printed by this repo are estimates from token counts. The OpenAI invoice is the actual spend. A positive balance does not raise rate limits; those are separate, under organization limits.

7. If a request fails with `credit_balance_exhausted` or another billing code, the run stops and keeps its checkpoint. It does not retry that error. Buy more credits on the billing page (Buy credits / Add to credit balance), wait a few minutes, then resume with the same command. You do not need a new run id.

The local cap (`TSB_MAX_BUDGET_USD`, default $50 if unset) is also separate from the prepaid balance. This branch's recommended cap is **$11**, with a **$1** margin, so the runner stops while about $1 of that cap is still unused. The runner will not raise the cap by itself. A prepaid balance can go slightly negative for usage that lands after the last credit is gone; that amount is deducted from the next purchase. The local cap is what stops the process first.

## Cost estimates, not invoices

The planner's "API calls" count is one call per trading day. The dollar figure also assumes about 84 output tokens for a plain answer, 800 extra for reasoning, 1.5 tool rounds on tool variants, and 3% retry overhead. Real reasoning tokens can be higher. `max_completion_tokens` is only a ceiling.

| Run | Decision-days | Planner estimate |
|---|---:|---:|
| Smoke, 3 days, 4 variants, 1 market, 1 seed | 12 | $0.004 |
| Tool check, 10 days, `tools` and `both` | 20 | $0.010 |
| 63-day official nano grid | 18,900 | $7.06 |
| 756-day official nano grid (plain only) | 11,340 | $1.08 |
| 63-day and 756-day together | 30,240 | $8.14 |

The 63-day split is plain $0.45, reasoning $2.01, tools $1.53, both $3.08. That $8.14 matches the nano line of the published plan and is under the $11 model cap.

The planner figure assumes about 800 reasoning tokens. The five-day medium pilot, at the 8,000/8,600 ceilings, cost about $0.0037 per reasoning decision-day and $0.0035 per both decision-day. Scaled to the official grid that is about $36 for the 63-day and 756-day runs together, with a conservative reading near $53 if every day costs as much as the most expensive pilot day. The local cap stays $11 with a $1 margin until it is explicitly raised. A run stops when recorded spend plus the margin reaches $11, keeps its checkpoints, and continues from the same command after the cap or the prepaid balance is increased. The runner does not raise the cap and does not buy credits.

## Commands

Smoke (four variants, 3 days). This spends real money, about half a cent at the planner's assumption:

```bash
python -m tradingsimbench run configs/smoke_nano.json --models configs/models_nano.json
```

Optional tool check after the smoke looks healthy:

```bash
python -m tradingsimbench run configs/tooltest_nano.json --models configs/models_nano.json
```

One command resumes the 63-day low grid only. It does not resume the stopped medium run and it does not start the 756-day grid. It reads the cap from `.env` and does not raise it. If an experiment process is already running, it exits instead of starting a second one. Sleep, a lost connection, or Ctrl+C leaves the checkpoints in place; run the same command again.

```bash
scripts/resume_nano.sh
```

Progress, ETA, and spend, with no API calls. The ETA is computed from finished-run timings and recorded token cost, separately for plain, reasoning, tools, and both. A variant without a finished run or at least two checkpointed days is marked insufficient data. The 756-day figure is scaled from the 63-day plain pace until a 756-day run has finished. A process that is already running keeps its old log until it exits and the same command resumes it; this status view updates immediately.

```bash
scripts/resume_nano.sh status
```

The separate grid commands are the same work, one file at a time:

```bash
python -m tradingsimbench resume configs/nano_63_low.json --models configs/models_nano.json
```

Do not resume `configs/nano_63.json`. That output directory is the stopped medium run. Do not start `configs/nano_756.json` from this command.

Pause: press Ctrl+C once. The current request is allowed to finish, then the process stops before the next one. Exit code 130. Press Ctrl+C a second time only if you need to abort immediately; the request in flight may be billed without being saved.

Resume is the same command. `resume` is an alias:

```bash
python -m tradingsimbench resume configs/nano_63_low.json --models configs/models_nano.json
```

Progress and recorded spend:

```bash
python -m tradingsimbench status configs/nano_63_low.json
python -m tradingsimbench report results/nano_low/nano_63_low.jsonl
```

`status` reads `results/nano_low/usage.jsonl`. That file starts with the dollars already recorded for the medium run, then appends each new low call. It is the running total of calls, input tokens, output tokens, reasoning tokens, truncations, and estimated dollars, including unfinished runs. It is not reset when you start the program again. The medium ledger in `results/nano/usage.jsonl` is left unchanged.

## What a resume does

After each completed trading day the runner writes `results/nano_low/checkpoints/<run>.json` atomically. The id includes the initial condition, market, variant, seed, and horizon. The file holds the day, cash, holdings, fees, debt-related accounting, the targets needed to replay the market, the RNG path (replayed from the seed and those targets), tool counters, and invalid-answer counts. The next day's prompt is rebuilt from that state, which is how the agent already works.

Each model response is also appended to `usage.jsonl` and to a write-ahead log before the next call. On restart:

- a run with `status: ok` is skipped
- an unfinished run replays its saved days with no model calls
- responses already flushed for the unfinished day are reused, not sent again
- the checkpoint is checked against this code, the prompt, the model settings, and the saved cash and holdings
- if those do not match, the program stops and leaves the file in place

Checkpoints are gitignored because they are local resume state. Copy `results/nano_low/checkpoints/` if you move machines. Deleting them does not delete finished result lines, but an unfinished run would start over and pay for those days again. The usage ledger would still count the earlier spend against the cap. The medium checkpoints under `results/nano/checkpoints/` are not read by the low grid.

One billed request can still be repeated. If OpenAI charges a call and the process dies before that response is flushed, or a timeout lands after the server has already done the work, the resume has no copy of the answer and sends the call again. That loss is limited to the unsaved tail of the current day, not the days already checkpointed. Billing and quota errors are not retried. Rate limits use exponential backoff, capped at 30 seconds, and then the run can be resumed later.

## Files

| Path | Role |
|---|---|
| `configs/models_nano.json` | nano only; other model names fail instead of calling them |
| `configs/smoke_nano.json` | 3-day smoke |
| `configs/tooltest_nano.json` | 10-day tool check |
| `configs/nano_63_low.json` | live 63-day grid, reasoning and both at low |
| `configs/nano_63.json` | stopped medium grid; do not resume |
| `configs/nano_756.json` | 756-day plain grid; not started by the resume command |
| `results/nano_low/*.jsonl` | live scores, one line per finished or stopped attempt |
| `results/nano_low/usage.jsonl` | prior medium spend plus every new billed call |
| `results/nano_low/checkpoints/` | day checkpoints for the low grid; gitignored |
| `results/nano/` | preserved medium results, transcripts, usage, and checkpoints |
| `results/diag/nano_medium_63/` | copy of the medium tree taken when that run was stopped |
