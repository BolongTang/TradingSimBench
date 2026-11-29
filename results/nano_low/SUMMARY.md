# gpt-5-nano 63-day low grid — summary

Grid: `configs/nano_63_low.json` · results: `nano_63_low.jsonl` · full tables: `REPORT.md`

| | |
|---|---|
| Runs | **675 / 675** complete (0 open checkpoints, 0 unresolved failures) |
| Design | 3 ICs × 5 markets × 5 seeds × (5 baselines + 4 nano variants), 63 days |
| Reasoning setting | `reasoning` / `both` at `reasoning_effort=low`; `plain` / `tools` at `minimal` |
| Recorded API spend | **$6.88** (result-line totals). Usage ledger (incl. prior medium carry-in) ≈ $8.48 |
| Ruins | **0 / 675** |

Compare agents only inside one (IC, market) cell. Absolute scores are not pooled across ICs (IC-C starts at $2,000).

## Mean return by IC

| agent | IC-A | IC-B | IC-C |
|---|---|---|---|
| best baseline | rebal_1n **+2.6%** | bh_1n **−16.3%** | bh_1n **+1.8%** |
| llm:nano:reasoning | **+2.6%** (±25%) | −22.3% (±29%) | −7.1% (±22%) |
| llm:nano:both | −1.0% (±19%) | −18.5% (±23%) | −6.7% (±32%) |
| llm:nano:tools | +0.0% (±11%) | −44.4% (±10%) | −0.7% (±6%) |
| llm:nano:plain | +0.4% (±7%) | −48.5% (±3%) | −5.6% (±19%) |

IC-B cash-only ends at **$257.9** (−48.4%). Plain tracks cash; tools is close. Reasoning and both trade more and land nearer buy-and-hold, with much higher variance.

## vs best baseline (15 IC×market cells)

| variant | beat best baseline | #1 overall | cells ≥+5% of init | cells ≤−10% of init | spend |
|---|---|---|---|---|---|
| both | 5/15 | **5/15** | 3 | 4 | $2.73 |
| reasoning | 5/15 | 2/15 | 2 | 5 | $2.39 |
| plain | 3/15 | 1/15 | 0 | 7 | $0.44 |
| tools | 2/15 | 0/15 | 0 | 7 | $1.33 |

Notable wins (mean ≥ +5% of initial cash vs best baseline):

- **IC-A/M1** both +41.8, reasoning +28.1
- **IC-A/M4** reasoning +28.2
- **IC-B/M2** both +26.2
- **IC-C/M1** both +116.4

## Behavior proxies (per 63-day run, n=75)

| variant | mean trade-days | mean invalid retries / fallbacks | spend |
|---|---|---|---|
| plain | 7.0 | 1.5 / 0.0 | $0.44 |
| reasoning | 11.1 | 2.0 / 0.2 | $2.39 |
| tools | 14.1 | **6.1** / 0.1 | $1.33 |
| both | 8.6 | 2.3 / 0.4 | $2.73 |

Tools trades the most and retries invalid answers the most. Fallbacks stay rare across all variants.

## Takeaways

1. **No clear edge over passive baselines on this 63-day grid.** Reasoning matches the best IC-A baseline on average but with ~3× the sd; both wins the most cells but loses on IC-A/IC-C averages.
2. **IC-B separates variants:** plain ≈ cash ruin path; reasoning/both recover toward buy-and-hold; tools stays weak.
3. **Variance is the story for reasoning/both** — occasional large wins, frequent large drawdowns (especially IC-C/M4 and IC-A/M2 both).
4. **Cost:** four LLM variants ≈ **$6.88** for the finished low grid; usage ledger is higher because it still carries medium-run spend from the shared budget path.

## Files

| Path | Role |
|---|---|
| `results/nano_low/REPORT.md` | Per-(IC, market) tables from `tradingsimbench report` |
| `results/nano_low/nano_63_low.jsonl` | One line per finished run |
| `results/nano_low/usage.jsonl` | Call-level ledger (includes prior medium carry-in) |
| `results/nano/` | Stopped medium grid (452/675); do not mix into this summary |
