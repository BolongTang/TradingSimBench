# Running Claude Opus 5 (thinking off)

Scope: only `claude-opus-5` (key `opus`), **plain variant only**, with **thinking disabled** (a true no-reasoning
reference; the earlier smoke test was on Opus 5.5, which could only run at lowest effort). 15 runs: IC-A, IC-B, IC-C x markets
M1-M5, 63 days, seed 0, standard 20-day prompt window. Estimated cost about **$12.5**; Opus's own cap in `configs/models.json`
is **$22**. It never runs the 756-day horizon. Opus 5 has not been called yet, so step 3 is mandatory.

## 1. Get the latest code (important)
Your smoke test ran on older code. The branch now has the 1,000-token reply budget (the 400-token limit cut Opus off
mid-reply) and the updated cost planner.
```bash
git fetch origin && git checkout claude/gracious-cori-nfx164 && git pull
python -m pytest -q                      # expect: all pass
```

## 2. Environment
```bash
export ANTHROPIC_API_KEY="sk-ant-..."
export TSB_MAX_BUDGET_USD=18             # hard stop for this session (default is 50); the run needs about $12.5
```
Also set a monthly limit in the Anthropic console (about $18) as a second safety net.

## 3. First call to Opus 5 (about $0.04): ping and smoke
```bash
python -m tradingsimbench ping opus          # model claude-opus-5, thinking disabled
```
If this returns an HTTP 400 about thinking or effort settings, stop and paste the message. Then:
```bash
python -m tradingsimbench run configs/smoke_opus.json --models configs/models.json
```
Plain only, 3 days. Expect: `status ok`, `invalid-fallback-days=0`, and no reply cut off (day-2 replies used to hit the old 400-token limit).
Read the transcript with `gunzip -c` (not `zcat` on a Mac):
```bash
gunzip -c results/smoke/transcripts/*opus*plain*.jsonl.gz | head -c 3000
```

## 4. Check the budget estimate
```bash
python -m tradingsimbench budget configs/opus.json --models configs/models.json
```
Expect about $12.46 and no `OVER CAP` line. It assumes 270 output tokens per call, carried over from the Opus 5.5 smoke test: after step 3, check the real output tokens per call in the smoke result (`usage` out / calls) and tell me if it is far from 270.

## 5. Run it
```bash
python -m tradingsimbench run configs/opus.json --models configs/models.json
```
- One stage: plain on IC-A/IC-B/IC-C x markets M1-M5 (15 runs, 945 calls).
- It should take roughly 40 minutes (about 2.6 s per call in your smoke test).
- Safe to interrupt (Ctrl-C) and re-run: finished runs are skipped. Use `tmux` or `nohup` for long sessions.
- Results append to `results/official/official.jsonl`; paid-model transcripts go to `results/official/transcripts/`.
- If the budget cap is reached, the interrupted run is recorded `incomplete` and the run stops. Raise
  `TSB_MAX_BUDGET_USD` deliberately and re-run to continue.

## 6. Watch cost and quality while it runs
```bash
python - <<'EOF'
import json
rows = [json.loads(l) for l in open("results/official/official.jsonl")]
op = [r for r in rows if r["agent"].startswith("llm:opus")]
print("opus runs:", len(op), " spent: $%.2f" % sum(r.get("run_usd", 0) for r in op))
for r in op:
    print(r["key"], r["status"], "score", round(r.get("score", 0), 1), "usd %.3f" % r.get("run_usd", 0),
          "retries", r.get("n_invalid_retries"), "fallback_days", r.get("n_invalid_fallbacks"),
          "ruined", r.get("ruined"))
EOF
```
Stop and look at a transcript if: a plain run costs more than about $1.50 (expected about $0.80), fallback days appear,
or runs error out.

## 7. Finish and commit
```bash
python -m tradingsimbench report results/official/official.jsonl > results/official/REPORT.md
git add results/ && git commit -m "Add Opus 5 official runs" && git push
```
Results and transcripts are committed to the repo (project decision). Opus has one seed per cell, so report no
standard deviation for it; any variance band shown is borrowed from nano/haiku and must be labelled as an assumption.
