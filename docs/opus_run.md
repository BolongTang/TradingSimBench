# Running Claude Opus 5.5 after the smoke test

Scope: only `claude-opus-5-5` (key `opus`), **plain variant only** (the reasoning arm was removed on 2026-11-27 to save
about $8.5). 15 runs: IC-A, IC-B, IC-C x markets M1-M5, 63 days, seed 0. Estimated cost about **$10.0**; Opus's own cap in
`configs/models.json` is **$22**. Opus "plain" means lowest effort (Opus 5.5 cannot switch thinking off). It never runs the
756-day horizon.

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
export TSB_MAX_BUDGET_USD=15             # hard stop for this session (default is 50); the run needs about $10
```
Also set a monthly limit in the Anthropic console (about $15) as a second safety net.

## 3. Re-check Opus on the new prompt (about $0.03)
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
Expect about $9.97 and no `OVER CAP` line. (The 270 output tokens per call it assumes were measured in your smoke test.)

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
Stop and look at a transcript if: a plain run costs more than about $1.50 (expected about $0.65), fallback days appear,
or runs error out.

## 7. Finish and commit
```bash
python -m tradingsimbench report results/official/official.jsonl > results/official/REPORT.md
git add results/ && git commit -m "Add Opus 5.5 official runs" && git push
```
Results and transcripts are committed to the repo (project decision). Opus has one seed per cell, so report no
standard deviation for it; any variance band shown is borrowed from nano/haiku and must be labelled as an assumption.
