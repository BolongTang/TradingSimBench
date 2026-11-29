#!/bin/bash
# Resume the GPT-5 nano 63-day low grid only.
# Does not resume the stopped medium run and does not start the 756-day grid.
# Does not raise TSB_MAX_BUDGET_USD or TSB_BUDGET_MARGIN_USD. Values come from .env.
# If any experiment process is already running, this exits instead of starting another.
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ ! -f .env ]]; then
  echo "Missing .env. Copy .env.example and set OPENAI_API_KEY there." >&2
  exit 2
fi

# Apply the cap and key from .env. A leftover shell value must not replace them.
# The key is not printed.
while IFS= read -r line || [[ -n "$line" ]]; do
  case "$line" in
    \#*|"") continue ;;
    TSB_MAX_BUDGET_USD=*|TSB_BUDGET_MARGIN_USD=*|OPENAI_API_KEY=*)
      export "$line"
      ;;
  esac
done < .env

if [[ "${1:-}" == "status" ]]; then
  # Read results, checkpoints, and the usage ledger only. No model calls.
  .venv/bin/python -u -m tradingsimbench status configs/nano_63_low.json
  exit 0
fi

lockdir="${TMPDIR:-/tmp}/tsb-nano-resume.lock"
if ! mkdir "$lockdir" 2>/dev/null; then
  old=""
  [[ -f "$lockdir/pid" ]] && old=$(cat "$lockdir/pid" 2>/dev/null || true)
  if [[ -n "$old" ]] && kill -0 "$old" 2>/dev/null; then
    echo "A resume is already active (pid $old). Not starting another."
    exit 0
  fi
  rm -rf "$lockdir"
  mkdir "$lockdir"
fi
echo $$ > "$lockdir/pid"
trap 'rm -rf "$lockdir"' EXIT

if pgrep -f "tradingsimbench (run|resume) " >/dev/null 2>&1; then
  echo "An experiment process is already running. Not starting another, and not starting the 756-day grid."
  pgrep -lf "tradingsimbench (run|resume) " || true
  exit 0
fi

grid_complete() {
  local spec="$1"
  .venv/bin/python - "$spec" <<'PY'
import json, sys
from tradingsimbench.report import load
from tradingsimbench.runner import iter_jobs
spec = json.load(open(sys.argv[1]))
jobs = list(iter_jobs(spec))
done = {r["key"] for r in load(spec["out"]) if r.get("status") == "ok"}
missing = [k for k in jobs if k not in done]
print(f"{spec['out']}: {len(jobs) - len(missing)} / {len(jobs)} complete")
sys.exit(0 if not missing else 1)
PY
}

echo "Resuming the 63-day low grid. The medium run and the 756-day grid are not started."
set +e
.venv/bin/python -u -m tradingsimbench resume configs/nano_63_low.json --models configs/models_nano.json
code=$?
set -e
if [[ "$code" -ne 0 ]]; then
  echo "63-day low run stopped with exit $code. Checkpoints were kept. Run this command again to continue."
  exit "$code"
fi
if ! grid_complete configs/nano_63_low.json; then
  echo "63-day low grid is not finished. 756-day experiments were not started."
  echo "Completed days are checkpointed. This command did not raise the cap or buy credits."
  echo "If the local cap or prepaid credits stopped the run, add credits or raise TSB_MAX_BUDGET_USD in .env, then run: scripts/resume_nano.sh"
  exit 0
fi

echo "63-day low grid is complete (675/675). 756-day experiments were not started."
