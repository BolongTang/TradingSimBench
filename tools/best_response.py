"""Run the best-response reference agent on every (IC, market) cell and write results/analysis/best_response.jsonl.

Usage:  PYTHONPATH=. python tools/best_response.py [--days 63] [--seeds 0 1 2 3 4] [--samples 300]
Needs scipy (optional analysis dependency: pip install -e ".[analysis]").
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from tradingsimbench.agents.oracle import BestResponse, BestResponseM4
from tradingsimbench.engine import simulate
from tradingsimbench.markets import get_case
from tradingsimbench.presets import env_from_preset

ROOT = Path(__file__).resolve().parent.parent
MARKETS = ["M1", "M2", "M3", "M4", "M5"]
ICS = ["IC-A", "IC-B", "IC-C"]


def run_cell(ic: str, market: str, seed: int, days: int, samples: int) -> dict:
    case = get_case(market)
    env = env_from_preset(ic, days)
    agent = BestResponseM4(case) if market == "M4" else BestResponse(case, n_samples=samples, seed=seed)
    r = simulate(case, agent, env, seed)
    return dict(key=f"{ic}|{market}|oracle:best_response|{seed}|{days}", env_name=ic, case=market, agent="oracle:best_response",
                seed=seed, days=days, score=r.score, ret=r.score / env.initial_cash - 1, ruined=bool(r.ruined),
                days_played=r.days_played, fees_paid=r.fees_paid, n_trade_days=r.n_trade_days,
                margin_calls=r.margin_calls, max_drawdown=r.max_drawdown)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=63)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--samples", type=int, default=300)
    ap.add_argument("--ics", nargs="+", default=ICS)
    ap.add_argument("--markets", nargs="+", default=MARKETS)
    ap.add_argument("--out", default=str(ROOT / "results/analysis/best_response.jsonl"))
    a = ap.parse_args()
    out = Path(a.out)
    done = {json.loads(x)["key"] for x in out.read_text().splitlines()} if out.exists() else set()
    with open(out, "a") as f:
        for ic in a.ics:
            for m in a.markets:
                for s in a.seeds:
                    key = f"{ic}|{m}|oracle:best_response|{s}|{a.days}"
                    if key in done:
                        continue
                    row = run_cell(ic, m, s, a.days, a.samples)
                    f.write(json.dumps(row) + "\n")
                    f.flush()
                    print(f"{key}: {row['ret']:+.1%} trades={row['n_trade_days']} ruined={row['ruined']}", flush=True)
