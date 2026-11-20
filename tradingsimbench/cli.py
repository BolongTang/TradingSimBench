"""CLI: tsb list-cases | demo | run | report | estimate-cost."""
from __future__ import annotations

import argparse
import json
import sys

from .agents import make_agent
from .agents.clients import Pricing, estimate_run_cost
from .config import EnvConfig
from .engine import simulate
from .markets import get_case, list_cases
from .report import load, summarize
from .runner import run_grid


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="tsb")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list-cases")
    d = sub.add_parser("demo", help="run baselines on one case")
    d.add_argument("case")
    d.add_argument("--days", type=int, default=756)
    d.add_argument("--seed", type=int, default=0)
    d.add_argument("--mode", default="long_only", choices=["long_only", "long_short"])
    d.add_argument("--fee-pct", type=float, default=0.0)
    r = sub.add_parser("run")
    r.add_argument("spec")
    r.add_argument("--models")
    p = sub.add_parser("report")
    p.add_argument("results")
    e = sub.add_parser("estimate-cost")
    e.add_argument("--days", type=int, default=756)
    e.add_argument("--in-tokens", type=int, default=3000)
    e.add_argument("--out-tokens", type=int, default=1000)
    e.add_argument("--price-in", type=float, required=True, help="USD per M input tokens")
    e.add_argument("--price-out", type=float, required=True, help="USD per M output tokens")
    e.add_argument("--price-cache", type=float, default=0.0)
    e.add_argument("--cache-hit", type=float, default=0.0)
    a = ap.parse_args(argv)

    if a.cmd == "list-cases":
        for i, slug, title in list_cases():
            print(f"{i:>3}  {slug:<20} {title}")
    elif a.cmd == "demo":
        env = EnvConfig(total_days=a.days, mode=a.mode, fee_pct=a.fee_pct)
        for name in ("cash", "bh_1n", "rebal_1n", "price_weighted", "random"):
            res = simulate(get_case(a.case), make_agent(f"baseline:{name}", seed=a.seed), env, a.seed)
            print(f"{name:<15} final ${res.final_net_worth:>12.2f}  maxDD {res.max_drawdown:6.1%}  "
                  f"fees {res.fees_paid:8.2f}  margin_calls {res.margin_calls}")
    elif a.cmd == "run":
        with open(a.spec) as f:
            run_grid(json.load(f), a.models)
    elif a.cmd == "report":
        print(summarize(load(a.results)))
    elif a.cmd == "estimate-cost":
        c = estimate_run_cost(a.days, a.in_tokens, a.out_tokens,
                              Pricing(a.price_in, a.price_out, a.price_cache), a.cache_hit)
        print(f"~${c:.2f} per run ({a.days} days, {a.in_tokens} in / {a.out_tokens} out tokens per day)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
