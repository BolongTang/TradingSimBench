"""CLI: tsb list-cases | demo | run | report | estimate-cost."""
from __future__ import annotations

import argparse
import json
import sys

from .agents import make_agent
from .agents.clients import Pricing, estimate_run_cost
from .config import EnvConfig
from .engine import simulate
from .markets import get_case, list_cases, MARKET_SPECS
from .presets import env_from_preset, PUBLISHED, MENU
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
    d.add_argument("--ic", help="use a named initial condition (IC-A/IC-B/IC-C or a menu name); overrides --mode/--fee-pct")
    r = sub.add_parser("run")
    r.add_argument("spec")
    r.add_argument("--models")
    p = sub.add_parser("report")
    p.add_argument("results")
    g = sub.add_parser("ping", help="send one tiny request to a configured model (connectivity + cost check)")
    g.add_argument("model")
    g.add_argument("--models", default="configs/models.json")
    g.add_argument("--reasoning", action="store_true", help="use the model's reasoning_on settings")
    v = sub.add_parser("env-info", help="record the local server version, model digests and machine (reproducibility)")
    v.add_argument("--models", default="configs/models_local_small.json")
    v.add_argument("--out", default="results/local/env_info.json")
    b = sub.add_parser("budget", help="estimate paid API spend of a run spec")
    b.add_argument("spec")
    b.add_argument("--models", required=True)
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
        print("Markets (composites):")
        for k, v in MARKET_SPECS.items():
            print(f"{k:>4} [{v['tier']:<8}] {v['title']}: {v['description']}")
        print("\nIndividual cases (components):")
        for i, slug, title in list_cases():
            print(f"{i:>3}  {slug:<20} {title}")
        print("\nInitial conditions:", ", ".join(PUBLISHED), "| menu:", ", ".join(MENU))
    elif a.cmd == "demo":
        env = (env_from_preset(a.ic, a.days) if a.ic
               else EnvConfig(total_days=a.days, mode=a.mode, fee_pct=a.fee_pct))
        for name in ("cash", "bh_1n", "rebal_1n", "price_weighted", "random"):
            res = simulate(get_case(a.case), make_agent(f"baseline:{name}", seed=a.seed), env, a.seed)
            print(f"{name:<15} final ${res.final_net_worth:>12.2f}  maxDD {res.max_drawdown:6.1%}  "
                  f"fees {res.fees_paid:8.2f}  margin_calls {res.margin_calls}")
    elif a.cmd == "run":
        with open(a.spec) as f:
            run_grid(json.load(f), a.models)
    elif a.cmd == "report":
        print(summarize(load(a.results)))
    elif a.cmd == "ping":
        from .agents.clients import SpendLedger, load_models, make_client
        models = load_models(a.models)
        if a.model not in models:
            print(f"unknown model {a.model!r}; known: {', '.join(models)}")
            return 2
        client = make_client(models[a.model], ledger=SpendLedger.from_env())
        c = client.complete('Reply with exactly this JSON and nothing else: {"ok": 1}',
                            [{"role": "user", "content": "ping"}], reasoning=a.reasoning, max_tokens=300 if not a.reasoning else 3000)
        print(f"reply: {c.text.strip()[:200]!r}")
        print(f"thinking: {len(c.reasoning)} chars" + (f" ({c.reasoning.strip()[:120]!r}...)" if c.reasoning else
                                                      " (none returned)"))
        print(f"finish_reason={c.finish_reason or '?'}  tokens in={c.in_tokens} out={c.out_tokens} "
              f"cached={c.cache_read_tokens}  cost=${client.spent:.6f}")
    elif a.cmd == "env-info":
        from .local_env import collect, save
        info = collect(a.models)
        save(info, a.out)
        print(json.dumps(info, indent=1))
        print(f"\nsaved to {a.out}")
    elif a.cmd == "budget":
        from .agents.clients import SpendLedger, load_models
        from .budget import plan, render
        with open(a.spec) as f:
            spec = json.load(f)
        models = load_models(a.models)
        limit = SpendLedger.from_env().limit
        print(render(*plan(spec, models, limit), models, limit))
    elif a.cmd == "estimate-cost":
        c = estimate_run_cost(a.days, a.in_tokens, a.out_tokens,
                              Pricing(a.price_in, a.price_out, a.price_cache), a.cache_hit)
        print(f"~${c:.2f} per run ({a.days} days, {a.in_tokens} in / {a.out_tokens} out tokens per day)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
