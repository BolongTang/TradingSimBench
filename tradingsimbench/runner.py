"""Grid runner: stages of (env x market x agent x seed) -> JSONL. Resumable, budget-aware.

Spec (JSON): top-level keys are defaults; `stages` (optional) is a list of dicts that
override them. Keys: envs (list of IC names, or {name: EnvConfig dict}), cases, agents,
seeds, total_days, max_retries, include_history, transcripts, budget_usd {model: usd}, out.
"""
from __future__ import annotations

import gzip
import json
import os
import time

from .agents import make_agent, UnsupportedVariant
from .agents.clients import BudgetExceeded, SpendLedger, load_models, BUDGET_ENV_VAR
from .config import EnvConfig
from .engine import simulate
from .markets import get_case
from .presets import env_from_preset


def run_key(env_name, case, agent, seed, days) -> str:
    return f"{env_name}|{case}|{agent}|{seed}|{days}"


def _read(path: str) -> list[dict]:
    out = []
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return out


def resolve_envs(envs, days: int | None) -> dict[str, EnvConfig]:
    out = {}
    items = envs.items() if isinstance(envs, dict) else [(n, None) for n in envs]
    for name, d in items:
        env = EnvConfig.from_dict(d) if d is not None else env_from_preset(name)
        out[name] = env.with_overrides(total_days=days) if days else env
    return out


def stages_of(spec: dict) -> list[dict]:
    base = {k: v for k, v in spec.items() if k != "stages"}
    return [{**base, **st} for st in spec["stages"]] if spec.get("stages") else [base]


def run_grid(spec: dict, models_path: str | None = None, log=print) -> str:
    out = spec.get("out", "results/run.jsonl")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    models = load_models(models_path) if models_path else {}
    prior = _read(out)
    done = {r["key"] for r in prior if r.get("status") == "ok"}
    ledger = SpendLedger.from_env(spent=sum(r.get("run_usd", 0.0) for r in prior))
    log(f"[budget] ${ledger.spent:.2f} already spent of ${ledger.limit:.2f} ({BUDGET_ENV_VAR})")
    clients: dict = {}
    exhausted: set = set()
    skipped_variants: set = set()
    fails: dict = {}  # model -> consecutive failed runs

    with open(out, "a") as fout:
        for st in stages_of(spec):
            days = st.get("total_days")
            envs = resolve_envs(st["envs"], days)
            budgets = st.get("budget_usd", {})
            tdir = os.path.join(os.path.dirname(out) or ".", "transcripts") if st.get("transcripts") else None
            if tdir:
                os.makedirs(tdir, exist_ok=True)
            for env_name, env in envs.items():
                for case_key in st["cases"]:
                    for agent_spec in st["agents"]:
                        for seed in st["seeds"]:
                            key = run_key(env_name, case_key, agent_spec, seed, env.total_days)
                            if key in done:
                                continue
                            model = agent_spec.split(":")[1] if agent_spec.startswith("llm:") else None
                            if model in exhausted:
                                continue
                            tfile = cb = None
                            if tdir and model:
                                fn = key.replace("|", "_").replace(":", "-") + ".jsonl.gz"
                                tpath = os.path.join(tdir, fn)
                                tfile = gzip.open(tpath, "wt")
                                nrec = [0]

                                def cb(rec, f=tfile, n=nrec):
                                    n[0] += rec.get("role") == "assistant"  # only real model replies count
                                    f.write(json.dumps(rec) + "\n")
                            try:
                                agent = make_agent(agent_spec, models, clients, budgets, transcript=cb,
                                                   seed=seed, ledger=ledger)
                            except UnsupportedVariant as e:
                                if agent_spec not in skipped_variants:
                                    log(f"[skip] {e}")
                                    skipped_variants.add(agent_spec)
                                if tfile:
                                    tfile.close()
                                continue
                            case = get_case(case_key)
                            usd0 = ledger.spent
                            t0 = time.time()
                            rec = {"key": key, "env_name": env_name, "case": str(case_key), "agent": agent_spec,
                                   "seed": seed, "days": env.total_days, "title": case.title}
                            try:
                                res = simulate(case, agent, env, seed, max_retries=st.get("max_retries", 2))
                                rec.update(status="ok", **res.to_dict(st.get("include_history", True)))
                            except BudgetExceeded as e:
                                rec.update(status="incomplete", error=str(e))
                                exhausted.add(model)
                                log(f"[budget] {e}; skipping remaining runs for {model}")
                            except Exception as e:  # keep the grid going; record the failure
                                rec.update(status="error", error=f"{type(e).__name__}: {e}")
                                if model:
                                    fails[model] = fails.get(model, 0) + 1
                                    if fails[model] >= 3:  # e.g. endpoint down: stop burning time on retries
                                        exhausted.add(model)
                                        log(f"[abort] {model}: 3 consecutive failures ({rec['error'][:80]}); "
                                            "skipping its remaining runs (re-run to resume)")
                            finally:
                                if tfile:
                                    tfile.close()
                                    if nrec[0] == 0:  # the run died before any model reply (e.g. missing key)
                                        os.remove(tpath)
                            if model and rec["status"] == "ok":
                                fails[model] = 0
                            rec["usage"] = agent.usage()
                            rec["run_usd"] = round(ledger.spent - usd0, 6)
                            rec["seconds"] = round(time.time() - t0, 2)
                            fout.write(json.dumps(rec) + "\n")
                            fout.flush()
                            extra = ""
                            if rec["status"] == "ok" and model:
                                extra = (f" [trade-days={rec['n_trade_days']} invalid-fallback-days={rec['n_invalid_fallbacks']}"
                                         f" retries={rec['n_invalid_retries']} tool-calls={rec['usage'].get('tool_calls', 0)}]")
                            log(f"{key}: {rec['status']}" + (f" score={rec['score']:.2f}" if rec["status"] == "ok" else "") + extra
                                + (f" ${rec['run_usd']:.3f}" if rec["run_usd"] else ""))
    return out
