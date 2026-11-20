"""Grid runner: (env x case x agent x seed) -> JSONL, resumable, budget-aware."""
from __future__ import annotations

import json
import os
import time

from .agents import make_agent
from .agents.clients import BudgetExceeded, load_models
from .config import EnvConfig
from .engine import simulate
from .markets import get_case


def run_key(env_name, case, agent, seed) -> str:
    return f"{env_name}|{case}|{agent}|{seed}"


def _done_keys(path: str) -> set:
    keys = set()
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if r.get("status") == "ok":
                    keys.add(r["key"])
    return keys


def run_grid(spec: dict, models_path: str | None = None, log=print) -> str:
    out = spec.get("out", "results/run.jsonl")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    models = load_models(models_path) if models_path else {}
    budgets = spec.get("budget_usd", {})
    clients: dict = {}
    done = _done_keys(out)
    tdir = os.path.join(os.path.dirname(out) or ".", "transcripts") if spec.get("transcripts") else None
    if tdir:
        os.makedirs(tdir, exist_ok=True)
    envs = {k: EnvConfig.from_dict(v) for k, v in spec["envs"].items()}
    case_params = spec.get("case_params", {})
    max_retries = spec.get("max_retries", 2)
    include_history = spec.get("include_history", True)
    exhausted: set = set()

    with open(out, "a") as fout:
        for env_name, env in envs.items():
            if "total_days" in spec:
                env = env.with_overrides(total_days=spec["total_days"])
            for case_key in spec["cases"]:
                for agent_spec in spec["agents"]:
                    for seed in spec["seeds"]:
                        key = run_key(env_name, case_key, agent_spec, seed)
                        if key in done:
                            continue
                        model = agent_spec.split(":")[1] if agent_spec.startswith("llm:") else None
                        if model in exhausted:
                            continue
                        case = get_case(case_key, **case_params.get(str(case_key), {}))
                        tfile = None
                        cb = None
                        if tdir and model:
                            tfile = open(os.path.join(tdir, key.replace("|", "_").replace(":", "-") + ".jsonl"), "w")
                            cb = lambda rec, f=tfile: f.write(json.dumps(rec) + "\n")
                        agent = make_agent(agent_spec, models, clients, budgets, transcript=cb, seed=seed)
                        t0 = time.time()
                        rec = {"key": key, "env_name": env_name, "case": str(case_key), "agent": agent_spec,
                               "seed": seed, "title": case.title}
                        try:
                            res = simulate(case, agent, env, seed, max_retries=max_retries)
                            rec.update(status="ok", **res.to_dict(include_history))
                        except BudgetExceeded as e:
                            rec.update(status="incomplete", error=str(e))
                            exhausted.add(model)
                            log(f"[budget] {e}; skipping remaining runs for {model}")
                        except Exception as e:  # keep the grid going; record the failure
                            rec.update(status="error", error=f"{type(e).__name__}: {e}")
                        finally:
                            if tfile:
                                tfile.close()
                        rec["usage"] = agent.usage()
                        rec["seconds"] = round(time.time() - t0, 2)
                        fout.write(json.dumps(rec) + "\n")
                        fout.flush()
                        log(f"{key}: {rec['status']}" + (f" score={rec['score']:.2f}" if rec["status"] == "ok" else ""))
    return out
