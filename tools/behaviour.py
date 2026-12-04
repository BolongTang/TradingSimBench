"""Per-run trading behaviour of every LLM run, recovered by replaying the saved replies through the engine.

For each LLM run in results/official/official.jsonl the assistant replies in its transcript are fed back to the
simulator in order (first reply, then retry replies of the same day), so the simulation is the original one.
At each decision we record how invested, concentrated, active and levered the agent was.

Usage:  python tools/behaviour.py [--days 63]        writes results/analysis/behaviour.csv
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import zlib
from pathlib import Path

import numpy as np

from tradingsimbench.agents.base import Agent
from tradingsimbench.agents.llm import extract_json_objects
from tradingsimbench.engine import simulate
from tradingsimbench.markets import get_case
from tradingsimbench.presets import env_from_preset

ROOT = Path(__file__).resolve().parent.parent


def transcript_name(key: str) -> str:
    return key.replace("|", "_").replace(":", "-") + ".jsonl.gz"


def replies_by_day(path: Path) -> dict[int, list[dict]]:
    """Decision objects per day, in order; tool-call replies are skipped."""
    out: dict[int, list[dict]] = {}
    for line in gzip.open(path, "rt"):
        r = json.loads(line)
        if r.get("role") != "assistant":
            continue
        objs = extract_json_objects(r["text"])
        if objs and "tool" not in objs[-1]:
            out.setdefault(r["day"], []).append(objs[-1])
        elif not objs:
            out.setdefault(r["day"], []).append(None)
    return out


def _num(v, default):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float(default)


class Replay(Agent):
    name = "replay"

    def __init__(self, replies):
        self.replies, self.i, self.day = replies, 0, 0
        self.rows = []

    def decide(self, obs, feedback=None):
        if obs.day != self.day:
            self.day, self.i = obs.day, 0
        options = self.replies.get(obs.day, [])
        target = options[self.i] if self.i < len(options) else None
        self.i += 1
        if feedback is None:
            nw = max(obs.net_worth, 1e-9)
            pos = obs.shares * obs.prices
            tg = target.get("portfolio", target) if isinstance(target, dict) else None
            tg = tg if isinstance(tg, dict) else {}
            tgt = np.array([_num(tg.get(s), sh) for s, sh in zip(obs.symbols, obs.shares)])
            new = tgt * obs.prices
            held = np.abs(new) > 1e-9
            self.rows.append(dict(
                invested=float(pos.sum() / nw), cash=float(obs.cash / nw),
                gross_after=float(np.abs(new).sum() / nw), short_after=float(-new[new < 0].sum() / nw),
                n_held=int(held.sum()), max_weight=float(np.abs(new).max() / max(np.abs(new).sum(), 1e-9)),
                turnover=float(np.abs(new - pos).sum() / nw), traded=bool(np.abs(new - pos).sum() > 1e-9),
                weights={s: float(v / nw) for s, v in zip(obs.symbols, new)}))
        return target


def run(days: int) -> list[dict]:
    out = []
    for line in open(ROOT / "results/official/official.jsonl"):
        r = json.loads(line)
        if not r["agent"].startswith("llm:") or r["days"] != days:
            continue
        path = ROOT / "results/official/transcripts" / transcript_name(r["key"])
        if not path.exists():
            continue
        try:
            replies = replies_by_day(path)
        except (OSError, EOFError, zlib.error):
            print("skipping unreadable transcript", path.name)
            continue
        agent = Replay(replies)
        env = env_from_preset(r["env_name"], days)
        simulate(get_case(r["case"]), agent, env, r["seed"])
        roles = r["case_meta"]["roles"]
        d = {k: np.mean([x[k] for x in agent.rows]) for k in agent.rows[0] if k != "weights"} if agent.rows else {}
        rw: dict[str, float] = {}
        for x in agent.rows:
            for s, w in x["weights"].items():
                role = roles.get(s, "?").split(":")[-1]
                rw[role] = rw.get(role, 0.0) + w / len(agent.rows)
        d["role_weights"] = json.dumps({k: round(v, 4) for k, v in rw.items()})
        _, model, variant = r["agent"].split(":")
        out.append(dict(key=r["key"], model=model, variant=variant, ic=r["env_name"], market=r["case"], seed=r["seed"],
                        score=r["score"], ret=r["score"] / env.initial_cash - 1, ruined=r["ruined"],
                        retries=r["n_invalid_retries"], fallbacks=r["n_invalid_fallbacks"], **d))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=63)
    a = ap.parse_args()
    rows = run(a.days)
    dest = ROOT / "results/analysis/behaviour.csv"
    with open(dest, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(len(rows), "runs ->", dest)
