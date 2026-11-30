"""Assemble the canonical results/official/official.jsonl from the per-branch result files.

Rules (decided 2026-11-29, see design_bible.txt v0.8):
  * one record per planned run (configs/official.json), status "ok" only;
  * every LLM agent family has ONE designated source file (the final-protocol run); nothing else is eligible,
    so stale or diagnostic files (Haiku tools without the reminder, nano at medium effort, nano copies of Haiku,
    pilots, smoke tests) can never leak into the tables;
  * baselines are deterministic per (IC, market, seed, days) and identical in every source, so the first source wins;
  * each record gets a "_source" field naming where it came from, and each run's transcript is copied next to
    the canonical file (results/official/transcripts/).
Usage:  python tools/build_official_results.py [--dry-run]
Writes: results/official/official.jsonl, results/official/MANIFEST.json
"""
from __future__ import annotations

import argparse
import gzip
import itertools
import json
import shutil
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Source:
    name: str
    path: str                               # relative to the repo root
    accepts: Callable[[dict], bool]         # which LLM records this source may supply
    transcripts: tuple[str, ...]            # directories searched (in order) for the run's transcript


def _fam(*models):
    return lambda r: r["agent"].startswith("llm:") and r["agent"].split(":")[1] in models


SOURCES = (
    Source("opus", "results/official/official.jsonl", _fam("opus"), ("results/official/transcripts",)),
    Source("haiku", "results/archive/sources/haiku_official.jsonl", _fam("haiku"), ("results/official/transcripts",)),
    Source("nano-63d-low", "results/nano_low/nano_63_low.jsonl",
           lambda r: _fam("nano")(r) and r.get("days") == 63,
           ("results/nano_low/transcripts", "results/nano/transcripts", "results/diag/nano_medium_63/transcripts")),
    Source("nano-756d", "results/nano/nano_756.jsonl",
           lambda r: _fam("nano")(r) and r.get("days") == 756, ("results/nano/transcripts",)),
    Source("local", "results/archive/sources/local_official.jsonl",
           _fam("qwen35", "gemma4", "gemma4_26b", "gemma4_26b_7k"), ("results/official/transcripts",)),
)


def key_to_transcript(key: str) -> str:
    return key.replace("|", "_").replace(":", "-") + ".jsonl.gz"


def plan_keys(spec: dict) -> dict[str, int]:
    keys: dict[str, int] = {}
    for i, st in enumerate(spec["stages"]):
        envs = st.get("envs", spec["envs"])
        for env, case, agent, seed in itertools.product(envs, st["cases"], st["agents"], st["seeds"]):
            keys.setdefault(f"{env}|{case}|{agent}|{seed}|{st['total_days']}", i)
    return keys


def _read(path: Path) -> list[dict]:
    out = []
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return out


def build(root: Path = ROOT, sources=SOURCES, dry_run: bool = False) -> dict:
    spec = json.loads((root / "configs/official.json").read_text())
    wanted = plan_keys(spec)
    chosen: dict[str, tuple[dict, Source]] = {}
    errors = 0
    for src in sources:
        for r in _read(root / src.path):
            key = r.get("key")
            if key not in wanted:
                continue
            if r.get("status") != "ok":
                errors += 1
                continue
            is_baseline = r["agent"].startswith("baseline:")
            if not is_baseline and not src.accepts(r):
                continue
            if is_baseline and key in chosen:
                continue            # identical in every source: first one wins
            chosen[key] = (r, src)   # for LLM runs: last ok record of the designated source
    missing = sorted(k for k in wanted if k not in chosen)
    ordered = sorted(chosen, key=lambda k: (wanted[k], k))

    tdir = root / "results/official/transcripts"
    copied, no_transcript = 0, []
    for key in ordered:
        r, src = chosen[key]
        if not key.split("|")[2].startswith("llm:"):
            continue
        name = key_to_transcript(key)
        if (tdir / name).exists() and src.name in ("opus", "haiku", "local"):
            continue
        found = next((root / d / name for d in src.transcripts if (root / d / name).exists()), None)
        if found is None:
            no_transcript.append(key)
            continue
        if not dry_run and found.resolve() != (tdir / name).resolve():
            tdir.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(found, tdir / name)
            copied += 1

    unreadable = []
    for key in ordered:
        if key.split("|")[2].startswith("llm:") and (tdir / key_to_transcript(key)).exists():
            try:
                with gzip.open(tdir / key_to_transcript(key), "rt") as fh:
                    for _ in fh:
                        pass
            except (OSError, EOFError, zlib.error):
                unreadable.append(key)

    per = {}
    for key in ordered:
        r, src = chosen[key]
        a = f"{key.split('|')[2]}@{key.split('|')[4]}d"
        per.setdefault(a, {"runs": 0, "source": src.name if key.split('|')[2].startswith('llm:') else "baselines"})["runs"] += 1
    manifest = {
        "plan": spec.get("name"), "planned_runs": len(wanted), "canonical_runs": len(ordered),
        "missing_runs": missing, "error_records_ignored": errors,
        "llm_runs_without_transcript": no_transcript, "unreadable_transcripts": unreadable,
        "transcripts_copied": copied,
        "runs_by_agent": dict(sorted(per.items())),
        "sources": {s.name: s.path for s in sources},
    }
    if not dry_run:
        out = root / "results/official/official.jsonl"
        out.parent.mkdir(parents=True, exist_ok=True)
        lines = []
        for key in ordered:
            r, src = chosen[key]
            lines.append(json.dumps({**r, "_source": src.name}))
        out.write_text("\n".join(lines) + "\n")
        (root / "results/official/MANIFEST.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    m = build(dry_run=a.dry_run)
    print(f"planned {m['planned_runs']}  canonical {m['canonical_runs']}  missing {len(m['missing_runs'])}  "
          f"error records ignored {m['error_records_ignored']}  transcripts copied {m['transcripts_copied']}  "
          f"LLM runs without a transcript {len(m['llm_runs_without_transcript'])}")
    for k, v in m["runs_by_agent"].items():
        print(f"  {k:36s} {v['runs']:4d}  from {v['source']}")
    if m["missing_runs"]:
        print("MISSING:", m["missing_runs"][:10])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
