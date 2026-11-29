"""Progress counts and ETAs from finished-run timings and recorded token cost.

No network calls. A pace is used only when it was measured: a finished run of
the same variant, a pace borrowed from the same variant on another horizon, or
an open run with at least two checkpointed days and a usable start time.
Anything thinner is reported as insufficient data.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

from .checkpoint import (CheckpointError, checkpoint_paths, load_checkpoint, read_jsonl,
                         usage_path_for)

_ORDER = ("baseline", "plain", "reasoning", "tools", "both")


def variant_of(agent: str) -> str:
    if agent.startswith("llm:"):
        return agent.rsplit(":", 1)[-1]
    if agent.startswith("baseline:"):
        return "baseline"
    return agent


def parse_key(key: str) -> dict:
    env, case, agent, seed, days = key.split("|")
    return {"key": key, "env": env, "case": case, "agent": agent, "seed": int(seed),
            "days": int(days), "variant": variant_of(agent)}


def grid_label(spec: dict) -> str:
    text = f"{spec.get('name', '')} {spec.get('out', '')}"
    if "756" in text:
        return "756-day"
    if "63" in text:
        return "63-day"
    return spec.get("name") or os.path.basename(spec.get("out", "grid"))


def fmt_duration(seconds: float) -> str:
    total = max(0, int(round(float(seconds))))
    days, rem = divmod(total, 86400)
    hours, rem = divmod(rem, 3600)
    minutes, secs = divmod(rem, 60)
    if days:
        text = f"{days}d {hours}h"
        return f"{text} {minutes}m" if minutes else text
    if hours:
        return f"{hours}h {minutes}m" if minutes else f"{hours}h"
    if minutes:
        return f"{minutes}m {secs}s"
    return f"{secs}s"


def fmt_usd(amount: float) -> str:
    amount = float(amount)
    if amount >= 100:
        return f"${amount:.0f}"
    if amount >= 1:
        return f"${amount:.2f}"
    return f"${amount:.4f}"


def file_started(path: str) -> float | None:
    """Creation time of an append-only file. mtime is not used: it moves on every write."""
    try:
        birth = getattr(os.stat(path), "st_birthtime", None)
    except OSError:
        return None
    if birth is None:
        return None
    return float(birth)


@dataclass
class Sample:
    sec_per_day: float
    usd_per_day: float
    days: int


@dataclass
class Slice:
    """low/high is the observed spread. mid is the average. None means unknown."""
    low: float | None = None
    high: float | None = None
    mid: float | None = None
    note: str = "insufficient data"

    @property
    def known(self) -> bool:
        return self.mid is not None


@dataclass
class VariantProgress:
    name: str
    done: int
    total: int
    remaining_days: int
    time: Slice = field(default_factory=Slice)
    cost: Slice = field(default_factory=Slice)


@dataclass
class GridEstimate:
    label: str
    done: int
    total: int
    variants: list[VariantProgress]
    elapsed: float
    elapsed_note: str
    current: dict | None
    unknown_time: list[str]
    unknown_cost: list[str]
    problems: list[str] = field(default_factory=list)


def _read(path: str) -> list[dict]:
    from .runner import _read as read_results
    return read_results(path)


def _jobs(spec: dict) -> list[str]:
    from .runner import iter_jobs
    return list(iter_jobs(spec))


def finished_samples(records: list[dict], jobs: set[str]) -> dict[str, list[Sample]]:
    last: dict[str, dict] = {}
    for rec in records:
        key = rec.get("key")
        if key in jobs and rec.get("status") == "ok":
            last[key] = rec
    out: dict[str, list[Sample]] = {}
    for key, rec in last.items():
        parsed = parse_key(key)
        days = int(rec.get("days") or parsed["days"])
        seconds = rec.get("seconds")
        usd = rec.get("run_usd_total", rec.get("run_usd"))
        if seconds is None or usd is None or days <= 0:
            continue
        out.setdefault(parsed["variant"], []).append(
            Sample(float(seconds) / days, float(usd) / days, days))
    return out


def _horizon(samples: list[Sample]) -> str:
    days = sorted({sample.days for sample in samples})
    if len(days) == 1:
        return f"{days[0]}-day"
    return "mixed-horizon"


def _paced(samples: list[Sample]) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Min and max are the observed per-day rates. The center is weighted by days."""
    weight = sum(sample.days for sample in samples) or len(samples)
    sec_mid = sum(sample.sec_per_day * sample.days for sample in samples) / weight
    usd_mid = sum(sample.usd_per_day * sample.days for sample in samples) / weight
    secs = [sample.sec_per_day for sample in samples]
    usds = [sample.usd_per_day for sample in samples]
    return (min(secs), sec_mid, max(secs)), (min(usds), usd_mid, max(usds))


def _open_average_samples(open_items: list[dict]) -> list[Sample]:
    """One average-pace sample per open run. A single expensive day does not set the range."""
    samples = []
    for item in open_items:
        completed = int(item.get("completed_day") or 0)
        elapsed = float(item.get("elapsed_seconds") or 0)
        usd = item.get("usd_so_far")
        if completed < 2 or elapsed <= 0 or usd is None:
            continue
        samples.append(Sample(elapsed / completed, float(usd) / completed, parse_key(item["key"])["days"]))
    return samples


def _scale(low: float, mid: float, high: float, days: int) -> Slice:
    return Slice(low * days, high * days, mid * days, "")


def estimate_grid(jobs: list[str], records: list[dict], opens: list[dict], *,
                  borrowed: dict[str, list[Sample]] | None = None, label: str = "grid",
                  elapsed_extra: float = 0.0, elapsed_note: str = "measured run time",
                  current: dict | None = None, problems: list[str] | None = None) -> GridEstimate:
    jobset = set(jobs)
    parsed = [parse_key(key) for key in jobs]
    own = finished_samples(records, jobset)
    borrowed = borrowed or {}
    last_ok: dict[str, dict] = {}
    for rec in records:
        key = rec.get("key")
        if key in jobset and rec.get("status") == "ok":
            last_ok[key] = rec
    done_keys = set(last_ok)
    open_by_key = {item["key"]: item for item in opens}
    grouped: dict[str, list[dict]] = {}
    for job in parsed:
        grouped.setdefault(job["variant"], []).append(job)
    names = [name for name in _ORDER if name in grouped]
    names.extend(name for name in grouped if name not in names)

    measured = elapsed_extra
    for rec in last_ok.values():
        if rec.get("seconds") is not None:
            measured += float(rec["seconds"])

    variants: list[VariantProgress] = []
    unknown_time: list[str] = []
    unknown_cost: list[str] = []
    for name in names:
        group = grouped[name]
        done = sum(1 for job in group if job["key"] in done_keys)
        remaining_days = 0
        for job in group:
            if job["key"] in done_keys:
                continue
            left = job["days"]
            item = open_by_key.get(job["key"])
            if item:
                left = max(job["days"] - int(item.get("completed_day") or 0), 0)
            remaining_days += left
        samples = list(own.get(name, []))
        open_items = [open_by_key[job["key"]] for job in group if job["key"] in open_by_key
                      and job["key"] not in done_keys]
        note = "insufficient data"
        if samples:
            finished_n = len(samples)
            note = (f"from {finished_n} finished {_horizon(samples)} {name} run"
                    + ("s" if finished_n != 1 else ""))
            extra = _open_average_samples(open_items)
            if extra:
                seen = max(int(item.get("completed_day") or 0) for item in open_items
                           if int(item.get("completed_day") or 0) >= 2
                           and float(item.get("elapsed_seconds") or 0) > 0
                           and item.get("usd_so_far") is not None)
                noun = "run" if len(extra) == 1 else "runs"
                note += f" and the open {name} {noun} ({seen} checkpointed days)"
                samples = samples + extra
        elif borrowed.get(name):
            samples = list(borrowed[name])
            target = sorted({job["days"] for job in group})
            target_txt = f"{target[0]}-day" if len(target) == 1 else "this"
            noun = "run" if len(samples) == 1 else "runs"
            note = (f"scaled from {len(samples)} finished {_horizon(samples)} {name} {noun}; "
                    f"no finished {target_txt} {name} run yet")
        elif open_items:
            usable = [item for item in open_items
                      if int(item.get("completed_day") or 0) >= 2
                      and item.get("elapsed_seconds") not in (None, 0)
                      and float(item.get("elapsed_seconds") or 0) > 0]
            if usable:
                days_seen = max(int(item.get("completed_day") or 0) for item in usable)
                note = (f"from the open {name} run, {days_seen} checkpointed days, "
                        f"wall clock since its first call; no finished {name} run yet")
        row = VariantProgress(name, done, len(group), remaining_days)
        if remaining_days == 0:
            row.time = Slice(0.0, 0.0, 0.0, "done")
            row.cost = Slice(0.0, 0.0, 0.0, "done")
        elif samples:
            (sec_lo, sec_mid, sec_hi), (usd_lo, usd_mid, usd_hi) = _paced(samples)
            row.time = _scale(sec_lo, sec_mid, sec_hi, remaining_days)
            row.cost = _scale(usd_lo, usd_mid, usd_hi, remaining_days)
            row.time.note = note
            row.cost.note = note
        elif open_items and "open" in note:
            usable = [item for item in open_items if int(item.get("completed_day") or 0) >= 2
                      and float(item.get("elapsed_seconds") or 0) > 0]
            elapsed = sum(float(item["elapsed_seconds"]) for item in usable)
            completed = sum(int(item["completed_day"]) for item in usable)
            sec = elapsed / completed
            row.time = Slice(sec * remaining_days, sec * remaining_days, sec * remaining_days, note)
            day_costs: list[float] = []
            spent = 0.0
            spent_days = 0
            for item in usable:
                costs = [float(value) for value in item.get("day_usd") or []]
                day_costs.extend(costs)
                if item.get("usd_so_far") is not None:
                    spent += float(item["usd_so_far"])
                    spent_days += int(item["completed_day"])
            if day_costs:
                usd_lo, usd_mid, usd_hi = min(day_costs), sum(day_costs) / len(day_costs), max(day_costs)
                row.cost = _scale(usd_lo, usd_mid, usd_hi, remaining_days)
                row.cost.note = note
            elif spent_days:
                usd = spent / spent_days
                row.cost = Slice(usd * remaining_days, usd * remaining_days, usd * remaining_days, note)
            else:
                row.cost = Slice(None, None, None, "insufficient data")
                unknown_cost.append(name)
        else:
            row.time = Slice(None, None, None, "insufficient data")
            row.cost = Slice(None, None, None, "insufficient data")
        if remaining_days > 0 and not row.time.known:
            unknown_time.append(name)
        if remaining_days > 0 and not row.cost.known and name not in unknown_cost:
            unknown_cost.append(name)
        variants.append(row)
    return GridEstimate(label, len(done_keys), len(jobs), variants, measured, elapsed_note,
                        current, unknown_time, unknown_cost, problems or [])


def _span(low: float, high: float, fmt) -> str:
    left, right = fmt(low), fmt(high)
    if left == right:
        return left
    return f"{left}–{right}"


def format_slice(sl: Slice, *, money: bool = False) -> str:
    if not sl.known:
        return "insufficient data"
    fmt = fmt_usd if money else fmt_duration
    center = fmt(sl.mid)
    if _span(sl.low, sl.high, fmt) != center:
        body = f"about {center}; range {_span(sl.low, sl.high, fmt)}"
    else:
        body = f"about {center}" if sl.note != "done" else center
    if sl.note in ("", "done"):
        return body
    return f"{body} ({sl.note})"


def format_current(current: dict | None) -> str:
    if not current:
        return "current: no run in progress"
    day = int(current["day"])
    total = int(current["total"])
    saved = int(current.get("saved") or 0)
    who = current.get("agent") or current.get("variant") or ""
    if current.get("in_progress"):
        extra = f" ({saved} checkpointed)" if saved > 0 else ""
        state = f"trading day {day}/{total} in progress{extra}"
    else:
        state = f"trading day {day}/{total} checkpointed"
    return f"current: {current['env']} {current['case']} {who} seed {current['seed']}, {state}"


def _total(variants: list[VariantProgress], attr: str, unknown: list[str], money: bool) -> str:
    known = [getattr(row, attr) for row in variants if row.remaining_days > 0 and getattr(row, attr).known]
    if not known and unknown:
        return "insufficient data (" + ", ".join(unknown) + ")"
    if not known:
        return "done"
    low = sum(sl.low for sl in known)
    high = sum(sl.high for sl in known)
    mid = sum(sl.mid for sl in known)
    text = format_slice(Slice(low, high, mid, ""), money=money)
    if unknown:
        return f"{text} known so far; insufficient data for {', '.join(unknown)}"
    return text


def format_grid(est: GridEstimate, *, session_seconds: float | None = None) -> list[str]:
    pct = (100.0 * est.done / est.total) if est.total else 0.0
    lines = [f"overall: {est.done}/{est.total} ({pct:.1f}%)", "variants:"]
    for row in est.variants:
        pct = (100.0 * row.done / row.total) if row.total else 0.0
        head = f"  {row.name}: {row.done}/{row.total} ({pct:.1f}%)"
        if row.remaining_days == 0:
            lines.append(f"{head}  done")
            continue
        lines.append(f"{head}  ETA {format_slice(row.time)}  "
                     f"remaining cost {format_slice(row.cost, money=True)}")
    lines.append(format_current(est.current))
    lines.append(f"elapsed: {fmt_duration(est.elapsed)} ({est.elapsed_note})")
    if session_seconds is not None:
        lines.append(f"this session: {fmt_duration(session_seconds)}")
    lines.append(f"{est.label} remaining time: {_total(est.variants, 'time', est.unknown_time, False)}")
    lines.append(f"{est.label} remaining cost: {_total(est.variants, 'cost', est.unknown_cost, True)}")
    return lines


def sequence_lines(estimates: list[GridEstimate]) -> list[str]:
    def combine(attr: str, unknown_attr: str, money: bool) -> str:
        known = []
        unknown = []
        for est in estimates:
            for row in est.variants:
                sl = getattr(row, attr)
                if row.remaining_days <= 0:
                    continue
                if sl.known:
                    known.append(sl)
                else:
                    unknown.append(f"{est.label} {row.name}")
            # unknown list on the estimate is the source of truth if a row was skipped
            for name in getattr(est, unknown_attr):
                label = f"{est.label} {name}"
                if label not in unknown:
                    unknown.append(label)
        if not known and unknown:
            return "insufficient data (" + ", ".join(unknown) + ")"
        if not known:
            return "done"
        text = format_slice(Slice(
            sum(sl.low for sl in known), sum(sl.high for sl in known), sum(sl.mid for sl in known), ""),
            money=money)
        if unknown:
            return f"{text} known so far; insufficient data for {', '.join(unknown)}"
        return text

    return [
        "sequence remaining time: " + combine("time", "unknown_time", False),
        "sequence remaining cost: " + combine("cost", "unknown_cost", True),
    ]


def _elapsed_from_opens(opens: list[dict]) -> tuple[float, str, bool]:
    extra = 0.0
    missing = False
    for item in opens:
        elapsed = item.get("elapsed_seconds")
        if elapsed is None:
            if int(item.get("completed_day") or 0) > 0:
                missing = True
            continue
        extra += float(elapsed)
    if missing and extra <= 0:
        return 0.0, "finished runs only; open-run start time unavailable", True
    if extra > 0:
        return extra, "finished runs plus wall clock of the open run", False
    return 0.0, "measured run time", False


def scan_opens(out: str, jobs: list[str], now: float, started_at=file_started,
               skip_keys: set[str] | None = None) -> tuple[list[dict], dict | None, list[str]]:
    opens = []
    current = None
    newest = -1.0
    problems = []
    usage_rows = None
    skip_keys = skip_keys or set()
    for key in jobs:
        if key in skip_keys:
            continue
        path, wal = checkpoint_paths(out, key)
        if not os.path.exists(path):
            continue
        try:
            saved = load_checkpoint(path)
        except CheckpointError as exc:
            problems.append(str(exc))
            continue
        if not saved or saved.get("finished"):
            continue
        completed = int(saved.get("completed_day") or 0)
        if completed <= 0:
            continue
        birth = started_at(wal) if os.path.exists(wal) else None
        elapsed = None
        if birth is not None and now >= birth and (now - birth) >= 1:
            elapsed = now - birth
        if usage_rows is None:
            usage_rows = read_jsonl(usage_path_for(out))
        rows = [row for row in usage_rows if row.get("key") == key]
        by_day: dict[int, float] = {}
        for row in rows:
            day = row.get("day")
            if day is None:
                continue
            by_day[int(day)] = by_day.get(int(day), 0.0) + float(row.get("usd") or 0.0)
        detail_usd = None
        if rows:
            detail_usd = round(sum(float(row.get("usd") or 0.0) for row in rows), 6)
        opens.append({
            "key": key,
            "completed_day": completed,
            "elapsed_seconds": elapsed,
            "usd_so_far": detail_usd,
            "day_usd": [by_day[day] for day in sorted(by_day)],
        })
        try:
            mtime = os.path.getmtime(path)
        except OSError:
            mtime = 0
        if mtime >= newest:
            newest = mtime
            parsed = parse_key(key)
            working = completed
            in_progress = False
            if os.path.exists(wal):
                for row in read_jsonl(wal):
                    day = int(row.get("day") or 0)
                    if day > completed:
                        working = max(working, day)
                        in_progress = True
            current = {
                "env": parsed["env"], "case": parsed["case"], "variant": parsed["variant"],
                "agent": parsed["agent"], "seed": parsed["seed"], "day": working,
                "saved": completed, "total": parsed["days"], "in_progress": in_progress,
            }
    return opens, current, problems


def follow_on_for(spec: dict) -> dict | None:
    """The 756-day plain grid that runs after nano_63. No other spec grows a sibling."""
    if os.path.basename(spec.get("out", "")) != "nano_63.jsonl":
        return None
    path = os.path.join("configs", "nano_756.json")
    if not os.path.exists(path):
        return None
    import json
    with open(path) as handle:
        other = json.load(handle)
    if other.get("out") == spec.get("out"):
        return None
    return other


def _borrowed(specs: list[dict]) -> dict[str, list[Sample]]:
    borrowed: dict[str, list[Sample]] = {}
    for spec in specs:
        out = spec.get("out", "results/run.jsonl")
        samples = finished_samples(_read(out), set(_jobs(spec)))
        for name, rows in samples.items():
            borrowed.setdefault(name, []).extend(rows)
    return borrowed


def grid_estimate(spec: dict, *, borrowed: dict[str, list[Sample]] | None = None,
                  out: str | None = None, now: float | None = None, current: dict | None = None,
                  session_started: float | None = None, started_at=file_started) -> GridEstimate:
    now = time.time() if now is None else now
    out = out or spec.get("out", "results/run.jsonl")
    jobs = _jobs(spec)
    records = _read(out)
    done = {rec.get("key") for rec in records if rec.get("status") == "ok" and rec.get("key")}
    opens, scanned_current, problems = scan_opens(
        out, jobs, now, started_at=started_at, skip_keys=done)
    if current is None:
        current = scanned_current
    extra, note, _missing = _elapsed_from_opens(opens)
    # Finished-run seconds already include completed work. Add only the open run.
    return estimate_grid(jobs, records, opens, borrowed=borrowed, label=grid_label(spec),
                         elapsed_extra=extra, elapsed_note=note, current=current, problems=problems)


def progress_lines(spec: dict, *, follow: bool = False, borrowed: dict[str, list[Sample]] | None = None,
                   out: str | None = None, now: float | None = None, current: dict | None = None,
                   session_started: float | None = None, started_at=file_started) -> list[str]:
    now = time.time() if now is None else now
    est = grid_estimate(spec, borrowed=borrowed, out=out, now=now, current=current,
                        session_started=session_started, started_at=started_at)
    lines = [f"progress detail: {problem}" for problem in est.problems]
    session = None if session_started is None else max(0.0, now - session_started)
    lines.extend(format_grid(est, session_seconds=session))
    if not follow:
        return lines
    other = follow_on_for(spec)
    if other is None:
        return lines
    parent_out = out or spec.get("out", "results/run.jsonl")
    parent_samples = finished_samples(_read(parent_out), set(_jobs(spec)))
    sib = grid_estimate(other, borrowed=parent_samples, now=now, started_at=started_at)
    lines.append("next grid:")
    lines.extend(format_grid(sib))
    lines.extend(sequence_lines([est, sib]))
    return lines


def sequence_report(paths: list[str]) -> str:
    import json
    specs = []
    for path in paths:
        with open(path) as handle:
            specs.append(json.load(handle))
    borrowed = _borrowed(specs)
    from .runner import progress_report
    parts = [progress_report(spec, follow=False, borrowed=borrowed) for spec in specs]
    try:
        estimates = [grid_estimate(spec, borrowed=borrowed) for spec in specs]
        parts.append("\n".join(sequence_lines(estimates)))
    except (OSError, CheckpointError, ValueError) as exc:
        parts.append(f"sequence ETA unavailable ({type(exc).__name__})")
    dirs = {os.path.dirname(spec.get("out", "")) for spec in specs}
    if len(specs) > 1 and len(dirs) == 1:
        parts.append(
            "The usage ledger is one shared file for this results directory. "
            "It is not added twice, and it is not the remaining-cost estimate.")
    return "\n\n".join(parts)
