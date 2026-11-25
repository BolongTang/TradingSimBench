"""Day-level checkpoints and the append-only usage ledger.

A checkpoint is written only after a trading day has been fully accounted for.
Resuming replays those days from the saved targets and the market seed, then
continues. API completions for an unfinished day are stored in a write-ahead
log so a crash between calls does not repeat work that was durably saved.

Exactly-once billing is not possible: if the provider charges a request and the
process dies before that response is flushed to the write-ahead log, the call
cannot be recovered and a resume will make it again. One call can also be
charged twice if the client times out after the server has already done the
work. The checkpoint interval makes that loss at most the unsaved tail of the
current day, not the days already stored.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from functools import lru_cache

SCHEMA = 1


class CheckpointError(RuntimeError):
    """A checkpoint exists but cannot be used. The file is left untouched."""


class CheckpointIncompatible(CheckpointError):
    pass


class CheckpointMismatch(CheckpointError):
    """Replaying a checkpoint did not reproduce the saved portfolio state."""


class Interrupted(RuntimeError):
    """The run was paused. Completed days stay in the checkpoint."""

    def __init__(self, completed_day: int = 0, message: str = ""):
        self.completed_day = int(completed_day)
        super().__init__(message or f"stopped after completed day {self.completed_day}")


def atomic_write(path: str, text: str) -> None:
    directory = os.path.dirname(path) or "."
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=directory, prefix=".ckpt-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def append_jsonl(path: str, record: dict) -> None:
    directory = os.path.dirname(path) or "."
    os.makedirs(directory, exist_ok=True)
    line = json.dumps(record, separators=(",", ":")) + "\n"
    with open(path, "a") as handle:
        handle.write(line)
        handle.flush()
        os.fsync(handle.fileno())


def read_jsonl(path: str) -> list[dict]:
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path) as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # a crash can leave a partial final line
    return rows


def usage_path_for(out: str) -> str:
    return os.path.join(os.path.dirname(out) or ".", "usage.jsonl")


def checkpoint_paths(out: str, key: str) -> tuple[str, str]:
    safe = key.replace("|", "_").replace(":", "-").replace("/", "_")
    directory = os.path.join(os.path.dirname(out) or ".", "checkpoints")
    return os.path.join(directory, safe + ".json"), os.path.join(directory, safe + ".wal.jsonl")


def usage_spent(out: str, prior_results: list[dict]) -> float:
    """Spend already recorded. Usage lines win for any run they mention; result
    lines cover older runs that predate the usage ledger. The two are not added
    for the same key, so a restart does not double-count."""
    rows = read_jsonl(usage_path_for(out))
    covered = {r.get("key") for r in rows if r.get("key")}
    usage = sum(float(r.get("usd") or 0.0) for r in rows)
    legacy = sum(float(r.get("run_usd") or 0.0) for r in prior_results if r.get("key") not in covered)
    return usage + legacy


def usage_for_key_detail(out: str, key: str) -> dict:
    """Billed usage for one run. Rows for other runs are excluded, including runs that shared a client."""
    rows = [r for r in read_jsonl(usage_path_for(out)) if r.get("key") == key]
    detail = {"calls": len(rows), "usd": 0.0, "in": 0, "out": 0, "cache_read": 0, "cache_write": 0,
              "reasoning_tokens": 0, "truncated": 0}
    for row in rows:
        detail["usd"] += float(row.get("usd") or 0.0)
        detail["in"] += int(row.get("in") or 0)
        detail["out"] += int(row.get("out") or 0)
        detail["cache_read"] += int(row.get("cache_read") or 0)
        detail["cache_write"] += int(row.get("cache_write") or 0)
        detail["reasoning_tokens"] += int(row.get("reasoning_tokens") or 0)
        detail["truncated"] += int(bool(row.get("truncated")))
    detail["usd"] = round(detail["usd"], 6)
    return detail


def usage_for_key(out: str, key: str) -> float:
    return usage_for_key_detail(out, key)["usd"]


def usage_summary(out: str) -> dict:
    rows = read_jsonl(usage_path_for(out))
    summary = {"calls": len(rows), "usd": 0.0, "in": 0, "out": 0, "reasoning_tokens": 0,
               "truncated": 0, "by_model": {}}
    for row in rows:
        summary["usd"] += float(row.get("usd") or 0.0)
        summary["in"] += int(row.get("in") or 0)
        summary["out"] += int(row.get("out") or 0)
        summary["reasoning_tokens"] += int(row.get("reasoning_tokens") or 0)
        summary["truncated"] += int(bool(row.get("truncated")))
        model = row.get("model") or "?"
        bucket = summary["by_model"].setdefault(model, {"calls": 0, "usd": 0.0})
        bucket["calls"] += 1
        bucket["usd"] += float(row.get("usd") or 0.0)
    summary["usd"] = round(summary["usd"], 6)
    return summary


@lru_cache(maxsize=1)
def code_fingerprint() -> str:
    import inspect

    from .agents import llm
    from .engine import simulate

    parts = [
        inspect.getsource(simulate),
        inspect.getsource(llm.build_system),
        inspect.getsource(llm.build_user),
        inspect.getsource(llm.LLMAgent.decide),
    ]
    return hashlib.sha256("".join(parts).encode()).hexdigest()[:16]


def git_head() -> str:
    try:
        import subprocess
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=os.path.dirname(os.path.dirname(__file__)),
            text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return ""


def fingerprint(env: dict, case_key, agent_spec: str, seed: int, days: int, extra: dict) -> str:
    payload = {
        "schema": SCHEMA,
        "env": env,
        "case": str(case_key),
        "agent": agent_spec,
        "seed": int(seed),
        "days": int(days),
        "extra": extra,
        "code": code_fingerprint(),
    }
    blob = json.dumps(payload, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()[:20]


def load_checkpoint(path: str) -> dict | None:
    if not os.path.exists(path):
        return None
    with open(path) as handle:
        try:
            data = json.load(handle)
        except json.JSONDecodeError as exc:
            raise CheckpointError(
                f"corrupt checkpoint {path}: {exc}. It was not deleted and the run was not restarted.") from exc
    if not isinstance(data, dict):
        raise CheckpointError(f"corrupt checkpoint {path}: expected an object. It was not deleted.")
    if int(data.get("schema", -1)) != SCHEMA:
        raise CheckpointIncompatible(
            f"checkpoint schema {data.get('schema')!r} in {path} does not match this code (schema {SCHEMA}). "
            "Refusing to resume or overwrite it.")
    return data


def save_checkpoint(path: str, data: dict) -> None:
    """Atomically replace a checkpoint. Never replace one with an older day or a different identity."""
    if os.path.exists(path):
        old = load_checkpoint(path)
        if old.get("fingerprint") != data.get("fingerprint"):
            raise CheckpointIncompatible(
                f"refusing to overwrite {path}: it belongs to a different configuration or code version.")
        if int(old.get("completed_day", -1)) > int(data.get("completed_day", -1)):
            raise CheckpointError(
                f"refusing to overwrite {path}: on-disk day {old.get('completed_day')} is ahead of "
                f"day {data.get('completed_day')}.")
    data = dict(data)
    data["schema"] = SCHEMA
    atomic_write(path, json.dumps(data, separators=(",", ":")))


def load_wal(path: str, day: int) -> list[dict]:
    return [row for row in read_jsonl(path) if int(row.get("day", -1)) == int(day)]


def require_compatible(saved: dict, current: str, path: str) -> None:
    if saved.get("fingerprint") != current:
        raise CheckpointIncompatible(
            f"checkpoint {path} does not match the current configuration or code "
            f"(saved {saved.get('fingerprint')} != current {current}). "
            "The file was left in place. Refusing to restart this run from day 1, "
            "because that would repeat completed model calls.")
