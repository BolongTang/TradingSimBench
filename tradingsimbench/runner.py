"""Grid runner: stages of (env x market x agent x seed) -> JSONL.

Completed runs are skipped. An unfinished run resumes from its day checkpoint:
saved days are replayed with no model calls, and completions already flushed for
the current day are replayed from the write-ahead log. Re-running the same
command is the resume command. Ctrl+C once stops before the next model call;
Ctrl+C again aborts immediately.
"""
from __future__ import annotations

import gzip
import json
import os
import signal
import time

from .agents import UnsupportedVariant, make_agent
from .agents.clients import BUDGET_ENV_VAR, MARGIN_ENV_VAR, BudgetExceeded, Completion, SpendLedger, load_models
from .checkpoint import (
    CheckpointError,
    Interrupted,
    append_jsonl,
    checkpoint_paths,
    fingerprint,
    git_head,
    load_checkpoint,
    load_wal,
    require_compatible,
    save_checkpoint,
    usage_for_key,
    usage_for_key_detail,
    usage_path_for,
    usage_spent,
    usage_summary,
)
from .config import EnvConfig
from .engine import simulate
from .markets import get_case
from .presets import env_from_preset


class RunControl:
    def __init__(self):
        self.stop = False
        self.completed_day = 0

    def request_stop(self, signum=None, frame=None):
        if self.stop:
            raise KeyboardInterrupt("second interrupt")
        self.stop = True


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


def iter_jobs(spec: dict):
    for st in stages_of(spec):
        days = st.get("total_days")
        envs = resolve_envs(st["envs"], days)
        for env_name, env in envs.items():
            for case_key in st["cases"]:
                for agent_spec in st["agents"]:
                    for seed in st["seeds"]:
                        yield run_key(env_name, case_key, agent_spec, seed, env.total_days)


def _request_extra(agent, model_cfg: dict | None) -> dict:
    extra = {}
    if model_cfg:
        extra["model"] = model_cfg.get("model")
        extra["reasoning_on"] = model_cfg.get("reasoning_on")
        extra["reasoning_off"] = model_cfg.get("reasoning_off")
        extra["token_param"] = model_cfg.get("token_param", "max_completion_tokens")
        extra["price_in"] = model_cfg.get("price_in", 0.0)
        extra["price_out"] = model_cfg.get("price_out", 0.0)
    if hasattr(agent, "variant"):
        extra["variant"] = agent.variant
        extra["max_completion_tokens"] = agent.max_tokens + getattr(agent, "tools_max_tokens_bonus", 0)
        extra["truncation_retry_hint"] = bool(getattr(agent, "truncation_retry_hint", False))
    return extra


def _usage_record(out: str, key: str, agent, client, model: str | None) -> dict:
    """Usage for this run only.

    The client object is shared by every variant of a model, so its counters include
    earlier runs. The usage ledger is already one row per billed call for this key,
    including calls made before a resume. Tool calls and empty replies are not on
    that ledger; those counters live on the agent and are restored from the checkpoint.
    """
    if client is None:
        return agent.usage() if agent is not None else {}
    detail = usage_for_key_detail(out, key)
    return {
        "model": getattr(client, "model", None) or model or "",
        "calls": detail["calls"],
        "usd": detail["usd"],
        "in": detail["in"],
        "out": detail["out"],
        "cache_read": detail["cache_read"],
        "cache_write": detail["cache_write"],
        "tool_calls": int(getattr(agent, "tool_calls_total", 0) or 0),
        "truncated": detail["truncated"],
        "empty_completions": int(getattr(agent, "n_empty", 0) or 0),
        "reasoning_tokens": detail["reasoning_tokens"],
    }


def _agent_snapshot(agent) -> dict:
    return {
        "tool_calls_total": int(getattr(agent, "tool_calls_total", 0) or 0),
        "n_truncated": int(getattr(agent, "n_truncated", 0) or 0),
        "n_empty": int(getattr(agent, "n_empty", 0) or 0),
        "reasoning_tokens_total": int(getattr(agent, "reasoning_tokens_total", 0) or 0),
    }


def _completion_from_wal(row: dict) -> Completion:
    return Completion(
        text=row.get("text") or "",
        in_tokens=int(row.get("in") or 0),
        out_tokens=int(row.get("out") or 0),
        cache_read_tokens=int(row.get("cache_read") or 0),
        cache_write_tokens=int(row.get("cache_write") or 0),
        reasoning_tokens=int(row.get("reasoning_tokens") or 0),
        finish_reason=str(row.get("finish_reason") or ""),
        truncated=bool(row.get("truncated")),
        model_reported=str(row.get("model_reported") or ""),
        refusal=str(row.get("refusal") or ""),
    )


def progress_report(spec: dict, out: str | None = None, *, follow: bool = True,
                    borrowed: dict | None = None) -> str:
    out = out or spec.get("out", "results/run.jsonl")
    records = _read(out)
    done = {r["key"] for r in records if r.get("status") == "ok"}
    jobs = list(iter_jobs(spec))
    resumable = 0
    for key in jobs:
        if key in done:
            continue
        path, _wal = checkpoint_paths(out, key)
        saved = load_checkpoint(path) if os.path.exists(path) else None
        if saved and int(saved.get("completed_day") or 0) > 0 and not saved.get("finished"):
            resumable += 1
    usage = usage_summary(out)
    lines = [
        f"results: {out}",
        f"runs complete: {sum(1 for k in jobs if k in done)} / {len(jobs)}",
        f"runs with a day checkpoint still open: {resumable}",
        f"usage ledger: {usage['calls']} calls, in={usage['in']}, out={usage['out']}, "
        f"reasoning_tokens={usage['reasoning_tokens']}, truncated={usage['truncated']}, "
        f"estimated ${usage['usd']:.4f}",
        "Estimated dollars are computed from reported token counts and configs/models.json prices. "
        "The provider invoice is the actual spend.",
    ]
    incomplete = [r for r in records if r.get("status") != "ok" and r.get("key") not in done]
    if incomplete:
        lines.append(f"result lines that are not ok: {len(incomplete)} (a later ok line supersedes the same key)")
    try:
        from .progress import progress_lines
        lines.extend(progress_lines(spec, follow=follow, borrowed=borrowed, out=out))
    except Exception as exc:
        lines.append(f"progress detail unavailable ({type(exc).__name__})")
    return "\n".join(lines)


def run_grid(spec: dict, models_path: str | None = None, log=print, *,
             stop_before_day: int | None = None, stop_after_completions: int | None = None,
             handle_sigint: bool = True) -> str:
    out = spec.get("out", "results/run.jsonl")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    models = load_models(models_path) if models_path else {}
    prior = _read(out)
    done = {r["key"] for r in prior if r.get("status") == "ok"}
    ledger = SpendLedger.from_env(spent=usage_spent(out, prior))
    jobs = list(iter_jobs(spec))
    log(f"[plan] {sum(1 for k in jobs if k in done)}/{len(jobs)} runs already complete")
    log(f"[budget] ${ledger.spent:.4f} already recorded of ${ledger.limit:.2f} "
        f"(margin ${ledger.margin:.2f}; {BUDGET_ENV_VAR}, {MARGIN_ENV_VAR})")
    clients: dict = {}
    exhausted: set = set()
    skipped_variants: set = set()
    fails: dict = {}  # model -> consecutive failed runs
    control = RunControl()
    session_started = time.time()
    previous_sigint = signal.getsignal(signal.SIGINT) if handle_sigint else None
    if handle_sigint:
        signal.signal(signal.SIGINT, control.request_stop)

    try:
        with open(out, "a") as fout:
            for recovery in range(4):
                for st in stages_of(spec):
                    days = st.get("total_days")
                    note = st.get("_note") or st.get("name") or ""
                    if note and recovery == 0:
                        log(f"[stage] {note}")
                    envs = resolve_envs(st["envs"], days)
                    budgets = st.get("budget_usd", {})
                    tdir = os.path.join(os.path.dirname(out) or ".", "transcripts") if st.get("transcripts") else None
                    if tdir:
                        os.makedirs(tdir, exist_ok=True)
                    for env_name, env in envs.items():
                        for case_key in st["cases"]:
                            for agent_spec in st["agents"]:
                                for seed in st["seeds"]:
                                    if control.stop:
                                        raise Interrupted(control.completed_day, "stopped between runs")
                                    key = run_key(env_name, case_key, agent_spec, seed, env.total_days)
                                    if key in done:
                                        continue
                                    model = agent_spec.split(":")[1] if agent_spec.startswith("llm:") else None
                                    if model in exhausted:
                                        continue
                                    _run_one(
                                        spec_out=out, fout=fout, key=key, env_name=env_name, env=env,
                                        case_key=case_key, agent_spec=agent_spec, seed=seed, st=st,
                                        models=models, clients=clients, budgets=budgets, ledger=ledger,
                                        tdir=tdir, log=log, exhausted=exhausted, skipped_variants=skipped_variants,
                                        fails=fails, control=control, stop_before_day=stop_before_day,
                                        stop_after_completions=stop_after_completions, spec=spec,
                                        session_started=session_started)
                                    if rec_done(out, key):
                                        done.add(key)
                unfinished = []
                for key in jobs:
                    if key in done:
                        continue
                    agent_spec = key.split("|")[2]
                    model = agent_spec.split(":")[1] if agent_spec.startswith("llm:") else None
                    if model in exhausted:
                        continue
                    unfinished.append(key)
                if not unfinished or recovery == 3:
                    if unfinished:
                        log(f"[incomplete] {len(unfinished)} runs are still not ok. "
                            "Checkpoints were kept. Resume the same command to continue.")
                    break
                log(f"[recover] {len(unfinished)} runs are not ok. "
                    "Resuming them from the last checkpoint, without repeating saved calls.")
    except Interrupted as exc:
        log(f"[pause] {exc}. Re-run the same command to continue from the last completed day. "
            "Checkpoints were not deleted.")
        raise
    finally:
        if handle_sigint:
            signal.signal(signal.SIGINT, previous_sigint)
    return out


def rec_done(out: str, key: str) -> bool:
    return any(r.get("key") == key and r.get("status") == "ok" for r in _read(out))


def _is_transient(exc: BaseException) -> bool:
    """A dropped connection or timeout. The checkpoint is still valid, so the run can resume."""
    return isinstance(exc, (ConnectionError, TimeoutError))


def _emit_progress(log, spec, *, session_started, current=None) -> None:
    """Progress display must never stop a paid run."""
    try:
        from .progress import progress_lines
        now = time.time()
        for line in progress_lines(spec, follow=True, session_started=session_started,
                                   current=current, now=now):
            log("[progress] " + line)
    except Exception as exc:
        log(f"[progress] display skipped ({type(exc).__name__})")


def _run_one(*, spec_out, fout, key, env_name, env, case_key, agent_spec, seed, st, models, clients,
             budgets, ledger, tdir, log, exhausted, skipped_variants, fails, control,
             stop_before_day, stop_after_completions, spec=None, session_started=None):
    model = agent_spec.split(":")[1] if agent_spec.startswith("llm:") else None
    ckpt_path, wal_path = checkpoint_paths(spec_out, key)
    tfile = None
    tpath = None
    created_transcript = False
    nrec = [0]
    day_box = {"day": 0}
    head = git_head()

    def cb(rec, n=nrec):
        n[0] += rec.get("role") == "assistant"
        tfile.write(json.dumps(rec) + "\n")
        tfile.flush()

    agent = None
    try:
        agent = make_agent(agent_spec, models, clients, budgets, transcript=cb if tdir and model else None,
                           seed=seed, ledger=ledger)
    except UnsupportedVariant as e:
        if agent_spec not in skipped_variants:
            log(f"[skip] {e}")
            skipped_variants.add(agent_spec)
        return

    model_cfg = models.get(model) if model else None
    current_fp = fingerprint(env.to_dict(), case_key, agent_spec, seed, env.total_days,
                             _request_extra(agent, model_cfg))
    saved = load_checkpoint(ckpt_path)
    if saved:
        require_compatible(saved, current_fp, ckpt_path)
        saved_git = saved.get("git") or ""
        if saved_git and head and saved_git != head:
            log(f"[checkpoint] {key}: code commit changed {saved_git[:8]} -> {head[:8]}, "
                "but the checkpoint identity matches. Resuming.")
        log(f"[resume] {key}: last completed day {saved.get('completed_day')} / {env.total_days}")
    # Day-level checkpoint covers finished days. Completions already flushed for the
    # next day (a crash mid-day) are replayed even when no day checkpoint exists yet.
    next_day = int(saved.get("completed_day") or 0) + 1 if saved else 1
    replay_rows = load_wal(wal_path, next_day)
    client = getattr(agent, "client", None)

    new_calls = {"n": 0}

    def on_completion(c: Completion):
        cost = client.pricing.cost(c) if client is not None else 0.0
        row = {
            "key": key, "day": day_box["day"], "usd": cost, "in": c.in_tokens, "out": c.out_tokens,
            "cache_read": c.cache_read_tokens, "cache_write": c.cache_write_tokens,
            "reasoning_tokens": c.reasoning_tokens, "truncated": c.truncated,
            "finish_reason": c.finish_reason, "model": getattr(client, "model", model),
            "model_reported": c.model_reported,
        }
        append_jsonl(usage_path_for(spec_out), row)
        append_jsonl(wal_path, {**row, "text": c.text, "refusal": c.refusal})
        new_calls["n"] += 1
        if stop_after_completions is not None and new_calls["n"] >= stop_after_completions:
            control.stop = True

    if client is not None:
        client.control = control
        client.on_completion = on_completion
        client._replay = [_completion_from_wal(r) for r in replay_rows]

    if tdir and model:
        tpath = os.path.join(tdir, key.replace("|", "_").replace(":", "-") + ".jsonl.gz")
        created_transcript = not os.path.exists(tpath)
        tfile = gzip.open(tpath, "at")

    # The transcript callback closed over tfile before it was opened. Rebind by replacing the agent hook.
    if tfile is not None and hasattr(agent, "transcript"):
        agent.transcript = cb

    usd0 = ledger.spent
    t0 = time.time()
    rec = {"key": key, "env_name": env_name, "case": str(case_key), "agent": agent_spec,
           "seed": seed, "days": env.total_days, "title": get_case(case_key).title,
           "git": head}
    outcome = None

    def progress_now(day: int, *, in_progress: bool) -> None:
        if spec is None:
            return
        saved = day - 1 if in_progress else day
        _emit_progress(log, spec, session_started=session_started, current={
            "env": env_name, "case": str(case_key), "agent": agent_spec, "seed": seed,
            "day": day, "saved": max(saved, 0), "total": env.total_days, "in_progress": in_progress,
        })

    try:
        def on_day(state, fp=current_fp):
            state = dict(state)
            state.update(schema=1, fingerprint=fp, key=key, git=head,
                         agent=_agent_snapshot(agent),
                         identity={"env": env.to_dict(), "case": str(case_key), "agent": agent_spec,
                                   "seed": seed, "days": env.total_days})
            save_checkpoint(ckpt_path, state)
            if model:
                progress_now(day_box["day"], in_progress=False)

        res = simulate(
            get_case(case_key), agent, env, seed, max_retries=st.get("max_retries", 2),
            replay_targets=(saved or {}).get("targets") or [],
            verify_state=saved, agent_restore=(saved or {}).get("agent"),
            on_day_complete=on_day, stop_control=control,
            stop_before_day=stop_before_day, day_box=day_box)
        rec.update(status="ok", **res.to_dict(st.get("include_history", True)))
        outcome = "ok"
    except BudgetExceeded as e:
        rec.update(status="incomplete", error=str(e))
        outcome = "budget"
        exhausted.add(model)
        log(f"[budget] {e}; skipping remaining runs for {model}")
    except Interrupted:
        if spec is not None and day_box["day"] >= 1:
            progress_now(day_box["day"], in_progress=True)
        raise
    except CheckpointError:
        raise
    except Exception as e:  # keep the grid going; record the failure
        rec.update(status="error", error=f"{type(e).__name__}: {e}")
        outcome = "error"
        if model and _is_transient(e):
            log(f"[retry-later] {key}: {e}. The checkpoint was kept.")
        elif model:
            fails[model] = fails.get(model, 0) + 1
            if fails[model] >= 3:
                exhausted.add(model)
                log(f"[abort] {model}: 3 consecutive failures ({rec['error'][:80]}); "
                    "skipping its remaining runs (re-run to resume)")
    finally:
        if tfile is not None:
            tfile.close()
            if created_transcript and nrec[0] == 0 and tpath and os.path.exists(tpath):
                os.remove(tpath)
        if client is not None:
            client.control = None
            client.on_completion = None
            client._replay = []
    if outcome is None:
        return
    if model and outcome == "ok":
        fails[model] = 0
    rec["usage"] = _usage_record(spec_out, key, agent, client, model)
    rec["run_usd"] = round(ledger.spent - usd0, 6)
    rec["run_usd_total"] = round(usage_for_key(spec_out, key), 6)
    rec["seconds"] = round(time.time() - t0, 2)
    if saved:
        rec["resumed_from_day"] = int(saved.get("completed_day") or 0)
    fout.write(json.dumps(rec) + "\n")
    fout.flush()
    os.fsync(fout.fileno())
    extra = ""
    if rec["status"] == "ok" and model:
        usage = rec["usage"]
        extra = (f" [trade-days={rec['n_trade_days']} invalid-fallback-days={rec['n_invalid_fallbacks']}"
                 f" retries={rec['n_invalid_retries']} tool-calls={usage.get('tool_calls', 0)}"
                 f" truncated={usage.get('truncated', 0)} reasoning-tokens={usage.get('reasoning_tokens', 0)}]")
    log(f"{key}: {rec['status']}" + (f" score={rec['score']:.2f}" if rec["status"] == "ok" else "") + extra
        + (f" ${rec['run_usd']:.4f}" if rec["run_usd"] else ""))
    if spec is not None:
        _emit_progress(log, spec, session_started=session_started)
