"""Python tool for the 'tools' agent variants (design_bible 7.3).

Runs model-written code in a resource-limited subprocess over the full history.
NOT a security boundary: use only with trusted models on a throwaway host.
"""
from __future__ import annotations

import json
import signal
import subprocess
import sys
import tempfile

_RUNNER = r"""
import sys, json, io, contextlib
import numpy as np
req = json.load(sys.stdin)
g = {"np": np, "day": req["day"], "symbols": req["symbols"],
     "prices": req["prices"], "networth": req["networth"], "info": req.get("info", [])}
buf = io.StringIO()
try:
    with contextlib.redirect_stdout(buf):
        exec(compile(req["code"], "<tool>", "exec"), g)
except BaseException as e:
    print(buf.getvalue()[-2000:], end="")
    print(f"\n[error] {type(e).__name__}: {e}")
else:
    print(buf.getvalue()[-2000:], end="")
"""


def _limits(timeout: int, mem_mb: int):
    def fn():
        try:
            import resource
            resource.setrlimit(resource.RLIMIT_CPU, (timeout + 1, timeout + 1))
            resource.setrlimit(resource.RLIMIT_AS, (mem_mb << 20, mem_mb << 20))
        except Exception:  # non-POSIX
            pass
    return fn


def run_python(code: str, data: dict, timeout: int = 10, mem_mb: int = 2048, max_out: int = 2000) -> str:
    payload = json.dumps({"code": code, **data})
    try:
        with tempfile.TemporaryDirectory() as tmp:
            p = subprocess.run(
                [sys.executable, "-I", "-c", _RUNNER], input=payload, capture_output=True,
                text=True, timeout=timeout, cwd=tmp, preexec_fn=_limits(timeout, mem_mb))
    except subprocess.TimeoutExpired:
        return "[error] tool timed out"
    if p.returncode is not None and p.returncode < 0:
        # Killed by a signal before the wall-clock timeout fired. On macOS the CPU rlimit
        # (SIGXCPU) often wins the race against subprocess's timeout; report it as a timeout.
        sig = -p.returncode
        if sig == getattr(signal, "SIGXCPU", None):
            return "[error] tool timed out (CPU limit)"
        return f"[error] tool killed by signal {signal.Signals(sig).name} (resource limit?)"
    out = (p.stdout or "") + (p.stderr or "")[-500:]
    out = out.strip() or "[no output; use print()]"
    return out[:max_out]
