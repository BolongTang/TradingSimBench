"""Record what a local run actually ran on: Ollama version, exact model digests and quantization,
context length, and the machine. Commit the output next to the results (reproducibility)."""
from __future__ import annotations

import datetime as _dt
import json
import os
import platform
import subprocess
import urllib.request

from .agents.clients import load_models


def _get(url: str, body: dict | None = None, timeout: float = 10.0):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, headers={"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def _machine() -> dict:
    info = {"platform": platform.platform(), "machine": platform.machine(), "python": platform.python_version()}
    try:  # Apple Silicon chip name and memory
        info["chip"] = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                                      text=True, timeout=5).stdout.strip() or None
        mem = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=5).stdout.strip()
        info["memory_gb"] = round(int(mem) / 2**30, 1) if mem else None
    except Exception:
        pass
    try:  # NVIDIA GPU (cloud boxes)
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10).stdout.strip()
        if gpu:
            info["gpu"] = gpu
    except Exception:
        pass
    return info


def collect(models_path: str) -> dict:
    models = load_models(models_path)
    out = {"recorded_at": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
           "machine": _machine(), "env": {k: os.environ.get(k) for k in ("OLLAMA_CONTEXT_LENGTH",)},
           "servers": {}, "models": {}}
    for key, cfg in models.items():
        if cfg.get("provider") != "openai_compat" or "localhost" not in cfg.get("base_url", ""):
            continue
        root = cfg["base_url"].rstrip("/").removesuffix("/v1")
        if root not in out["servers"]:
            try:
                tags = _get(f"{root}/api/tags").get("models", [])
                out["servers"][root] = {"version": _get(f"{root}/api/version").get("version"),
                                        "_tags": {m["name"]: m for m in tags}}
            except Exception as e:
                out["servers"][root] = {"error": f"{type(e).__name__}: {e}", "_tags": {}}
        tag = out["servers"][root]["_tags"].get(cfg["model"]) or {}
        rec = {"model": cfg["model"], "digest": tag.get("digest"), "size_bytes": tag.get("size"),
               "details": tag.get("details")}
        try:
            show = _get(f"{root}/api/show", {"model": cfg["model"]})
            rec["capabilities"] = show.get("capabilities")
            rec["parameters"] = show.get("parameters")
        except Exception as e:
            rec["show_error"] = f"{type(e).__name__}: {e}"
        try:  # context length of the loaded copy, if the model is in memory right now
            for m in _get(f"{root}/api/ps").get("models", []):
                if m.get("name") == cfg["model"]:
                    rec["loaded_context_length"] = m.get("context_length")
        except Exception:
            pass
        out["models"][key] = rec
    for s in out["servers"].values():
        s.pop("_tags", None)
    return out


def save(info: dict, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(info, f, indent=1)
