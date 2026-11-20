"""Agent factory. Specs: 'baseline:<name>' or 'llm:<model_name>:<variant>'."""
from __future__ import annotations

from .base import Agent
from .baselines import BASELINES
from .clients import make_client, LLMClient
from .llm import LLMAgent, VARIANTS


def make_agent(spec: str, models: dict | None = None, clients: dict | None = None,
               budgets: dict | None = None, transcript=None, seed: int = 0, **llm_kw) -> Agent:
    kind, _, rest = spec.partition(":")
    if kind == "baseline":
        if rest not in BASELINES:
            raise KeyError(f"unknown baseline {rest!r}; known: {sorted(BASELINES)}")
        cls = BASELINES[rest]
        return cls(seed=seed) if rest == "random" else cls()
    if kind == "llm":
        model, _, variant = rest.rpartition(":")
        if not model or variant not in VARIANTS:
            raise ValueError(f"llm spec must be 'llm:<model>:<{'|'.join(VARIANTS)}>', got {spec!r}")
        clients = clients if clients is not None else {}
        if model not in clients:
            if not models or model not in models:
                raise KeyError(f"model {model!r} not in models config")
            clients[model] = make_client(models[model], (budgets or {}).get(model))
        return LLMAgent(clients[model], variant, transcript=transcript, label=f"{model}:{variant}",
                        **{**models[model].get("agent", {}), **llm_kw} if models and model in models else llm_kw)
    raise ValueError(f"unknown agent spec {spec!r}")


__all__ = ["Agent", "make_agent", "LLMAgent", "BASELINES", "VARIANTS", "LLMClient"]
