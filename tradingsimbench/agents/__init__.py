"""Agent factory. Specs: 'baseline:<name>' or 'llm:<model_name>:<variant>'."""
from __future__ import annotations

from .base import Agent
from .baselines import BASELINES
from .clients import LLMClient, make_client


class UnsupportedVariant(ValueError):
    """The model config says this reasoning/tool variant cannot be run on this model."""
from .llm import VARIANTS, LLMAgent  # noqa: E402  (UnsupportedVariant must exist before llm imports it)


def make_agent(spec: str, models: dict | None = None, clients: dict | None = None,
               budgets: dict | None = None, transcript=None, seed: int = 0, ledger=None, **llm_kw) -> Agent:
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
        if not models or model not in models:
            raise KeyError(f"model {model!r} not in models config")
        allowed = models[model].get("variants")
        if allowed is not None and variant not in allowed:
            raise UnsupportedVariant(f"{model} does not support variant {variant!r} (supports {allowed})")
        if model not in clients:
            clients[model] = make_client(models[model], (budgets or {}).get(model), ledger)
        kw = {**models[model].get("agent", {}), **llm_kw}
        if models[model].get("send_seed"):  # pass the run seed to the server (local models: reproducible sampling)
            kw.setdefault("seed", seed)
        return LLMAgent(clients[model], variant, transcript=transcript, label=f"{model}:{variant}", **kw)
    raise ValueError(f"unknown agent spec {spec!r}")


__all__ = ["Agent", "make_agent", "UnsupportedVariant", "LLMAgent", "BASELINES", "VARIANTS", "LLMClient"]
