"""Agent interface (design_bible sec. 7.1)."""
from __future__ import annotations

from typing import Optional


class Agent:
    name = "agent"

    def reset(self, *, env, symbols: list[str], disclosure: str = "") -> None:
        """Called once at the start of every run."""

    def decide(self, obs, feedback: Optional[str] = None):
        """Return desired holdings {ticker: shares} (or None if no parseable answer).
        `feedback` is the validator's error when re-prompting within the same day."""
        raise NotImplementedError

    def usage(self) -> dict:
        return {}
