"""TradingSimBench: synthetic agentic daily-rebalancing benchmark."""
from .config import EnvConfig
from .engine import RunResult, simulate

__all__ = ["EnvConfig", "simulate", "RunResult"]
__version__ = "0.1.0"
