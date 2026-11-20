"""TradingSimBench: synthetic agentic day-trading benchmark."""
from .config import EnvConfig
from .engine import simulate, RunResult

__all__ = ["EnvConfig", "simulate", "RunResult"]
__version__ = "0.1.0"
