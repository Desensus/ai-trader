"""
Base class and shared types for all trading strategy implementations.

Every strategy must subclass BaseStrategy and implement the evaluate() method.
The evaluate() method receives a pre-computed IndicatorSet and returns a
StrategySignal describing the strategy's verdict for that asset.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional

from indicators.technical import IndicatorSet


class Direction(Enum):
    """Recommended trade direction from a strategy evaluation."""
    LONG  = "LONG"
    SHORT = "SHORT"
    FLAT  = "FLAT"   # No clear signal / stay out


@dataclass
class StrategySignal:
    """
    Result returned by BaseStrategy.evaluate().

    Scores are in [0, 100] where 100 is maximum conviction.
    """

    strategy_name: str = ""
    direction: Direction = Direction.FLAT
    score: float = 0.0           # Overall strategy conviction score (0-100)
    entry_rationale: str = ""    # Why the strategy likes this setup
    risk_notes: str = ""         # Key risks to monitor
    invalidation: str = ""       # Conditions that would invalidate this signal
    conditions_met: List[str] = field(default_factory=list)    # Signals that fired
    conditions_missed: List[str] = field(default_factory=list) # Signals absent
    is_valid_signal: bool = False  # True only if minimum conditions are met

    def summary(self) -> str:
        """One-line human-readable summary."""
        return (
            f"{self.strategy_name}: {self.direction.value} | "
            f"score={self.score:.1f} | {'VALID' if self.is_valid_signal else 'weak'}"
        )


class BaseStrategy(ABC):
    """
    Abstract base class for all trading strategies.

    Subclasses implement evaluate() to assess an asset's IndicatorSet and
    return a StrategySignal.  The name property must return a unique, human-
    readable strategy identifier.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique strategy name used in logging and reports."""
        ...

    @property
    def description(self) -> str:
        """Short description of what this strategy looks for."""
        return ""

    @abstractmethod
    def evaluate(self, ind: IndicatorSet) -> StrategySignal:
        """
        Evaluate the strategy against a set of pre-computed indicators.

        Args:
            ind: IndicatorSet computed by TechnicalAnalyzer.

        Returns:
            StrategySignal with direction, score, and reasoning.
        """
        ...

    def _clamp(self, value: float, lo: float = 0.0, hi: float = 100.0) -> float:
        """Clamp a value to [lo, hi]."""
        return max(lo, min(hi, value))
