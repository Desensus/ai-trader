"""
Strategy Performance Tracker.

Reads historical trade outcomes from the FeedbackStore and computes per-strategy
and per-asset performance metrics.  These metrics are surfaced in two ways:

1. As a text summary injected into LLM prompts so the model has historical context.
2. As a boost factor dict passed to the OpportunityScorer to weight historically
   successful strategies higher in the composite score.

This module does NOT modify any code or strategy implementations — it only
adjusts the weighting of signals at runtime based on empirical performance.
"""

from collections import defaultdict
from typing import Dict, List, Optional, Tuple

from core.logger import get_logger
from learning.feedback_store import FeedbackStore, TradeOutcome

log = get_logger(__name__)


class PerformanceStats:
    """Aggregated performance statistics for one strategy (or one asset)."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.total_trades = 0
        self.winning_trades = 0
        self.losing_trades = 0
        self.total_pnl_pct = 0.0
        self.total_net_pnl_pct = 0.0
        self.max_drawdown_pct = 0.0
        self.avg_holding_bars = 0.0
        self._pnl_list: List[float] = []

    @property
    def win_rate(self) -> float:
        if self.total_trades == 0:
            return 0.0
        return self.winning_trades / self.total_trades

    @property
    def avg_pnl(self) -> float:
        if self.total_trades == 0:
            return 0.0
        return self.total_pnl_pct / self.total_trades

    @property
    def avg_net_pnl(self) -> float:
        if self.total_trades == 0:
            return 0.0
        return self.total_net_pnl_pct / self.total_trades

    @property
    def expectancy(self) -> float:
        """Win rate * avg win - lose rate * avg loss (simplified)."""
        return self.win_rate * self.avg_net_pnl

    def record(self, outcome: TradeOutcome) -> None:
        """Add one trade outcome to this stat set."""
        self.total_trades += 1
        pnl = outcome.pnl_pct or 0.0
        net = outcome.net_pnl_pct or 0.0
        self.total_pnl_pct += pnl
        self.total_net_pnl_pct += net
        self._pnl_list.append(net)

        if net > 0:
            self.winning_trades += 1
        else:
            self.losing_trades += 1

        if outcome.holding_bars:
            n = self.total_trades
            self.avg_holding_bars = (
                (self.avg_holding_bars * (n - 1) + outcome.holding_bars) / n
            )

        # Running max drawdown (peak-to-trough over series)
        if len(self._pnl_list) >= 2:
            cumulative = [sum(self._pnl_list[:i+1]) for i in range(len(self._pnl_list))]
            peak = cumulative[0]
            for val in cumulative:
                if val > peak:
                    peak = val
                dd = peak - val
                if dd > self.max_drawdown_pct:
                    self.max_drawdown_pct = dd

    def summary_text(self) -> str:
        """Human-readable one-paragraph summary for LLM prompt injection."""
        if self.total_trades == 0:
            return f"{self.name}: No trade history available."
        return (
            f"{self.name}: {self.total_trades} trades | "
            f"win_rate={self.win_rate:.0%} | "
            f"avg_net_pnl={self.avg_net_pnl:+.2f}% | "
            f"expectancy={self.expectancy:+.2f}% | "
            f"max_drawdown={self.max_drawdown_pct:.2f}% | "
            f"avg_hold={self.avg_holding_bars:.0f} bars"
        )

    def score_boost(self) -> float:
        """
        Calculate a boost factor to apply to the scoring engine.

        Returns a value in [-0.30, +0.30].  Positive = historically successful
        strategy, negative = underperforming.  Applied as a multiplier bonus.
        """
        if self.total_trades < 3:
            return 0.0  # not enough data to draw conclusions

        boost = 0.0
        # Win rate contribution
        if self.win_rate >= 0.60:
            boost += 0.10
        elif self.win_rate >= 0.50:
            boost += 0.05
        elif self.win_rate <= 0.35:
            boost -= 0.10

        # Expectancy contribution
        if self.expectancy > 0.5:
            boost += 0.10
        elif self.expectancy > 0:
            boost += 0.05
        elif self.expectancy < -0.5:
            boost -= 0.10

        # Drawdown penalty
        if self.max_drawdown_pct > 15:
            boost -= 0.10

        return max(-0.30, min(0.30, boost))


class PerformanceTracker:
    """
    Analyses historical trade outcomes to generate performance summaries and
    boost factors for the scoring engine.

    Usage::

        tracker = PerformanceTracker()
        boosts = tracker.get_strategy_boosts()
        context = tracker.build_performance_context()
    """

    def __init__(self, store: Optional[FeedbackStore] = None) -> None:
        self._store = store or FeedbackStore()
        self._strategy_stats: Dict[str, PerformanceStats] = {}
        self._asset_stats:    Dict[str, PerformanceStats] = {}
        self._computed = False

    def compute(self, days: int = 90) -> None:
        """
        (Re)compute all performance statistics from the feedback database.

        Args:
            days: How many days of history to include.
        """
        outcomes = self._store.get_recent_outcomes(days=days)
        self._strategy_stats = {}
        self._asset_stats = {}

        for outcome in outcomes:
            # Per-strategy stats
            strat = outcome.strategy or "Unknown"
            if strat not in self._strategy_stats:
                self._strategy_stats[strat] = PerformanceStats(strat)
            self._strategy_stats[strat].record(outcome)

            # Per-asset stats
            asset = outcome.asset or "Unknown"
            if asset not in self._asset_stats:
                self._asset_stats[asset] = PerformanceStats(asset)
            self._asset_stats[asset].record(outcome)

        self._computed = True
        log.info(
            "PerformanceTracker computed — %d outcomes, %d strategies, %d assets",
            len(outcomes),
            len(self._strategy_stats),
            len(self._asset_stats),
        )

    def get_strategy_boosts(self) -> Dict[str, float]:
        """
        Return a dict of strategy_name → boost_factor for the OpportunityScorer.

        Only strategies with >= 3 trades contribute a boost.  Others return 0.
        """
        if not self._computed:
            self.compute()
        return {
            name: stats.score_boost()
            for name, stats in self._strategy_stats.items()
        }

    def build_performance_context(self) -> str:
        """
        Build a text block summarising strategy performance for LLM prompt injection.

        Returns empty string if no trade history exists.
        """
        if not self._computed:
            self.compute()

        if not self._strategy_stats:
            return ""

        lines = ["Historical Strategy Performance (last 90 days):"]
        for stats in sorted(
            self._strategy_stats.values(),
            key=lambda s: s.expectancy,
            reverse=True,
        ):
            lines.append(f"  {stats.summary_text()}")

        # Best and worst strategies
        ranked = sorted(self._strategy_stats.values(), key=lambda s: s.expectancy, reverse=True)
        if ranked:
            lines.append(f"\nBest performing strategy: {ranked[0].name} (expectancy={ranked[0].expectancy:+.2f}%)")
        if len(ranked) > 1:
            lines.append(f"Worst performing strategy: {ranked[-1].name} (expectancy={ranked[-1].expectancy:+.2f}%)")

        return "\n".join(lines)

    def get_asset_context(self, ticker: str) -> str:
        """
        Return a summary of past trades for a specific asset (for deep prompt).

        Returns empty string if no history for this asset.
        """
        if not self._computed:
            self.compute()
        stats = self._asset_stats.get(ticker)
        if stats is None or stats.total_trades == 0:
            return ""
        return stats.summary_text()

    def get_overall_summary(self) -> str:
        """Return a one-paragraph overall system performance summary."""
        if not self._computed:
            self.compute()

        total = sum(s.total_trades for s in self._strategy_stats.values())
        if total == 0:
            return "No trade history available yet."

        wins  = sum(s.winning_trades for s in self._strategy_stats.values())
        net   = sum(s.total_net_pnl_pct for s in self._strategy_stats.values())
        avg   = net / total if total else 0

        return (
            f"Total trades recorded: {total} | "
            f"Overall win rate: {wins/total:.0%} | "
            f"Avg net P/L per trade: {avg:+.2f}%"
        )
