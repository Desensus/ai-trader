"""
Opportunity Scoring Engine.

Combines technical indicator signals and strategy evaluations into a single
composite score (0-100) for each asset.  Applies configurable weights and
optionally boosts scores based on historical strategy performance from the
learning database.

The scorer produces an AssetScore for each asset containing:
  - composite score
  - best-fit strategy
  - direction recommendation
  - per-category sub-scores
  - all strategy signals
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from core.config_loader import get_config
from core.logger import get_logger
from indicators.technical import IndicatorSet
from strategies.base import StrategySignal, Direction

log = get_logger(__name__)


@dataclass
class AssetScore:
    """
    Complete scoring result for a single asset.

    Contains the composite score, best strategy, direction, sub-scores by
    category, and references to all individual strategy signals.
    """

    ticker: str = ""
    composite_score: float = 0.0    # 0-100 final score
    direction: Direction = Direction.FLAT
    best_strategy: str = ""
    best_strategy_score: float = 0.0

    # Sub-scores (0-100 each)
    trend_score: float = 0.0
    momentum_score: float = 0.0
    volatility_score: float = 0.0
    signal_strength_score: float = 0.0
    strategy_alignment_score: float = 0.0

    # History-boosted final score (same as composite if no history)
    adjusted_score: float = 0.0

    # All individual strategy signals (for report generation)
    strategy_signals: List[StrategySignal] = field(default_factory=list)
    valid_signals: List[StrategySignal] = field(default_factory=list)

    # Metadata
    current_price: Optional[float] = None
    has_valid_signal: bool = False
    disqualified: bool = False
    disqualification_reason: str = ""

    def summary_line(self) -> str:
        """One-line string for use in pipeline logs and LLM prompts."""
        return (
            f"{self.ticker:<10} score={self.composite_score:5.1f} "
            f"adj={self.adjusted_score:5.1f} "
            f"dir={self.direction.value:<5} "
            f"strategy='{self.best_strategy}' "
            f"valid={self.has_valid_signal}"
        )


class OpportunityScorer:
    """
    Scores a list of assets given their IndicatorSets and StrategySignals.

    Usage::

        scorer = OpportunityScorer(history_boosts={"EMA Crossover": 0.12})
        scores = scorer.score_all(indicator_map, strategy_map)
        ranked = sorted(scores, key=lambda s: s.adjusted_score, reverse=True)
    """

    def __init__(
        self,
        history_boosts: Optional[Dict[str, float]] = None,
        regime_weight_overrides: Optional[Dict[str, float]] = None,
    ) -> None:
        """
        Args:
            history_boosts:         Dict strategy_name → float bonus (e.g. 0.15).
                                    Sourced from the learning module.
            regime_weight_overrides: Dict sub-score name → weight from the regime
                                    detector.  When provided, replaces the default
                                    weights from config.json for this run.
        """
        cfg = get_config()
        self._history_bonus = cfg.history_weight_bonus
        self._min_bars = cfg.min_data_bars
        self._boosts = history_boosts or {}
        # Regime overrides take precedence over config defaults when supplied
        self._weights = regime_weight_overrides if regime_weight_overrides else cfg.scoring_weights

    def score_all(
        self,
        indicators: Dict[str, IndicatorSet],
        strategy_results: Dict[str, List[StrategySignal]],
    ) -> List[AssetScore]:
        """
        Score all assets and return a sorted list (highest first).

        Args:
            indicators:       Dict ticker → IndicatorSet.
            strategy_results: Dict ticker → list of StrategySignal objects.

        Returns:
            List of AssetScore objects sorted by adjusted_score descending.
        """
        scores: List[AssetScore] = []

        for ticker, ind in indicators.items():
            signals = strategy_results.get(ticker, [])
            asset_score = self._score_asset(ticker, ind, signals)
            scores.append(asset_score)

        scores.sort(key=lambda s: s.adjusted_score, reverse=True)
        log.info("Scored %d assets — top 5: %s",
                 len(scores),
                 [f"{s.ticker}({s.adjusted_score:.1f})" for s in scores[:5]])
        return scores

    def _score_asset(
        self,
        ticker: str,
        ind: IndicatorSet,
        signals: List[StrategySignal],
    ) -> AssetScore:
        """Compute the full score breakdown for a single asset."""
        score = AssetScore(ticker=ticker)
        score.strategy_signals = signals
        score.valid_signals = [s for s in signals if s.is_valid_signal]
        score.has_valid_signal = len(score.valid_signals) > 0
        score.current_price = ind.current_price

        # ── Sub-score: Trend ──────────────────────────────────────────────────
        score.trend_score = self._trend_subscore(ind)

        # ── Sub-score: Momentum ───────────────────────────────────────────────
        score.momentum_score = self._momentum_subscore(ind)

        # ── Sub-score: Volatility ─────────────────────────────────────────────
        score.volatility_score = self._volatility_subscore(ind)

        # ── Sub-score: Signal Strength ────────────────────────────────────────
        score.signal_strength_score = self._signal_strength_subscore(ind)

        # ── Sub-score: Strategy Alignment ─────────────────────────────────────
        score.strategy_alignment_score, best_sig = self._strategy_alignment_subscore(signals)
        if best_sig:
            score.best_strategy = best_sig.strategy_name
            score.best_strategy_score = best_sig.score
            score.direction = best_sig.direction

        # ── Composite score (weighted average of sub-scores) ──────────────────
        w = self._weights
        score.composite_score = (
            w.get("trend",              0.20) * score.trend_score +
            w.get("momentum",           0.20) * score.momentum_score +
            w.get("volatility",         0.15) * score.volatility_score +
            w.get("signal_strength",    0.25) * score.signal_strength_score +
            w.get("strategy_alignment", 0.20) * score.strategy_alignment_score
        )

        # ── History boost ─────────────────────────────────────────────────────
        boost = self._boosts.get(score.best_strategy, 0.0)
        score.adjusted_score = min(100.0, score.composite_score * (1.0 + boost))

        log.debug(
            "%s: trend=%.0f mom=%.0f vol=%.0f sig=%.0f strat=%.0f → "
            "composite=%.1f adjusted=%.1f strategy='%s'",
            ticker,
            score.trend_score, score.momentum_score, score.volatility_score,
            score.signal_strength_score, score.strategy_alignment_score,
            score.composite_score, score.adjusted_score, score.best_strategy,
        )
        return score

    # ── Sub-score implementations ─────────────────────────────────────────────

    def _trend_subscore(self, ind: IndicatorSet) -> float:
        """Convert trend indicators into a 0-100 sub-score."""
        pts = 0
        max_pts = 0

        def check(condition: bool, points: int) -> None:
            nonlocal pts, max_pts
            max_pts += points
            if condition:
                pts += points

        check(ind.uptrend, 25)
        check(ind.ema_medium_above_ema_long, 20)
        check(ind.ema_short_above_ema_medium, 15)
        check(ind.price_above_ema_long, 15)
        check(ind.price_above_sma_long, 15)
        check(ind.golden_cross, 10)

        return (pts / max_pts * 100) if max_pts > 0 else 0.0

    def _momentum_subscore(self, ind: IndicatorSet) -> float:
        pts = 0
        max_pts = 0

        def check(condition: bool, points: int) -> None:
            nonlocal pts, max_pts
            max_pts += points
            if condition:
                pts += points

        check(ind.macd_signal, 25)
        check(ind.macd_bullish, 20)
        check(ind.momentum_signal, 20)
        check(bool(ind.momentum_10 and ind.momentum_10 > 3), 15)
        check(ind.rsi_signal, 10)
        check(bool(ind.rsi and 40 < ind.rsi < 70), 10)

        return (pts / max_pts * 100) if max_pts > 0 else 0.0

    def _volatility_subscore(self, ind: IndicatorSet) -> float:
        """
        Volatility score rewards moderate volatility (tradeable range) and
        penalises extremes.  Normal volatility = 50-70; low/high = lower score.
        """
        if ind.volatility_20d is None:
            return 50.0  # neutral when unknown

        vol = ind.volatility_20d
        if 20 <= vol <= 50:
            return 80.0   # ideal trading volatility
        elif 15 <= vol < 20 or 50 < vol <= 65:
            return 60.0   # slightly outside ideal but acceptable
        elif vol < 15:
            return 40.0   # too quiet — low opportunity
        else:
            return 30.0   # very high volatility — risk elevated

    def _signal_strength_subscore(self, ind: IndicatorSet) -> float:
        """Score based on raw bullish vs bearish signal count."""
        total = ind.raw_bullish_signals + ind.raw_bearish_signals
        if total == 0:
            return 0.0
        bullish_ratio = ind.raw_bullish_signals / total
        # Scale: 0 bullish → 0, all bullish → 100
        return bullish_ratio * 100

    def _strategy_alignment_subscore(
        self,
        signals: List[StrategySignal],
    ) -> tuple[float, Optional[StrategySignal]]:
        """
        Score based on how many strategies agree and the strength of the best signal.

        Returns:
            (subscore 0-100, best StrategySignal or None)
        """
        if not signals:
            return 0.0, None

        bullish = [s for s in signals if s.direction == Direction.LONG]
        valid   = [s for s in signals if s.is_valid_signal]

        if not bullish:
            return 0.0, None

        best = max(bullish, key=lambda s: s.score)
        avg_score = sum(s.score for s in bullish) / len(bullish)

        # Agreement bonus: more strategies agreeing → higher score
        agreement_ratio = len(bullish) / len(signals)
        validity_bonus  = (len(valid) / len(signals)) * 20

        subscore = avg_score * 0.7 + best.score * 0.3 + validity_bonus
        subscore *= (0.7 + agreement_ratio * 0.3)  # scale by agreement

        return min(100.0, subscore), best
