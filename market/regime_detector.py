"""
Market Regime Detector.

Analyses cross-asset indicator data to classify the current macro market
environment into one of five regime types.  The detected regime adjusts
scoring weights and provides narrative context for LLM prompts.

Regime types:
  TRENDING_BULL   — majority of assets in confirmed uptrends, strong breadth
  TRENDING_BEAR   — majority of assets in downtrends, negative breadth
  RANGING         — mixed signals, no clear directional consensus
  HIGH_VOLATILITY — elevated volatility across the universe
  LOW_VOLATILITY  — compressed volatility (potential breakout environment)

Classification uses a voting system across breadth metrics:
  - Uptrend percentage (strongest signal)
  - MACD bullish consensus
  - Median RSI
  - Volatility distribution (overrides directional classification if extreme)
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from core.logger import get_logger
from indicators.technical import IndicatorSet

log = get_logger(__name__)

TRENDING_BULL   = "TRENDING_BULL"
TRENDING_BEAR   = "TRENDING_BEAR"
RANGING         = "RANGING"
HIGH_VOLATILITY = "HIGH_VOLATILITY"
LOW_VOLATILITY  = "LOW_VOLATILITY"

# Regime-specific scoring weight overrides.  Each set must sum to 1.0.
_REGIME_WEIGHTS: Dict[str, Dict[str, float]] = {
    TRENDING_BULL: {
        "trend":              0.25,   # trend alignment more valuable in bull
        "momentum":           0.25,   # momentum confirmation adds clear edge
        "volatility":         0.10,   # less concern about vol quality in uptrend
        "signal_strength":    0.20,
        "strategy_alignment": 0.20,
    },
    TRENDING_BEAR: {
        # Long-only system — bear regime keeps default weights but the regime
        # flag is surfaced in prompts so the LLM applies higher selectivity
        "trend":              0.20,
        "momentum":           0.20,
        "volatility":         0.15,
        "signal_strength":    0.25,
        "strategy_alignment": 0.20,
    },
    RANGING: {
        "trend":              0.15,   # trend unreliable in ranging markets
        "momentum":           0.15,   # momentum signals noisier
        "volatility":         0.15,
        "signal_strength":    0.30,   # raw signal consensus more discriminating
        "strategy_alignment": 0.25,   # multi-strategy agreement matters more
    },
    HIGH_VOLATILITY: {
        "trend":              0.20,
        "momentum":           0.15,   # momentum less reliable under high vol
        "volatility":         0.25,   # volatility quality is key differentiator
        "signal_strength":    0.25,
        "strategy_alignment": 0.15,
    },
    LOW_VOLATILITY: {
        "trend":              0.15,
        "momentum":           0.15,
        "volatility":         0.10,   # low vol is expected, less informative
        "signal_strength":    0.30,   # strong signal consensus needed for breakout
        "strategy_alignment": 0.30,   # multi-strategy confirmation critical
    },
}


@dataclass
class MarketRegime:
    """Classification result for the current market environment."""

    regime_type: str = RANGING
    confidence: float = 0.0      # 0.0–1.0

    # Cross-asset breadth percentages (0–100)
    uptrend_pct: float = 0.0
    above_sma200_pct: float = 0.0
    macd_bull_pct: float = 0.0
    high_vol_pct: float = 0.0

    # Distribution stats across the universe
    median_rsi: Optional[float] = None
    median_volatility: Optional[float] = None
    median_trend_score: Optional[float] = None

    assets_analysed: int = 0
    description: str = ""

    # Weight overrides populated from _REGIME_WEIGHTS[regime_type]
    weight_overrides: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Serialise for inclusion in JSON instruction files and run summaries."""
        return {
            "regime_type":        self.regime_type,
            "confidence":         round(self.confidence, 2),
            "uptrend_pct":        round(self.uptrend_pct, 1),
            "above_sma200_pct":   round(self.above_sma200_pct, 1),
            "macd_bull_pct":      round(self.macd_bull_pct, 1),
            "high_vol_pct":       round(self.high_vol_pct, 1),
            "median_rsi":         round(self.median_rsi, 1) if self.median_rsi is not None else None,
            "median_volatility":  round(self.median_volatility, 1) if self.median_volatility is not None else None,
            "median_trend_score": round(self.median_trend_score, 1) if self.median_trend_score is not None else None,
            "assets_analysed":    self.assets_analysed,
            "description":        self.description,
        }

    def context_text(self) -> str:
        """Formatted text block for injection into LLM prompts."""
        lines = [
            f"Market Regime: {self.regime_type} (confidence: {self.confidence:.0%})",
            f"  Breadth: {self.uptrend_pct:.0f}% uptrend | "
            f"{self.above_sma200_pct:.0f}% above SMA-200 | "
            f"{self.macd_bull_pct:.0f}% MACD bullish",
        ]
        if self.median_rsi is not None:
            trend_s = f"{self.median_trend_score:.0f}/100" if self.median_trend_score is not None else "N/A"
            vol_s   = f"{self.median_volatility:.0f}%" if self.median_volatility is not None else "N/A"
            lines.append(
                f"  Median RSI: {self.median_rsi:.1f} | "
                f"Median Trend Score: {trend_s} | "
                f"Median Volatility: {vol_s} ann."
            )
        if self.high_vol_pct > 10:
            lines.append(f"  {self.high_vol_pct:.0f}% of assets flagged as high volatility")
        lines.append(f"  {self.description}")
        return "\n".join(lines)


class RegimeDetector:
    """
    Classifies the current market environment from cross-asset indicator sets.

    Usage::

        detector = RegimeDetector()
        regime = detector.detect(indicators)   # Dict[ticker, IndicatorSet]
        print(regime.regime_type, regime.confidence)
        scorer = OpportunityScorer(regime_weight_overrides=regime.weight_overrides)
    """

    MIN_ASSETS = 3  # minimum assets needed for a meaningful classification

    def detect(self, indicators: Dict[str, IndicatorSet]) -> MarketRegime:
        """
        Classify the market regime from the full universe of indicator sets.

        Args:
            indicators: Dict mapping ticker → IndicatorSet from Step 5 of pipeline.

        Returns:
            MarketRegime with classification, breadth stats, weight overrides,
            and a narrative description.
        """
        regime = MarketRegime()
        inds = [v for v in indicators.values() if v is not None]
        regime.assets_analysed = len(inds)

        if len(inds) < self.MIN_ASSETS:
            regime.regime_type = RANGING
            regime.confidence = 0.3
            regime.description = (
                f"Insufficient data ({len(inds)} assets — need {self.MIN_ASSETS}) "
                "for reliable classification; defaulting to RANGING."
            )
            regime.weight_overrides = _REGIME_WEIGHTS[RANGING].copy()
            log.warning(
                "RegimeDetector: only %d assets, need %d — using default RANGING",
                len(inds), self.MIN_ASSETS,
            )
            return regime

        n = len(inds)

        # ── Breadth metrics ────────────────────────────────────────────────────
        regime.uptrend_pct      = sum(1 for i in inds if i.uptrend) / n * 100
        regime.above_sma200_pct = sum(1 for i in inds if i.price_above_sma_long) / n * 100
        regime.macd_bull_pct    = sum(1 for i in inds if i.macd_signal) / n * 100
        regime.high_vol_pct     = sum(1 for i in inds if i.high_volatility) / n * 100

        # ── Distribution stats ─────────────────────────────────────────────────
        rsi_vals   = [i.rsi           for i in inds if i.rsi           is not None]
        vol_vals   = [i.volatility_20d for i in inds if i.volatility_20d is not None]
        trend_vals = [i.trend_score   for i in inds if i.trend_score   is not None]

        regime.median_rsi         = _median(rsi_vals)
        regime.median_volatility  = _median(vol_vals)
        regime.median_trend_score = _median(trend_vals)

        # ── Classify and attach description + weights ──────────────────────────
        regime.regime_type, regime.confidence = self._classify(regime)
        regime.weight_overrides = _REGIME_WEIGHTS[regime.regime_type].copy()
        regime.description = _describe(regime)

        log.info(
            "Market regime: %s (confidence=%.0f%%) | "
            "uptrend=%.0f%% | macd_bull=%.0f%% | high_vol=%.0f%% | "
            "median_rsi=%.1f | median_vol=%.0f%%",
            regime.regime_type, regime.confidence * 100,
            regime.uptrend_pct, regime.macd_bull_pct, regime.high_vol_pct,
            regime.median_rsi or 0, regime.median_volatility or 0,
        )
        return regime

    def _classify(self, r: MarketRegime) -> Tuple[str, float]:
        """
        Score-based regime classification.

        Volatility regime is checked first — extreme vol overrides directional
        signals.  Otherwise, bull/bear is determined by breadth + MACD + RSI.
        """
        median_vol = r.median_volatility or 25.0

        # ── Volatility check ───────────────────────────────────────────────────
        vol_score = 0.0
        if median_vol > 50:         vol_score += 1.5
        elif median_vol > 40:       vol_score += 1.0
        if r.high_vol_pct > 40:     vol_score += 1.5
        elif r.high_vol_pct > 25:   vol_score += 0.5

        if vol_score >= 2.0:
            return HIGH_VOLATILITY, round(min(1.0, vol_score / 3.0), 2)

        if median_vol < 12 and r.high_vol_pct < 10:
            conf = min(1.0, max(0.4, (12 - median_vol) / 12))
            return LOW_VOLATILITY, round(conf, 2)

        # ── Directional breadth vote ───────────────────────────────────────────
        bull = 0.0
        bear = 0.0

        # Uptrend breadth (highest weight)
        if r.uptrend_pct > 65:    bull += 2.0
        elif r.uptrend_pct > 55:  bull += 1.5
        elif r.uptrend_pct > 45:  bull += 0.5
        elif r.uptrend_pct < 30:  bear += 2.0
        elif r.uptrend_pct < 40:  bear += 1.5
        elif r.uptrend_pct < 48:  bear += 0.5

        # MACD consensus
        if r.macd_bull_pct > 60:   bull += 1.5
        elif r.macd_bull_pct > 50: bull += 0.75
        elif r.macd_bull_pct < 35: bear += 1.5
        elif r.macd_bull_pct < 45: bear += 0.75

        # RSI median
        if r.median_rsi:
            if r.median_rsi > 57:    bull += 1.0
            elif r.median_rsi > 53:  bull += 0.5
            elif r.median_rsi < 43:  bear += 1.0
            elif r.median_rsi < 47:  bear += 0.5

        max_score = 4.5
        if bull >= 2.5:
            return TRENDING_BULL, round(min(1.0, bull / max_score), 2)
        if bear >= 2.5:
            return TRENDING_BEAR, round(min(1.0, bear / max_score), 2)

        ranging_conf = max(0.4, 1.0 - max(bull, bear) / max_score)
        return RANGING, round(ranging_conf, 2)


# ── Description generation ─────────────────────────────────────────────────────

def _describe(r: MarketRegime) -> str:
    """Generate a one-sentence regime description for logs and LLM context."""
    if r.regime_type == TRENDING_BULL:
        return (
            f"Strong bullish breadth with {r.uptrend_pct:.0f}% of assets in uptrend. "
            "Trend-following and momentum strategies favoured; weights shifted accordingly."
        )
    if r.regime_type == TRENDING_BEAR:
        return (
            f"Bearish breadth — only {r.uptrend_pct:.0f}% of assets in uptrend. "
            "Long-only strategies face headwinds. Require higher signal quality and be selective."
        )
    if r.regime_type == RANGING:
        return (
            f"Mixed breadth ({r.uptrend_pct:.0f}% uptrend), no clear directional consensus. "
            "Mean-reversion and multi-factor confluence strategies favoured over trend-following."
        )
    if r.regime_type == HIGH_VOLATILITY:
        vol_s = f"{r.median_volatility:.0f}%" if r.median_volatility is not None else "elevated"
        return (
            f"Elevated volatility across {r.high_vol_pct:.0f}% of universe (median: {vol_s} ann.). "
            "Volatility quality scoring weighted higher; expect wider spreads."
        )
    if r.regime_type == LOW_VOLATILITY:
        vol_s = f"{r.median_volatility:.0f}%" if r.median_volatility is not None else "compressed"
        return (
            f"Compressed volatility (median: {vol_s} ann.). "
            "Potential breakout environment — multi-factor confluence and BB squeeze setups take priority."
        )
    return ""


def _median(values: List[float]) -> Optional[float]:
    """Compute median of a list, returning None if the list is empty."""
    if not values:
        return None
    s = sorted(values)
    mid = len(s) // 2
    return (s[mid - 1] + s[mid]) / 2 if len(s) % 2 == 0 else s[mid]
