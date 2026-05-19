"""
Trend Following Strategy.

Identifies strong, sustained trends and looks for continuation setups.
Requires multiple timeframe confirmation through moving average alignment,
price position, and trend strength score.
"""

from strategies.base import BaseStrategy, Direction, StrategySignal
from indicators.technical import IndicatorSet


class TrendFollowingStrategy(BaseStrategy):

    @property
    def name(self) -> str:
        return "Trend Following"

    @property
    def description(self) -> str:
        return "Strong established trend with moving average stack alignment"

    def evaluate(self, ind: IndicatorSet) -> StrategySignal:
        sig = StrategySignal(strategy_name=self.name)
        met    = []
        missed = []
        score  = 0.0

        if ind.trend_score is None:
            return sig

        # ── Trend strength ────────────────────────────────────────────────────
        if ind.trend_score >= 80:
            score += 35
            met.append(f"Very strong uptrend (trend score={ind.trend_score:.0f}/100)")
        elif ind.trend_score >= 60:
            score += 20
            met.append(f"Solid uptrend (trend score={ind.trend_score:.0f}/100)")
        elif ind.trend_score >= 40:
            score += 5
            met.append(f"Moderate trend (trend score={ind.trend_score:.0f}/100)")
        else:
            missed.append(f"Weak trend (score={ind.trend_score:.0f})")

        # ── Full MA stack alignment (most important for trend-following) ───────
        stack_aligned = (
            ind.ema_short_above_ema_medium and
            ind.ema_medium_above_ema_long and
            ind.price_above_ema_long
        )
        if stack_aligned:
            score += 25
            met.append("Full MA stack aligned (price > EMA-short > EMA-medium > EMA-long)")
        else:
            missed.append("MA stack not fully aligned")

        if ind.price_above_sma_long:
            score += 10
            met.append("Price above SMA-200 (macro uptrend intact)")
        else:
            missed.append("Price below SMA-200")

        # ── Momentum checks ───────────────────────────────────────────────────
        if ind.momentum_10 is not None and ind.momentum_10 > 2:
            score += 10
            met.append(f"Positive 10-period momentum ({ind.momentum_10:+.1f}%)")
        else:
            missed.append("Insufficient momentum")

        if ind.macd_signal:
            score += 10
            met.append("MACD confirming bullish trend")
        else:
            missed.append("MACD not confirming")

        # ── Volatility context ────────────────────────────────────────────────
        if ind.low_volatility:
            score += 5
            met.append("Low volatility — smooth trend (lower risk)")
        elif ind.high_volatility:
            score -= 5
            missed.append("High volatility — trend may be choppy")

        # ── ATR-based trend quality ───────────────────────────────────────────
        if ind.atr_pct is not None and ind.atr_pct < 3:
            score += 5
            met.append(f"Low ATR% ({ind.atr_pct:.1f}%) — controlled trend")

        # ── Validity ──────────────────────────────────────────────────────────
        if score >= 60 and ind.uptrend and stack_aligned:
            sig.direction = Direction.LONG
            sig.is_valid_signal = True
        elif ind.downtrend and ind.trend_score is not None and ind.trend_score < 30:
            sig.direction = Direction.SHORT
        else:
            sig.direction = Direction.FLAT

        sig.score = self._clamp(score)
        sig.conditions_met = met
        sig.conditions_missed = missed
        sig.entry_rationale = (
            f"Trend-following setup. Trend score: {ind.trend_score:.0f}/100. "
            f"{'Fully' if stack_aligned else 'Partially'} aligned MA stack."
        )
        sig.risk_notes = (
            "Trend following works best in momentum markets and poorly in ranges. "
            "Avoid entries after extended moves without a pullback."
        )
        sig.invalidation = (
            "EMA-short crosses below EMA-medium, or trend score drops below 40"
        )

        return sig
