"""
EMA Crossover Strategy.

Looks for bullish alignment of EMAs:
  - EMA-short above EMA-medium above EMA-long
  - Price above all EMAs
  - Recent crossover (EMA-short crossing above EMA-medium) preferred
"""

from strategies.base import BaseStrategy, Direction, StrategySignal
from indicators.technical import IndicatorSet


class EMACrossoverStrategy(BaseStrategy):

    @property
    def name(self) -> str:
        return "EMA Crossover"

    @property
    def description(self) -> str:
        return "Bullish EMA alignment: short > medium > long, price above all EMAs"

    def evaluate(self, ind: IndicatorSet) -> StrategySignal:
        sig = StrategySignal(strategy_name=self.name)
        met   = []
        missed = []
        score = 0.0

        # ── Required conditions ───────────────────────────────────────────────
        if ind.ema_short is None or ind.ema_medium is None or ind.ema_long is None:
            sig.risk_notes = "Insufficient data for EMA calculation"
            return sig

        # Core alignment checks
        if ind.ema_short_above_ema_medium:
            score += 25
            met.append("EMA-short above EMA-medium")
        else:
            missed.append("EMA-short below EMA-medium")

        if ind.ema_medium_above_ema_long:
            score += 25
            met.append("EMA-medium above EMA-long")
        else:
            missed.append("EMA-medium below EMA-long")

        if ind.price_above_ema_short:
            score += 15
            met.append("Price above EMA-short")
        else:
            missed.append("Price below EMA-short")

        if ind.price_above_ema_medium:
            score += 15
            met.append("Price above EMA-medium")
        else:
            missed.append("Price below EMA-medium")

        # ── Bonus conditions ──────────────────────────────────────────────────
        if ind.price_above_ema_long:
            score += 10
            met.append("Price above EMA-long")

        if ind.price_above_sma_long:
            score += 5
            met.append("Price above SMA-200 (long-term uptrend)")

        if ind.macd_signal:
            score += 5
            met.append("MACD confirms bullish momentum")

        # ── Direction and validity ────────────────────────────────────────────
        min_conditions_met = (
            ind.ema_short_above_ema_medium and
            ind.ema_medium_above_ema_long and
            ind.price_above_ema_short
        )

        if score >= 60 and min_conditions_met:
            sig.direction = Direction.LONG
            sig.is_valid_signal = True
        elif score < 25 and not ind.ema_short_above_ema_medium and not ind.ema_medium_above_ema_long:
            sig.direction = Direction.SHORT
        else:
            sig.direction = Direction.FLAT

        sig.score = self._clamp(score)
        sig.conditions_met = met
        sig.conditions_missed = missed

        sig.entry_rationale = (
            f"EMAs are {'bullishly' if sig.direction == Direction.LONG else 'bearishly'} aligned. "
            f"{len(met)} of {len(met)+len(missed)} conditions met."
        )
        sig.risk_notes = (
            "Watch for EMA re-crossover to the downside. "
            "High volatility can produce false crossovers."
        )
        sig.invalidation = "EMA-short crosses back below EMA-medium"

        return sig
