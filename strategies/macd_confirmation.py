"""
MACD Confirmation Strategy.

Uses MACD crossovers and histogram direction as the primary signal,
confirmed by EMA alignment and volume.
"""

from strategies.base import BaseStrategy, Direction, StrategySignal
from indicators.technical import IndicatorSet


class MACDConfirmationStrategy(BaseStrategy):

    @property
    def name(self) -> str:
        return "MACD Confirmation"

    @property
    def description(self) -> str:
        return "MACD crossover above signal line with histogram expansion"

    def evaluate(self, ind: IndicatorSet) -> StrategySignal:
        sig = StrategySignal(strategy_name=self.name)
        met    = []
        missed = []
        score  = 0.0

        if ind.macd_line is None:
            sig.risk_notes = "MACD not available (insufficient data)"
            return sig

        # ── Primary MACD signals ──────────────────────────────────────────────
        if ind.macd_signal:
            score += 30
            met.append("MACD line above signal line (bullish)")
        else:
            missed.append("MACD line below signal line (bearish)")

        if ind.macd_bullish:
            score += 25
            met.append("MACD histogram positive and expanding")
        elif ind.macd_histogram is not None and ind.macd_histogram > 0:
            score += 10
            met.append("MACD histogram positive (not yet expanding)")
        else:
            missed.append("MACD histogram negative")

        if ind.macd_line is not None and ind.macd_line > 0:
            score += 10
            met.append("MACD line in positive territory (above zero)")
        else:
            missed.append("MACD line below zero line")

        # ── Confirmation signals ───────────────────────────────────────────────
        if ind.ema_short_above_ema_medium:
            score += 10
            met.append("EMA alignment confirms MACD direction")
        else:
            missed.append("EMA alignment not confirming")

        if ind.high_volume and ind.macd_bullish:
            score += 10
            met.append("High volume confirms MACD breakout")
        else:
            missed.append("Volume not confirming signal")

        if ind.rsi is not None and 40 < ind.rsi < 70:
            score += 10
            met.append(f"RSI in healthy zone ({ind.rsi:.1f})")
        elif ind.rsi is not None and ind.rsi >= 70:
            score -= 10
            missed.append(f"RSI overbought ({ind.rsi:.1f}) — caution")

        if ind.uptrend:
            score += 5
            met.append("Broader uptrend supports signal")

        # ── Validity ──────────────────────────────────────────────────────────
        if score >= 55 and ind.macd_signal and ind.macd_bullish:
            sig.direction = Direction.LONG
            sig.is_valid_signal = True
        elif ind.macd_signal is False and ind.macd_histogram is not None and ind.macd_histogram < 0:
            sig.direction = Direction.SHORT
        else:
            sig.direction = Direction.FLAT

        sig.score = self._clamp(score)
        sig.conditions_met = met
        sig.conditions_missed = missed
        hist_str = f"{ind.macd_histogram:.4f}" if ind.macd_histogram is not None else "N/A"
        macd_dir = "bullish" if sig.direction == Direction.LONG else "neutral/bearish"
        sig.entry_rationale = (
            f"MACD {macd_dir} — histogram={hist_str}. "
            f"{len(met)} of {len(met)+len(missed)} conditions met."
        )
        sig.risk_notes = (
            "MACD is a lagging indicator — signals can arrive late in a move. "
            "Combine with RSI and volume for higher-quality entries."
        )
        sig.invalidation = "MACD histogram turns negative or MACD crosses back below signal"

        return sig
