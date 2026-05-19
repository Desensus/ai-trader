"""
RSI Mean Reversion Strategy.

Looks for oversold conditions where RSI is recovering from below 30,
price is near Bollinger Band lower band, and volume suggests accumulation.
Best suited for ranging or mildly trending markets.
"""

from strategies.base import BaseStrategy, Direction, StrategySignal
from indicators.technical import IndicatorSet


class RSIMeanReversionStrategy(BaseStrategy):

    @property
    def name(self) -> str:
        return "RSI Mean Reversion"

    @property
    def description(self) -> str:
        return "Oversold bounce: RSI < 35, near lower BB, recovering price"

    def evaluate(self, ind: IndicatorSet) -> StrategySignal:
        sig = StrategySignal(strategy_name=self.name)
        met    = []
        missed = []
        score  = 0.0

        if ind.rsi is None:
            sig.risk_notes = "RSI not available"
            return sig

        # ── Core mean-reversion conditions ────────────────────────────────────
        if ind.rsi_oversold:
            score += 30
            met.append(f"RSI oversold ({ind.rsi:.1f} < 30)")
        elif ind.rsi is not None and ind.rsi < 40:
            score += 15
            met.append(f"RSI near oversold zone ({ind.rsi:.1f})")
        else:
            missed.append(f"RSI not oversold ({ind.rsi:.1f})")

        if ind.rsi_signal:
            score += 20
            met.append("RSI turning upward from low")
        else:
            missed.append("RSI not yet turning upward")

        if ind.near_bb_lower:
            score += 20
            met.append("Price near lower Bollinger Band (oversold zone)")
        else:
            missed.append("Price not near lower Bollinger Band")

        # ── Supporting conditions ─────────────────────────────────────────────
        if ind.near_support:
            score += 10
            met.append("Price near recent support level")
        else:
            missed.append("Not near support level")

        if ind.high_volume:
            score += 10
            met.append("Above-average volume (accumulation signal)")
        else:
            missed.append("Volume not elevated")

        if ind.price_change_1d is not None and ind.price_change_1d > -2:
            score += 5
            met.append("Price stabilising (small 1-day change)")

        # ── Risk: avoid strong downtrends for mean reversion ──────────────────
        if ind.downtrend:
            score -= 20
            sig.risk_notes = "WARNING: Asset in downtrend — mean reversion risk is high"
        else:
            sig.risk_notes = (
                "Mean reversion strategies carry catch-the-falling-knife risk. "
                "Wait for RSI upturn confirmation before entry."
            )

        # ── Validity ──────────────────────────────────────────────────────────
        min_met = ind.rsi is not None and ind.rsi < 40 and ind.rsi_signal
        if score >= 50 and min_met:
            sig.direction = Direction.LONG
            sig.is_valid_signal = True
        else:
            sig.direction = Direction.FLAT

        sig.score = self._clamp(score)
        sig.conditions_met = met
        sig.conditions_missed = missed
        rsi_str = f"{ind.rsi:.1f}" if ind.rsi is not None else "N/A"
        sig.entry_rationale = (
            f"Asset appears oversold (RSI={rsi_str}) "
            f"with {len(met)} mean-reversion signals active."
        )
        sig.invalidation = "RSI drops below 20 or price breaks below support"

        return sig
