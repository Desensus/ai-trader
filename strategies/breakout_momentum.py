"""
Breakout / Momentum Strategy.

Identifies assets breaking out of recent ranges with expanding volume,
strong momentum, and price approaching or exceeding resistance.
"""

from strategies.base import BaseStrategy, Direction, StrategySignal
from indicators.technical import IndicatorSet


class BreakoutMomentumStrategy(BaseStrategy):

    @property
    def name(self) -> str:
        return "Breakout Momentum"

    @property
    def description(self) -> str:
        return "Price breaking resistance on high volume with strong momentum"

    def evaluate(self, ind: IndicatorSet) -> StrategySignal:
        sig = StrategySignal(strategy_name=self.name)
        met    = []
        missed = []
        score  = 0.0

        if ind.current_price is None:
            return sig

        # ── Primary breakout conditions ───────────────────────────────────────
        if ind.near_resistance and ind.high_volume:
            score += 30
            met.append("Price at resistance with high volume (potential breakout)")
        elif ind.near_resistance:
            score += 10
            met.append("Price at resistance (needs volume confirmation)")
            missed.append("Volume not confirming resistance test")
        else:
            missed.append("Price not near resistance")

        # Bollinger Band upper break signals momentum
        if ind.near_bb_upper and ind.high_volume:
            score += 20
            met.append("Breaking upper Bollinger Band on volume")
        elif ind.bb_squeeze:
            score += 15
            met.append("Bollinger Band squeeze — breakout may be imminent")
        else:
            missed.append("No Bollinger Band breakout or squeeze")

        # ── Momentum validation ───────────────────────────────────────────────
        if ind.momentum_10 is not None and ind.momentum_10 > 5:
            score += 15
            met.append(f"Strong 10-period momentum (+{ind.momentum_10:.1f}%)")
        elif ind.momentum_10 is not None and ind.momentum_10 > 0:
            score += 5
            met.append(f"Positive momentum (+{ind.momentum_10:.1f}%)")
        else:
            missed.append("Momentum not positive")

        # ── Volume confirmation ───────────────────────────────────────────────
        if ind.high_volume:
            ratio_str = f"{ind.volume_ratio:.1f}x" if ind.volume_ratio else "high"
            score += 15
            met.append(f"Volume {ratio_str} above average")
        else:
            missed.append(f"Volume below average ({ind.volume_ratio:.2f}x)" if ind.volume_ratio else "Low volume")

        # ── Trend context ─────────────────────────────────────────────────────
        if ind.uptrend:
            score += 10
            met.append("Breakout occurring within uptrend (with-trend)")
        else:
            missed.append("Not in established uptrend")

        if ind.golden_cross:
            score += 5
            met.append("Golden cross recently confirmed")

        # ── Risk: avoid false breakouts in high volatility ────────────────────
        if ind.high_volatility:
            score -= 10
            sig.risk_notes = (
                "High volatility increases risk of false breakouts. "
                "Use tighter stops and smaller position size."
            )
        else:
            sig.risk_notes = (
                "Breakout strategies risk late entries. "
                "Wait for confirmed close above resistance before entry."
            )

        # ── Validity ──────────────────────────────────────────────────────────
        if score >= 55 and ind.high_volume:
            sig.direction = Direction.LONG
            sig.is_valid_signal = True
        else:
            sig.direction = Direction.FLAT

        sig.score = self._clamp(score)
        sig.conditions_met = met
        sig.conditions_missed = missed
        sig.entry_rationale = (
            f"Breakout/momentum setup with {len(met)} confirming signals. "
            f"Momentum={ind.momentum_10:.1f}% | Volume={ind.volume_ratio:.1f}x avg"
            if (ind.momentum_10 is not None and ind.volume_ratio is not None)
            else f"Breakout/momentum setup — {len(met)} signals met."
        )
        sig.invalidation = (
            "Price returns below resistance level, or volume drops off sharply"
        )

        return sig
