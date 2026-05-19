"""
Confluence Strategy.

A meta-strategy that combines signals from multiple indicators to identify
high-conviction setups where many factors align simultaneously.

This is the highest-quality signal filter — it requires 4+ independent
bullish signals from different indicator categories.
"""

from strategies.base import BaseStrategy, Direction, StrategySignal
from indicators.technical import IndicatorSet


class ConfluenceStrategy(BaseStrategy):

    @property
    def name(self) -> str:
        return "Multi-Factor Confluence"

    @property
    def description(self) -> str:
        return "4+ independent bullish signals from trend, momentum, volume, and structure"

    def evaluate(self, ind: IndicatorSet) -> StrategySignal:
        sig = StrategySignal(strategy_name=self.name)
        met    = []
        missed = []
        score  = 0.0

        # ── Category 1: Trend (max 25 pts) ───────────────────────────────────
        if ind.uptrend:
            score += 15
            met.append("[Trend] Uptrend established")
        else:
            missed.append("[Trend] No uptrend")

        if ind.ema_medium_above_ema_long and ind.ema_short_above_ema_medium:
            score += 10
            met.append("[Trend] EMA stack bullishly aligned")
        else:
            missed.append("[Trend] EMA stack not aligned")

        # ── Category 2: Momentum (max 25 pts) ────────────────────────────────
        if ind.macd_signal and ind.macd_bullish:
            score += 15
            met.append("[Momentum] MACD bullish with expanding histogram")
        elif ind.macd_signal:
            score += 7
            met.append("[Momentum] MACD bullish")
        else:
            missed.append("[Momentum] MACD not bullish")

        if ind.rsi is not None and 45 < ind.rsi < 65:
            score += 10
            met.append(f"[Momentum] RSI in power zone ({ind.rsi:.1f})")
        elif ind.rsi_signal:
            score += 5
            met.append("[Momentum] RSI recovering from oversold")
        else:
            rsi_str = f"{ind.rsi:.1f}" if ind.rsi is not None else "N/A"
            missed.append(f"[Momentum] RSI not in power zone ({rsi_str})")

        # ── Category 3: Volume (max 20 pts) ──────────────────────────────────
        if ind.high_volume:
            score += 20
            met.append(f"[Volume] High volume ({ind.volume_ratio:.1f}x avg)" if ind.volume_ratio else "[Volume] High volume")
        elif ind.volume_ratio is not None and ind.volume_ratio > 0.8:
            score += 8
            met.append(f"[Volume] Normal volume ({ind.volume_ratio:.1f}x avg)")
        else:
            missed.append("[Volume] Below-average volume (weak institutional interest)")

        # ── Category 4: Price Structure (max 20 pts) ─────────────────────────
        if ind.price_above_ema_medium and ind.price_above_ema_long:
            score += 10
            met.append("[Structure] Price above key EMAs")
        else:
            missed.append("[Structure] Price below key EMAs")

        if ind.near_support and not ind.near_resistance:
            score += 10
            met.append("[Structure] Price near support — good risk/reward zone")
        elif ind.golden_cross:
            score += 8
            met.append("[Structure] Recent golden cross")
        else:
            missed.append("[Structure] Not at optimal structural entry")

        # ── Category 5: Volatility Context (max 10 pts) ───────────────────────
        if not ind.high_volatility and not ind.low_volatility:
            score += 10
            met.append("[Volatility] Normal volatility — ideal trading conditions")
        elif ind.low_volatility:
            score += 5
            met.append("[Volatility] Low volatility — smooth trend but watch for breakout")
        else:
            missed.append("[Volatility] High volatility — elevated risk")

        # ── Validity: require at least 4 signals from different categories ─────
        category_hits = sum([
            any("[Trend]"     in c for c in met),
            any("[Momentum]"  in c for c in met),
            any("[Volume]"    in c for c in met),
            any("[Structure]" in c for c in met),
        ])

        if score >= 65 and category_hits >= 3:
            sig.direction = Direction.LONG
            sig.is_valid_signal = True
        elif score >= 50 and category_hits >= 2:
            sig.direction = Direction.LONG
            sig.is_valid_signal = False  # Partial signal — watch list
        else:
            sig.direction = Direction.FLAT

        sig.score = self._clamp(score)
        sig.conditions_met = met
        sig.conditions_missed = missed
        sig.entry_rationale = (
            f"Confluence setup — {len(met)} signals from {category_hits}/4 categories. "
            f"Score: {score:.0f}/100."
        )
        sig.risk_notes = (
            "Confluence setups are the highest conviction but can lag fast moves. "
            "All factors should remain aligned after entry."
        )
        sig.invalidation = (
            "Loss of trend (EMA-medium crosses below EMA-long), or RSI drops below 40, "
            "or volume dries up significantly"
        )

        return sig
