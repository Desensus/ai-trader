"""
Technical indicator calculation engine.

Computes a comprehensive set of indicators for a single asset's OHLCV
DataFrame and returns them as a flat IndicatorSet dataclass.  All heavy
lifting is done with pandas/numpy; the `ta` library is used for RSI, MACD,
ATR, and Bollinger Bands.

Every indicator is calculated defensively — if insufficient data or a
computation error occurs, the field is set to None / False rather than
raising an exception, so the scoring engine can handle partial data.
"""

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from core.config_loader import get_config
from core.logger import get_logger

log = get_logger(__name__)


@dataclass
class IndicatorSet:
    """
    All calculated technical indicators for a single asset.

    Fields with suffix _signal are boolean buy (True) or sell/neutral (False)
    interpretations based on standard thresholds configured in config.json.
    """

    ticker: str = ""

    # ── Price ─────────────────────────────────────────────────────────────────
    current_price: Optional[float] = None
    price_change_1d: Optional[float] = None   # % change
    price_change_5d: Optional[float] = None
    price_change_20d: Optional[float] = None

    # ── RSI ───────────────────────────────────────────────────────────────────
    rsi: Optional[float] = None
    rsi_signal: bool = False      # True = bullish (oversold recovery)
    rsi_overbought: bool = False
    rsi_oversold: bool = False

    # ── MACD ──────────────────────────────────────────────────────────────────
    macd_line: Optional[float] = None
    macd_signal_line: Optional[float] = None
    macd_histogram: Optional[float] = None
    macd_bullish: bool = False    # histogram > 0 and crossing above signal
    macd_signal: bool = False     # overall MACD is bullish

    # ── Moving Averages ───────────────────────────────────────────────────────
    ema_short: Optional[float] = None    # e.g. EMA-9
    ema_medium: Optional[float] = None   # e.g. EMA-21
    ema_long: Optional[float] = None     # e.g. EMA-50
    sma_short: Optional[float] = None   # e.g. SMA-20
    sma_long: Optional[float] = None    # e.g. SMA-200
    price_above_ema_short: bool = False
    price_above_ema_medium: bool = False
    price_above_ema_long: bool = False
    price_above_sma_long: bool = False

    # ── EMA/SMA Crossovers ────────────────────────────────────────────────────
    ema_short_above_ema_medium: bool = False
    ema_medium_above_ema_long: bool = False
    golden_cross: bool = False     # SMA-short crossed above SMA-long recently
    death_cross: bool = False

    # ── ATR / Volatility ──────────────────────────────────────────────────────
    atr: Optional[float] = None
    atr_pct: Optional[float] = None          # ATR as % of price
    volatility_20d: Optional[float] = None   # 20-day close std dev %
    high_volatility: bool = False
    low_volatility: bool = False

    # ── Bollinger Bands ───────────────────────────────────────────────────────
    bb_upper: Optional[float] = None
    bb_middle: Optional[float] = None
    bb_lower: Optional[float] = None
    bb_pct_b: Optional[float] = None         # % position within bands (0-1)
    bb_width: Optional[float] = None         # (upper-lower)/middle
    near_bb_lower: bool = False
    near_bb_upper: bool = False
    bb_squeeze: bool = False

    # ── Momentum ──────────────────────────────────────────────────────────────
    momentum_10: Optional[float] = None  # % change over momentum_period
    momentum_signal: bool = False

    # ── Volume ────────────────────────────────────────────────────────────────
    volume_ratio: Optional[float] = None     # latest / 20d avg
    volume_trend: Optional[float] = None     # slope direction (+/-)
    high_volume: bool = False
    low_volume: bool = False

    # ── Trend Strength ────────────────────────────────────────────────────────
    trend_score: Optional[float] = None      # 0-100 composite trend strength
    uptrend: bool = False
    downtrend: bool = False
    sideways: bool = False

    # ── Support / Resistance ──────────────────────────────────────────────────
    near_support: bool = False
    near_resistance: bool = False
    support_level: Optional[float] = None
    resistance_level: Optional[float] = None

    # ── Composite Score (pre-scoring engine) ──────────────────────────────────
    raw_bullish_signals: int = 0
    raw_bearish_signals: int = 0


class TechnicalAnalyzer:
    """
    Computes an IndicatorSet from a raw OHLCV DataFrame.

    Usage::

        analyzer = TechnicalAnalyzer()
        ind = analyzer.analyze("AAPL", df)
        print(ind.rsi, ind.macd_signal)
    """

    def __init__(self) -> None:
        cfg = get_config()
        ind = cfg.indicators

        self._rsi_period = ind.get("rsi_period", 14)
        self._rsi_ob = ind.get("rsi_overbought", 70)
        self._rsi_os = ind.get("rsi_oversold", 30)
        self._macd_fast = ind.get("macd_fast", 12)
        self._macd_slow = ind.get("macd_slow", 26)
        self._macd_sig = ind.get("macd_signal", 9)
        self._ema_short = ind.get("ema_short", 9)
        self._ema_med = ind.get("ema_medium", 21)
        self._ema_long = ind.get("ema_long", 50)
        self._sma_short = ind.get("sma_short", 20)
        self._sma_long = ind.get("sma_long", 200)
        self._atr_period = ind.get("atr_period", 14)
        self._bb_period = ind.get("bb_period", 20)
        self._bb_std = ind.get("bb_std", 2)
        self._vol_ma = ind.get("volume_ma_period", 20)
        self._mom_period = ind.get("momentum_period", 10)

    # ── Public ─────────────────────────────────────────────────────────────────

    def analyze(self, ticker: str, df: pd.DataFrame) -> IndicatorSet:
        """
        Compute all indicators for a single asset.

        Args:
            ticker: Asset symbol (for logging only).
            df:     Clean OHLCV DataFrame sorted by date ascending.

        Returns:
            Populated IndicatorSet.  Never raises; returns partial data on error.
        """
        ind = IndicatorSet(ticker=ticker)

        if df is None or len(df) < 5:
            log.warning("%s: insufficient data (%d bars)", ticker, len(df) if df is not None else 0)
            return ind

        try:
            close = df["Close"]
            high  = df["High"]
            low   = df["Low"]
            vol   = df["Volume"]

            self._price_indicators(ind, close)
            self._rsi_indicator(ind, close)
            self._macd_indicator(ind, close)
            self._moving_averages(ind, close)
            self._crossovers(ind, df, close)
            self._atr_volatility(ind, high, low, close)
            self._bollinger_bands(ind, close)
            self._momentum(ind, close)
            self._volume(ind, vol)
            self._trend_strength(ind, close)
            self._support_resistance(ind, high, low, close)
            self._count_signals(ind)

        except Exception as exc:
            log.error("Indicator calculation error for %s: %s", ticker, exc, exc_info=True)

        return ind

    # ── Price ──────────────────────────────────────────────────────────────────

    def _price_indicators(self, ind: IndicatorSet, close: pd.Series) -> None:
        ind.current_price = float(close.iloc[-1])

        def pct(n):
            if len(close) > n:
                old = float(close.iloc[-(n + 1)])
                return ((ind.current_price - old) / old * 100) if old else None
            return None

        ind.price_change_1d  = pct(1)
        ind.price_change_5d  = pct(5)
        ind.price_change_20d = pct(20)

    # ── RSI ────────────────────────────────────────────────────────────────────

    def _rsi_indicator(self, ind: IndicatorSet, close: pd.Series) -> None:
        if len(close) < self._rsi_period + 1:
            return
        delta = close.diff()
        gain = delta.where(delta > 0, 0.0).rolling(self._rsi_period).mean()
        loss = (-delta.where(delta < 0, 0.0)).rolling(self._rsi_period).mean()
        rs = gain / loss.replace(0, np.nan)
        rsi = 100 - (100 / (1 + rs))
        val = float(rsi.iloc[-1]) if not np.isnan(rsi.iloc[-1]) else None
        ind.rsi = val
        if val is not None:
            ind.rsi_overbought = val >= self._rsi_ob
            ind.rsi_oversold   = val <= self._rsi_os
            # Bullish signal: oversold AND turning up
            ind.rsi_signal = (
                val <= self._rsi_os + 5 and
                len(rsi.dropna()) >= 2 and
                float(rsi.dropna().iloc[-1]) > float(rsi.dropna().iloc[-2])
            )

    # ── MACD ───────────────────────────────────────────────────────────────────

    def _macd_indicator(self, ind: IndicatorSet, close: pd.Series) -> None:
        if len(close) < self._macd_slow + self._macd_sig:
            return
        ema_fast = close.ewm(span=self._macd_fast, adjust=False).mean()
        ema_slow = close.ewm(span=self._macd_slow, adjust=False).mean()
        macd = ema_fast - ema_slow
        signal = macd.ewm(span=self._macd_sig, adjust=False).mean()
        hist = macd - signal

        ind.macd_line        = float(macd.iloc[-1])
        ind.macd_signal_line = float(signal.iloc[-1])
        ind.macd_histogram   = float(hist.iloc[-1])

        # Bullish: histogram > 0 and increasing
        ind.macd_bullish = (
            ind.macd_histogram > 0 and
            len(hist) >= 2 and
            ind.macd_histogram > float(hist.iloc[-2])
        )
        # Overall signal: MACD above signal line
        ind.macd_signal = ind.macd_line > ind.macd_signal_line

    # ── Moving Averages ────────────────────────────────────────────────────────

    def _moving_averages(self, ind: IndicatorSet, close: pd.Series) -> None:
        price = ind.current_price

        def ema(span):
            if len(close) >= span:
                val = float(close.ewm(span=span, adjust=False).mean().iloc[-1])
                return val if not np.isnan(val) else None
            return None

        def sma(window):
            if len(close) >= window:
                val = float(close.rolling(window).mean().iloc[-1])
                return val if not np.isnan(val) else None
            return None

        ind.ema_short  = ema(self._ema_short)
        ind.ema_medium = ema(self._ema_med)
        ind.ema_long   = ema(self._ema_long)
        ind.sma_short  = sma(self._sma_short)
        ind.sma_long   = sma(self._sma_long)

        if price:
            ind.price_above_ema_short  = ind.ema_short  is not None and price > ind.ema_short
            ind.price_above_ema_medium = ind.ema_medium is not None and price > ind.ema_medium
            ind.price_above_ema_long   = ind.ema_long   is not None and price > ind.ema_long
            ind.price_above_sma_long   = ind.sma_long   is not None and price > ind.sma_long

    # ── Crossovers ─────────────────────────────────────────────────────────────

    def _crossovers(self, ind: IndicatorSet, df: pd.DataFrame, close: pd.Series) -> None:
        ind.ema_short_above_ema_medium = (
            ind.ema_short is not None and
            ind.ema_medium is not None and
            ind.ema_short > ind.ema_medium
        )
        ind.ema_medium_above_ema_long = (
            ind.ema_medium is not None and
            ind.ema_long   is not None and
            ind.ema_medium > ind.ema_long
        )

        # Golden/death cross: SMA-50 vs SMA-200 crossover within last 10 bars
        if len(close) >= self._sma_long + 10:
            sma50  = close.rolling(50).mean()
            sma200 = close.rolling(self._sma_long).mean()
            diff = sma50 - sma200
            recent = diff.dropna().iloc[-10:]
            if len(recent) >= 2:
                ind.golden_cross = (
                    float(recent.iloc[-1]) > 0 and float(recent.iloc[0]) <= 0
                )
                ind.death_cross = (
                    float(recent.iloc[-1]) < 0 and float(recent.iloc[0]) >= 0
                )

    # ── ATR / Volatility ───────────────────────────────────────────────────────

    def _atr_volatility(
        self,
        ind: IndicatorSet,
        high: pd.Series,
        low: pd.Series,
        close: pd.Series,
    ) -> None:
        if len(close) < self._atr_period + 1:
            return

        prev_close = close.shift(1)
        tr = pd.concat(
            [
                high - low,
                (high - prev_close).abs(),
                (low  - prev_close).abs(),
            ],
            axis=1,
        ).max(axis=1)
        atr = tr.rolling(self._atr_period).mean().iloc[-1]

        if not np.isnan(atr) and ind.current_price:
            ind.atr = float(atr)
            ind.atr_pct = float(atr / ind.current_price * 100)

        # 20-day return volatility (annualised)
        returns = close.pct_change().dropna()
        if len(returns) >= 20:
            vol = float(returns.iloc[-20:].std() * (252 ** 0.5) * 100)
            ind.volatility_20d = vol
            ind.high_volatility = vol > 60
            ind.low_volatility  = vol < 15

    # ── Bollinger Bands ────────────────────────────────────────────────────────

    def _bollinger_bands(self, ind: IndicatorSet, close: pd.Series) -> None:
        if len(close) < self._bb_period:
            return
        sma = close.rolling(self._bb_period).mean()
        std = close.rolling(self._bb_period).std()
        upper = sma + self._bb_std * std
        lower = sma - self._bb_std * std

        price = ind.current_price
        if price is None:
            return

        ind.bb_upper  = float(upper.iloc[-1])
        ind.bb_middle = float(sma.iloc[-1])
        ind.bb_lower  = float(lower.iloc[-1])

        band_width = ind.bb_upper - ind.bb_lower
        if band_width > 0:
            ind.bb_pct_b = float((price - ind.bb_lower) / band_width)
        if ind.bb_middle and ind.bb_middle > 0:
            ind.bb_width = float(band_width / ind.bb_middle)

        ind.near_bb_lower  = ind.bb_pct_b is not None and ind.bb_pct_b < 0.1
        ind.near_bb_upper  = ind.bb_pct_b is not None and ind.bb_pct_b > 0.9

        # Squeeze: bands narrower than their 50-bar average
        if len(close) >= self._bb_period + 50:
            hist_width = (
                (upper - lower) / sma
            ).rolling(50).mean().iloc[-1]
            ind.bb_squeeze = ind.bb_width is not None and ind.bb_width < float(hist_width) * 0.75

    # ── Momentum ───────────────────────────────────────────────────────────────

    def _momentum(self, ind: IndicatorSet, close: pd.Series) -> None:
        if len(close) > self._mom_period:
            old = float(close.iloc[-(self._mom_period + 1)])
            if old:
                mom = ((ind.current_price - old) / old) * 100
                ind.momentum_10 = float(mom)
                ind.momentum_signal = mom > 0

    # ── Volume ─────────────────────────────────────────────────────────────────

    def _volume(self, ind: IndicatorSet, vol: pd.Series) -> None:
        if len(vol) < self._vol_ma:
            return
        avg_vol = float(vol.rolling(self._vol_ma).mean().iloc[-1])
        latest_vol = float(vol.iloc[-1])
        if avg_vol > 0:
            ind.volume_ratio = float(latest_vol / avg_vol)
            ind.high_volume  = ind.volume_ratio > 1.5
            ind.low_volume   = ind.volume_ratio < 0.5

        # Simple volume trend: slope of last 10 bars
        if len(vol) >= 10:
            v10 = vol.iloc[-10:].values.astype(float)
            x   = np.arange(len(v10))
            if np.std(v10) > 0:
                ind.volume_trend = float(np.polyfit(x, v10, 1)[0])

    # ── Trend Strength ─────────────────────────────────────────────────────────

    def _trend_strength(self, ind: IndicatorSet, close: pd.Series) -> None:
        """
        Compute a 0-100 trend score from aligned moving averages, price
        position, and recent momentum.
        """
        score = 0
        signals = 0

        bullish_checks = [
            ind.price_above_ema_short,
            ind.price_above_ema_medium,
            ind.price_above_ema_long,
            ind.price_above_sma_long,
            ind.ema_short_above_ema_medium,
            ind.ema_medium_above_ema_long,
        ]
        for chk in bullish_checks:
            if chk:
                score += 1
            signals += 1

        if signals > 0:
            ratio = score / signals
            ind.trend_score = ratio * 100
            ind.uptrend   = ratio >= 0.67
            ind.downtrend = ratio <= 0.33
            ind.sideways  = not ind.uptrend and not ind.downtrend

    # ── Support / Resistance ───────────────────────────────────────────────────

    def _support_resistance(
        self,
        ind: IndicatorSet,
        high: pd.Series,
        low: pd.Series,
        close: pd.Series,
    ) -> None:
        """
        Simple pivot-point based support/resistance using last 20 bars.
        """
        if len(close) < 20:
            return

        recent_high = float(high.iloc[-20:].max())
        recent_low  = float(low.iloc[-20:].min())
        price       = ind.current_price

        ind.support_level    = recent_low
        ind.resistance_level = recent_high

        rng = recent_high - recent_low
        if rng > 0 and price is not None:
            pct_from_low  = (price - recent_low)  / rng
            pct_from_high = (recent_high - price)  / rng
            ind.near_support    = pct_from_low  < 0.15
            ind.near_resistance = pct_from_high < 0.15

    # ── Signal Counter ─────────────────────────────────────────────────────────

    def _count_signals(self, ind: IndicatorSet) -> None:
        """Tally raw bullish/bearish signals for quick scoring."""
        bullish = [
            ind.rsi_signal,
            ind.macd_signal,
            ind.macd_bullish,
            ind.price_above_ema_short,
            ind.price_above_ema_medium,
            ind.price_above_ema_long,
            ind.price_above_sma_long,
            ind.ema_short_above_ema_medium,
            ind.ema_medium_above_ema_long,
            ind.golden_cross,
            ind.momentum_signal,
            ind.high_volume,
            ind.near_support,
            ind.near_bb_lower,
            ind.uptrend,
        ]
        bearish = [
            ind.rsi_overbought,
            not ind.macd_signal,
            ind.death_cross,
            not ind.price_above_ema_medium,
            ind.near_resistance,
            ind.near_bb_upper,
            ind.downtrend,
        ]
        ind.raw_bullish_signals = sum(1 for b in bullish if b)
        ind.raw_bearish_signals = sum(1 for b in bearish if b)
