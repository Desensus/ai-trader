"""
Market data ingestion module.

Downloads OHLCV (Open/High/Low/Close/Volume) data from Yahoo Finance via
yfinance and caches results to disk to avoid redundant API calls.

Supports stocks, ETFs, and crypto (Yahoo Finance crypto tickers, e.g. BTC-USD).
The cache uses simple JSON files with a TTL so that re-running the pipeline
several times per day doesn't hammer Yahoo Finance.
"""

import json
import os
import time
from datetime import datetime, timezone
from typing import Dict, List, Optional

import pandas as pd
import yfinance as yf

from core.config_loader import get_config
from core.logger import get_logger

log = get_logger(__name__)


class MarketDataFetcher:
    """
    Downloads and caches OHLCV data for a list of tickers.

    Usage::

        fetcher = MarketDataFetcher()
        data = fetcher.fetch_all(["AAPL", "NVDA", "BTC-USD"])
        df_aapl = data["AAPL"]   # pandas DataFrame with OHLCV columns
    """

    def __init__(self) -> None:
        cfg = get_config()
        self._cache_dir = cfg.path("data_cache")
        self._cache_ttl_hours = cfg.cache_ttl_hours
        self._period = cfg.data_period
        self._interval = cfg.data_interval
        os.makedirs(self._cache_dir, exist_ok=True)

    # ── Public interface ───────────────────────────────────────────────────────

    def fetch_all(
        self,
        tickers: List[str],
        force_refresh: bool = False,
    ) -> Dict[str, pd.DataFrame]:
        """
        Download data for every ticker, using cache where valid.

        Args:
            tickers:       List of ticker symbols (e.g. ["AAPL", "BTC-USD"]).
            force_refresh: If True, ignore cached data and re-download.

        Returns:
            Dict mapping ticker → DataFrame.  Tickers that fail to download
            are omitted from the result (logged as warnings).
        """
        result: Dict[str, pd.DataFrame] = {}
        total = len(tickers)

        log.info("Fetching market data for %d tickers (period=%s, interval=%s)",
                 total, self._period, self._interval)

        for i, ticker in enumerate(tickers, 1):
            log.debug("Fetching %s (%d/%d)", ticker, i, total)
            df = self._fetch_one(ticker, force_refresh)
            if df is not None and not df.empty:
                result[ticker] = df
            else:
                log.warning("No data for %s — skipping", ticker)

            # Polite rate-limiting for Yahoo Finance
            if i % 10 == 0:
                time.sleep(1)

        log.info("Successfully fetched data for %d/%d tickers", len(result), total)
        return result

    def fetch_single(
        self,
        ticker: str,
        force_refresh: bool = False,
    ) -> Optional[pd.DataFrame]:
        """
        Fetch data for a single ticker.

        Returns None on any download/parse failure.
        """
        return self._fetch_one(ticker, force_refresh)

    # ── Cache helpers ──────────────────────────────────────────────────────────

    def _cache_path(self, ticker: str) -> str:
        safe_ticker = ticker.replace("/", "_").replace("\\", "_")
        return os.path.join(
            self._cache_dir,
            f"{safe_ticker}_{self._period}_{self._interval}.json",
        )

    def _cache_valid(self, cache_path: str) -> bool:
        """Return True if the cache file exists and is within its TTL."""
        if not os.path.isfile(cache_path):
            return False
        age_hours = (time.time() - os.path.getmtime(cache_path)) / 3600
        return age_hours < self._cache_ttl_hours

    def _load_cache(self, cache_path: str) -> Optional[pd.DataFrame]:
        """Load a cached DataFrame from JSON.  Returns None on any error."""
        try:
            with open(cache_path, "r", encoding="utf-8") as fh:
                records = json.load(fh)
            df = pd.DataFrame(records)
            df["Date"] = pd.to_datetime(df["Date"])
            df = df.set_index("Date")
            return df
        except Exception as exc:
            log.warning("Cache read failed for %s: %s", cache_path, exc)
            return None

    def _save_cache(self, cache_path: str, df: pd.DataFrame) -> None:
        """Persist a DataFrame to JSON cache.  Silently ignores write errors."""
        try:
            df_save = df.copy()
            df_save.index = df_save.index.astype(str)
            df_save = df_save.reset_index()
            df_save.columns = [str(c) for c in df_save.columns]
            with open(cache_path, "w", encoding="utf-8") as fh:
                json.dump(df_save.to_dict(orient="records"), fh)
        except Exception as exc:
            log.warning("Cache write failed: %s", exc)

    # ── Download ───────────────────────────────────────────────────────────────

    def _fetch_one(self, ticker: str, force_refresh: bool) -> Optional[pd.DataFrame]:
        """Download one ticker, using cache when appropriate."""
        cache_path = self._cache_path(ticker)

        if not force_refresh and self._cache_valid(cache_path):
            df = self._load_cache(cache_path)
            if df is not None:
                log.debug("Cache hit for %s (%d bars)", ticker, len(df))
                return df

        # Download from Yahoo Finance
        try:
            raw = yf.download(
                ticker,
                period=self._period,
                interval=self._interval,
                auto_adjust=True,
                progress=False,
            )
        except Exception as exc:
            log.error("yfinance download error for %s: %s", ticker, exc)
            return None

        if raw is None or raw.empty:
            log.warning("yfinance returned empty DataFrame for %s", ticker)
            return None

        df = self._clean(raw, ticker)
        if df is not None and not df.empty:
            self._save_cache(cache_path, df)
            log.debug("Downloaded %d bars for %s", len(df), ticker)

        return df

    def _clean(self, df: pd.DataFrame, ticker: str) -> Optional[pd.DataFrame]:
        """
        Standardise column names, remove NaN rows, and validate the DataFrame.

        After yfinance auto_adjust, columns are: Open, High, Low, Close, Volume.
        Some versions produce MultiIndex columns — flatten them here.
        """
        try:
            # Flatten MultiIndex columns that yfinance sometimes produces
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = [col[0] if col[1] == ticker else "_".join(col).strip()
                              for col in df.columns.values]

            # Normalise column names to Title Case
            df.columns = [str(c).strip().title() for c in df.columns]

            required = {"Open", "High", "Low", "Close", "Volume"}
            missing = required - set(df.columns)
            if missing:
                log.warning("%s: missing columns %s", ticker, missing)
                return None

            df = df[list(required)].copy()
            df.dropna(subset=["Close"], inplace=True)

            # Ensure numeric types
            for col in required:
                df[col] = pd.to_numeric(df[col], errors="coerce")

            df.dropna(inplace=True)
            df.sort_index(inplace=True)
            return df

        except Exception as exc:
            log.error("Data cleaning error for %s: %s", ticker, exc)
            return None

    # ── Utility ────────────────────────────────────────────────────────────────

    def get_latest_price(self, df: pd.DataFrame) -> float:
        """Return the most recent closing price from a DataFrame."""
        return float(df["Close"].iloc[-1])

    def get_price_change_pct(self, df: pd.DataFrame, days: int = 1) -> float:
        """Return percentage price change over the last N bars."""
        if len(df) < days + 1:
            return 0.0
        old = float(df["Close"].iloc[-(days + 1)])
        new = float(df["Close"].iloc[-1])
        if old == 0:
            return 0.0
        return ((new - old) / old) * 100

    def get_fetch_timestamp(self) -> str:
        """Return current UTC timestamp as ISO string."""
        return datetime.now(timezone.utc).isoformat()
