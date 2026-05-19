"""
Configuration loader for the AI Trader Research Engine.

Reads config/config.json and config/watchlists.json, merges any environment
variable overrides (FAST_MODEL, DEEP_MODEL, OLLAMA_URL), validates required
fields, and exposes everything as a singleton Config object.

Environment variable overrides (all optional):
  FAST_MODEL    – overrides models.fast_model
  DEEP_MODEL    – overrides models.deep_model
  OLLAMA_URL    – overrides ollama.base_url
  LOG_LEVEL     – overrides logging level (default INFO)
"""

import json
import os
from pathlib import Path
from typing import Any, Dict

from core.logger import get_logger

log = get_logger(__name__)

# ── Locate project root (the directory containing this package) ───────────────
# core/ lives one level below the project root.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load_json(path: Path) -> Dict[str, Any]:
    """Load a JSON file, returning an empty dict on any error."""
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except FileNotFoundError:
        log.warning("Config file not found: %s — using defaults", path)
        return {}
    except json.JSONDecodeError as exc:
        log.error("Malformed JSON in %s: %s — using defaults", path, exc)
        return {}


class Config:
    """
    Singleton configuration object.

    Access settings with dot-notation helpers or dict-style via .raw.
    The first call to Config() loads from disk; subsequent calls return
    the cached instance.
    """

    _instance: "Config | None" = None

    def __new__(cls) -> "Config":
        if cls._instance is None:
            instance = super().__new__(cls)
            instance._loaded = False
            cls._instance = instance
        return cls._instance

    def __init__(self) -> None:
        if self._loaded:
            return
        self._raw: Dict[str, Any] = {}
        self._watchlists: Dict[str, Any] = {}
        self._load()
        self._loaded = True

    # ── Loading ───────────────────────────────────────────────────────────────

    def _load(self) -> None:
        """Read JSON files and apply environment variable overrides."""
        config_path = _PROJECT_ROOT / "config" / "config.json"
        watchlist_path = _PROJECT_ROOT / "config" / "watchlists.json"

        self._raw = _load_json(config_path)
        self._watchlists = _load_json(watchlist_path)

        # Environment variable overrides
        if os.environ.get("FAST_MODEL"):
            self._raw.setdefault("models", {})["fast_model"] = os.environ["FAST_MODEL"]
            log.info("FAST_MODEL overridden by environment: %s", os.environ["FAST_MODEL"])

        if os.environ.get("DEEP_MODEL"):
            self._raw.setdefault("models", {})["deep_model"] = os.environ["DEEP_MODEL"]
            log.info("DEEP_MODEL overridden by environment: %s", os.environ["DEEP_MODEL"])

        if os.environ.get("OLLAMA_URL"):
            self._raw.setdefault("ollama", {})["base_url"] = os.environ["OLLAMA_URL"]
            log.info("OLLAMA_URL overridden by environment: %s", os.environ["OLLAMA_URL"])

        self._resolve_paths()
        log.info(
            "Config loaded — fast_model=%s  deep_model=%s  ollama=%s",
            self.fast_model,
            self.deep_model,
            self.ollama_base_url,
        )

    def _resolve_paths(self) -> None:
        """Convert relative paths in config to absolute paths under project root."""
        paths = self._raw.get("paths", {})
        for key, value in paths.items():
            if value and not os.path.isabs(value):
                paths[key] = str(_PROJECT_ROOT / value)
        # Ensure directories exist
        for key, path in paths.items():
            if path and not path.endswith(".db"):
                os.makedirs(path, exist_ok=True)

    # ── Convenience accessors ─────────────────────────────────────────────────

    @property
    def raw(self) -> Dict[str, Any]:
        return self._raw

    @property
    def project_root(self) -> Path:
        return _PROJECT_ROOT

    # Models
    @property
    def fast_model(self) -> str:
        return self._raw.get("models", {}).get("fast_model", "llama3:latest")

    @property
    def deep_model(self) -> str:
        return self._raw.get("models", {}).get("deep_model", "llama3:latest")

    # Ollama
    @property
    def ollama_base_url(self) -> str:
        return self._raw.get("ollama", {}).get("base_url", "http://localhost:11434")

    @property
    def ollama_timeout(self) -> int:
        return self._raw.get("ollama", {}).get("timeout_seconds", 180)

    @property
    def ollama_retries(self) -> int:
        return self._raw.get("ollama", {}).get("max_retries", 3)

    @property
    def ollama_retry_delay(self) -> int:
        return self._raw.get("ollama", {}).get("retry_delay_seconds", 5)

    @property
    def fast_temperature(self) -> float:
        return self._raw.get("ollama", {}).get("fast_temperature", 0.3)

    @property
    def deep_temperature(self) -> float:
        return self._raw.get("ollama", {}).get("deep_temperature", 0.1)

    # Pipeline
    @property
    def fast_top_n(self) -> int:
        return self._raw.get("pipeline", {}).get("fast_stage_top_n", 15)

    @property
    def deep_top_n(self) -> int:
        return self._raw.get("pipeline", {}).get("deep_stage_top_n", 5)

    @property
    def min_score(self) -> float:
        return self._raw.get("pipeline", {}).get("min_score_threshold", 35)

    @property
    def data_period(self) -> str:
        return self._raw.get("pipeline", {}).get("data_period", "3mo")

    @property
    def data_interval(self) -> str:
        return self._raw.get("pipeline", {}).get("data_interval", "1d")

    @property
    def cache_ttl_hours(self) -> int:
        return self._raw.get("pipeline", {}).get("cache_ttl_hours", 4)

    # Paths
    def path(self, key: str) -> str:
        return self._raw.get("paths", {}).get(key, "")

    # Indicator parameters
    @property
    def indicators(self) -> Dict[str, Any]:
        return self._raw.get("indicators", {})

    def indicator(self, key: str, default: Any = None) -> Any:
        return self.indicators.get(key, default)

    # Scoring weights
    @property
    def scoring_weights(self) -> Dict[str, float]:
        return self._raw.get("scoring", {}).get(
            "weights",
            {
                "trend": 0.20,
                "momentum": 0.20,
                "volatility": 0.15,
                "signal_strength": 0.25,
                "strategy_alignment": 0.20,
            },
        )

    @property
    def history_weight_bonus(self) -> float:
        return self._raw.get("scoring", {}).get("history_weight_bonus", 0.10)

    @property
    def min_data_bars(self) -> int:
        return self._raw.get("scoring", {}).get("min_data_bars", 30)

    # Watchlists
    def get_active_tickers(self) -> Dict[str, list]:
        """
        Build and return the full set of tickers to scan based on the
        _active_lists entries in watchlists.json.

        Returns:
            Dict with keys 'stocks', 'etfs', 'crypto' each mapping to a list
            of ticker symbols (strings, deduplicated).
        """
        active = self._watchlists.get("_active_lists", {})
        result: Dict[str, list] = {"stocks": [], "etfs": [], "crypto": []}

        for category in ("stocks", "etfs", "crypto"):
            active_sublists = active.get(category, [])
            category_data = self._watchlists.get(category, {})
            seen = set()
            tickers = []
            for sublist_name in active_sublists:
                for ticker in category_data.get(sublist_name, []):
                    if ticker not in seen:
                        seen.add(ticker)
                        tickers.append(ticker)
            result[category] = tickers

        # Custom watchlist
        for sublist_name in active.get("custom", []):
            for ticker in self._watchlists.get("custom", {}).get(sublist_name, []):
                if ticker not in result["stocks"]:
                    result["stocks"].append(ticker)

        total = sum(len(v) for v in result.values())
        log.info(
            "Active watchlist: %d stocks, %d ETFs, %d crypto (%d total)",
            len(result["stocks"]),
            len(result["etfs"]),
            len(result["crypto"]),
            total,
        )
        return result

    def get_log_level(self) -> str:
        return os.environ.get("LOG_LEVEL", "INFO")


def get_config() -> Config:
    """Convenience function — returns the singleton Config instance."""
    return Config()
