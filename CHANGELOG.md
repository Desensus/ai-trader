# Changelog

All notable changes to the AI Trader Research Engine are recorded here.

Format: version number, date, summary of changes, rationale where non-obvious.

---

## v0.2.0 — 2026-05-19

**Market regime detection and confidence calibration operational.**

### Market regime detection (`market/`)

- New module `market/regime_detector.py` — `RegimeDetector.detect()` runs after
  Step 5 (indicators) and before Step 7 (scoring) in the pipeline. Classifies
  the current macro environment into one of five regimes:
  `TRENDING_BULL`, `TRENDING_BEAR`, `RANGING`, `HIGH_VOLATILITY`, `LOW_VOLATILITY`.

- Classification uses a weighted vote across cross-asset breadth metrics:
  - Uptrend percentage (highest weight) — EMA stack + price position
  - MACD bullish consensus across the universe
  - Median RSI
  - Volatility distribution (overrides directional classification if extreme)

- `MarketRegime` dataclass holds: regime type, classification confidence (0-1),
  all six breadth percentages, median RSI/volatility/trend-score, and a
  `weight_overrides` dict that the scorer uses in place of the static config weights.

- Regime-specific weight overrides: each regime shifts sub-score weights to favour
  the strategies most likely to succeed in that environment:
  - TRENDING_BULL: trend 25% / momentum 25% / volatility 10%
  - RANGING: signal_strength 30% / strategy_alignment 25%
  - HIGH_VOLATILITY: volatility quality 25% / momentum 15%
  - LOW_VOLATILITY: signal_strength 30% / strategy_alignment 30%
  - TRENDING_BEAR: keeps default weights; surfaces risk via LLM prompt context

- Regime context (type, confidence, breadth stats, description) is injected into
  both Stage 1 and Stage 2 LLM prompts so the models reason about it explicitly.

- Regime dict embedded in every JSON instruction file (v2 schema) and in the
  run summary JSON under `market_regime`.

- Regime table and active weight overrides included in markdown research reports.

### Confidence calibration (`learning/confidence_calibrator.py`)

- New module `learning/confidence_calibrator.py` — `ConfidenceCalibrator` tracks
  whether the LLM's stated confidence scores correlate with actual trade outcomes.

- Algorithm: bins historical trades into five confidence buckets (0-20, 20-40,
  40-60, 60-80, 80-100). Computes actual win rate per bucket. If mean absolute
  calibration error exceeds 15%, applies a blended adjustment:
  `calibrated = empirical_win_rate × weight + raw × (1 − weight)` where
  `weight` scales from 0 → 1 over 0 → 20 samples in the bucket.

- Recommends a revised APPROVE threshold: the lowest confidence bucket where
  actual win rate exceeds 50%.

- Requires ≥ 10 historical trades with `recommendation_confidence` recorded.
  With fewer than 10, calibration is disabled and raw scores pass through.

- `calibrated_confidence` and `calibration_applied` are now fields in
  `DeepAnalysisResult` and in all JSON instruction files (v2 schema).

### Updated schema: `TradeOutcome` model

- Added `recommendation_confidence` (nullable float) to the `TradeOutcome`
  SQLite model. A schema migration (`ALTER TABLE ADD COLUMN`) runs automatically
  on startup if the column is absent — no manual migration needed.

- The Pi feedback schema is updated: include `recommendation_confidence` (copy
  from the instruction file) in outcome JSON files to feed the calibration loop.

### Schema v2 instruction files

- All JSON instruction files now carry `"schema_version": "v2"`.
- New top-level fields: `calibrated_confidence`, `calibration_applied`, `market_regime`.
- The `confidence_score` field is preserved unchanged; the Pi can use either the
  raw or calibrated value depending on its own preference.

### Pipeline changes

- `OpportunityScorer` now accepts `regime_weight_overrides` — when provided,
  replaces the static `config.json` weights for that run.
- `FastAnalyzer.analyze()` accepts `regime_context` (string) and passes it to the
  Stage 1 prompt builder.
- `DeepAnalyzer.analyze_candidates()` accepts both `regime_context` and `calibrator`.
- `ReportWriter.write_all()` accepts `market_regime` and `calibration_result`;
  includes them in the markdown report and run summary JSON.
- `config.json` has two new sections: `regime_detection` (thresholds) and
  `confidence_calibration` (sample requirements and error threshold).

### Validation

- End-to-end dry-run tested: `--dry-run --tickers AAPL,NVDA,MSFT`. Zero errors.
- Regime correctly classified as `TRENDING_BULL` (confidence=100%) with 3/3 assets
  in uptrend, median RSI=58.5, median volatility=29%.
- Weight overrides applied: trend=25%, momentum=25%, confirming scorer used
  regime weights (not config defaults).
- JSON instruction files contain `schema_version: "v2"` with `market_regime`
  embedded and `calibrated_confidence` present.
- Schema migration ran cleanly on existing `outcomes.db`.
- Calibration correctly reported inactive (0 qualifying trades, need 10).

---

## v0.1.0 — 2026-05-19

**Initial build. Full end-to-end pipeline operational.**

### System architecture established

- Defined the two-machine architecture: Ubuntu research server + Raspberry Pi
  execution bot. The server generates structured outputs; the Pi executes.
  This separation keeps broker credentials off the research machine entirely.
- Selected local-only Ollama as the LLM backend. No cloud API dependencies,
  no data leaving the machine.
- Chose a two-stage LLM design: fast model for broad triage, deep model for
  per-asset reasoning. This allows the system to scale to large watchlists
  without sending every asset through an expensive deep-reasoning prompt.

### Infrastructure (`core/`)

- `logger.py` — rotating file handler (DEBUG, 10 MB / 5 backups) + console
  handler (INFO). Single `setup_logging()` call at startup; `get_logger(__name__)`
  everywhere else.
- `config_loader.py` — singleton `Config` object. Reads `config/config.json`
  and `config/watchlists.json`. Applies environment variable overrides
  (`FAST_MODEL`, `DEEP_MODEL`, `OLLAMA_URL`, `LOG_LEVEL`). Resolves all
  relative paths to absolute and creates missing directories on startup.
- `ollama_client.py` — `requests.Session`-based HTTP client for
  `POST /api/generate`. Retry with exponential backoff (3 attempts: 5s, 10s,
  20s). Three-strategy JSON extraction from model responses (direct parse,
  regex block, markdown code fence). `is_available()` and `list_models()` for
  diagnostics.
- `diagnostics.py` — startup health check suite. Verifies Ollama reachable,
  configured models installed, required directories present, disk space
  adequate, and Python packages importable. Returns structured pass/warn/fail
  report without aborting the pipeline on non-critical issues.

### Configuration

- `config/config.json` — master configuration. Covers model names, Ollama
  connection settings, pipeline thresholds (top-N, min score, data period),
  scoring weights, indicator periods, and output paths.
- `config/watchlists.json` — asset universe with category/sub-list structure.
  `_active_lists` section controls which sub-lists run. Default active lists:
  mega_cap_tech (10), semiconductors (7), momentum_watch (8), broad_market
  ETFs (5), sector ETFs (11), large-cap crypto (5). Approximately 46 unique
  tickers before deduplication.

### Market data ingestion (`ingestion/`)

- `market_data.py` — `MarketDataFetcher`. Downloads OHLCV via yfinance
  (3-month, daily by default). Caches each ticker as a JSON file with a
  4-hour TTL to avoid repeated Yahoo Finance requests within a session.
  Normalises MultiIndex columns, enforces numeric types, drops NaN rows.
  `fetch_all()` returns a `Dict[ticker, DataFrame]`; failed tickers are
  logged and omitted rather than crashing.

### Technical indicators (`indicators/`)

- `technical.py` — `TechnicalAnalyzer.analyze()` returns an `IndicatorSet`
  dataclass (~60 fields) computed from a single OHLCV DataFrame. All
  calculations are defensive — insufficient data produces `None` rather than
  raising an exception.

  Indicators implemented:
  - RSI (14-period) — value, overbought/oversold flags, upturn signal
  - MACD (12/26/9) — line, signal line, histogram, bullish crossover flag
  - EMA (9, 21, 50) — values, price-above flags, stack alignment booleans
  - SMA (20, 200) — values, golden cross, death cross detection
  - ATR (14-period) — value, ATR as % of price
  - Bollinger Bands (20-period, 2 std) — upper/lower/middle, %B, width,
    squeeze detection (bands narrower than 75% of their 50-bar average)
  - Momentum (10-period) — % rate of change
  - Volume (20-period MA) — ratio to average, slope direction
  - Trend score (0–100) — composite from MA alignment and price position
  - Support/resistance — 20-bar high/low, near-level flags
  - Raw signal counts — total bullish and bearish signal tally

### Strategy engine (`strategies/`)

- `base.py` — `BaseStrategy` ABC, `StrategySignal` dataclass (score, direction,
  conditions_met, conditions_missed, entry_rationale, risk_notes, invalidation,
  is_valid_signal), `Direction` enum (LONG/SHORT/FLAT).
- Six strategies implemented, all scoring 0–100 independently:
  - `ema_crossover.py` — bullish EMA stack alignment
  - `rsi_mean_reversion.py` — oversold bounce setups
  - `macd_confirmation.py` — MACD crossover + histogram expansion
  - `breakout_momentum.py` — high-volume resistance breaks
  - `trend_following.py` — strong trend continuation with MA stack
  - `confluence.py` — multi-factor gate requiring 3+ independent categories
- `__init__.py` defines `ALL_STRATEGIES` — the single registration point.
  Adding a new strategy requires only subclassing `BaseStrategy` and appending
  to this list.

### Scoring engine (`scoring/`)

- `scorer.py` — `OpportunityScorer.score_all()`. Five sub-scores (0–100 each):
  trend (20%), momentum (20%), volatility quality (15%), signal strength (25%),
  strategy alignment (20%). Composite = weighted average. Adjusted score =
  composite × (1 + history_boost) where boost ∈ [−0.30, +0.30] from
  PerformanceTracker. Results returned as `List[AssetScore]` sorted by
  adjusted_score descending.

### Two-stage LLM pipeline (`llm/`)

- `prompt_builder.py` — all prompt templates. `build_fast_analysis_prompt()`
  produces a compact asset table with one summary line per ticker.
  `build_deep_analysis_prompt()` produces a full structured data dump with
  all indicator values, strategy signal breakdowns, sub-scores, historical
  context, and past trade data. Helper functions format indicator and strategy
  data as readable text blocks.
- `fast_analysis.py` — `FastAnalyzer.analyze()`. Formats all scored assets
  into summary lines, sends a single prompt to FAST_MODEL, parses
  `top_candidates` and `market_observations` from the JSON response. Falls
  back to top-N by composite score if the LLM is unavailable or returns
  invalid JSON.
- `deep_analysis.py` — `DeepAnalyzer.analyze_candidates()`. One prompt per
  shortlisted candidate sent to DEEP_MODEL. Maps the parsed JSON response
  onto `DeepAnalysisResult` dataclass. `to_instruction_dict()` produces the
  v1 JSON instruction schema for the Raspberry Pi.

### Learning and memory system (`learning/`)

- `feedback_store.py` — `FeedbackStore`. SQLite database at
  `data/feedback/outcomes.db` via peewee ORM. `TradeOutcome` model stores
  all trade lifecycle data. `import_feedback_files()` ingests new JSON outcome
  files from `data/feedback/`, prevents double-processing by renaming files to
  `.imported.json`. Manual record insertion supported for testing.
- `performance_tracker.py` — `PerformanceTracker`. Queries last 90 days of
  outcomes, computes `PerformanceStats` per strategy (win rate, avg P&L,
  avg net P&L, expectancy, max drawdown, avg holding bars). `get_strategy_boosts()`
  returns score multipliers for the scorer. `build_performance_context()`
  returns a formatted text summary for LLM injection. `get_asset_context()`
  returns per-asset history for deep prompts. Requires ≥ 3 trades before any
  boost or penalty is applied.

### Output generation (`outputs/`)

- `report_writer.py` — `ReportWriter.write_all()`. Writes three output types
  per run: a markdown report (`reports/generated/report_RUNID.md`), one JSON
  instruction file per APPROVE/WATCH verdict (`outputs/instructions/`), and
  a JSON run summary (`reports/generated/summary_RUNID.json`). All files
  named with the run_id timestamp string for uniqueness.

### Main pipeline orchestrator

- `pipeline.py` — 9-step pipeline with full CLI flag support (`--dry-run`,
  `--fast-only`, `--refresh`, `--tickers`, `--log-level`). Dry-run mode
  assigns score-based verdicts without any LLM calls (useful for testing
  data and indicator correctness). All steps wrapped in exception handlers
  to prevent a single asset failure from stopping the run.
- `scripts/run.sh` — shell convenience wrapper. Locates the venv Python,
  prints the configuration, and passes all arguments through to pipeline.py.

### Validation

- End-to-end dry-run tested: 3 tickers, 0 errors, correct output files
  generated (markdown report + JSON instruction files + run summary).
- Live LLM run tested: NVDA/AAPL/MSFT, both Stage 1 and Stage 2 completed
  successfully. `llama3:latest` returned parseable JSON verdicts (APPROVE)
  with trade thesis, reasoning chain, key strengths and risks, and indicator
  snapshot embedded in instruction files.
- Full pipeline completes in approximately 15 seconds for 3 tickers
  (data cached, llama3:latest on local GPU).
- Three f-string format specifier bugs fixed post-initial-build in
  `rsi_mean_reversion.py`, `macd_confirmation.py`, `confluence.py`, and
  `llm/prompt_builder.py`.

### Known limitations at v0.1.0

- Only `llama3:latest` (8B Q4_0) is currently installed. Both FAST_MODEL and
  DEEP_MODEL use the same model. Deep reasoning quality will improve
  significantly when a larger model is added.
- No market regime detection. Strategy weights are static regardless of
  whether the market is trending, ranging, or in high volatility.
- No confidence calibration. The model's stated confidence scores are not yet
  validated against actual outcomes.
- No scheduled automation. Pipeline must be triggered manually.
- The Raspberry Pi integration is one-directional at this point — no formalised
  sync protocol exists yet for feedback files.

---

*Next planned version: v0.2.0 — market regime detection and confidence calibration.*
