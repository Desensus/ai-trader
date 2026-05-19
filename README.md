# AI Trader Research Engine

A local, privacy-first AI-powered market research and strategy-selection engine.
Runs entirely on your own hardware. No cloud APIs. No broker integrations.

This machine is the **research engine only**. It scans markets, evaluates
opportunities, reasons about setups, and generates structured recommendations.
A separate Raspberry Pi trading bot reads the output files and handles execution.

---

## System Purpose

The research engine exists to answer one question before every trade:

> *Is this a real opportunity, or noise?*

It does this by combining classical technical analysis with a two-stage local
LLM pipeline. Python handles all data work — fetching, calculating, scoring,
filtering. Ollama handles reasoning, risk evaluation, and final verdict
generation. The result is a structured research output that a downstream bot
can act on without any human involvement.

---

## Hardware and Environment

| Component    | Spec                          |
|-------------|-------------------------------|
| CPU         | Intel i9-9900K                |
| RAM         | 32 GB DDR4                    |
| GPU         | NVIDIA (CUDA functional)      |
| Storage     | 1 TB NVMe                     |
| OS          | Ubuntu Server (headless)      |
| Python      | 3.10.12 (venv at `~/ai-trader/venv`) |
| Ollama      | Local, `http://localhost:11434` |

**Installed Python packages:**

| Package   | Purpose                              |
|-----------|--------------------------------------|
| requests  | HTTP client for Ollama API           |
| pandas    | OHLCV data manipulation              |
| numpy     | Numerical indicator calculations     |
| yfinance  | Market data download                 |
| ta        | Technical analysis library           |
| schedule  | Scheduled pipeline runs (future use) |
| peewee    | SQLite ORM for feedback storage      |

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────────┐
│                      AI Trader Research Engine                           │
│                       (Ubuntu Server, local)                             │
│                                                                          │
│  ┌──────────────┐   ┌────────────────┐   ┌──────────────────────────┐  │
│  │ Market Data  │──▶│  Indicators +  │──▶│   Market Regime Detector │  │
│  │  (yfinance)  │   │   Strategies   │   │  (cross-asset breadth)   │  │
│  └──────────────┘   └────────────────┘   └────────────┬─────────────┘  │
│                                                        │ weight overrides│
│                                          ┌─────────────▼─────────────┐  │
│                                          │   Opportunity Scorer      │  │
│                                          │  (regime-adjusted weights) │  │
│                                          └─────────────┬─────────────┘  │
│                                                        │                 │
│                                          ┌─────────────▼─────────────┐  │
│                                          │  Stage 1: Fast LLM Triage │  │
│                                          │  FAST_MODEL (8B class)    │  │
│                                          │  Scans all assets, picks  │  │
│                                          │  top N candidates         │  │
│                                          └─────────────┬─────────────┘  │
│                                                        │                 │
│  ┌────────────────────────┐             ┌─────────────▼─────────────┐  │
│  │  Confidence Calibrator │────────────▶│  Stage 2: Deep Reasoning  │  │
│  │  (outcome → win rate)  │  adjust     │  DEEP_MODEL (13B+ class)  │  │
│  └────────────────────────┘  confidence │  Per-asset analysis,      │  │
│                                          │  APPROVE / WATCH / REJECT │  │
│                                          └─────────────┬─────────────┘  │
│                                                        │                 │
│                            ┌───────────────────────────▼─────────────┐  │
│                            │  Markdown Reports + JSON Instructions   │  │
│                            │  (schema v2: regime + calibration data) │  │
│                            └───────────────────────────┬─────────────┘  │
└────────────────────────────────────────────────────────┼────────────────┘
                                                         │
                              ┌──────────────────────────▼──────────────┐
                              │        Raspberry Pi Trading Bot          │
                              │  Reads instruction files, executes,     │
                              │  writes outcome JSON back to server      │
                              └─────────────────────────────────────────┘
```

---

## Two-Stage LLM Pipeline

All reasoning is handled locally by Ollama. Python never calls an external AI
API. The pipeline splits LLM work into two stages with different goals.

### Stage 1 — Fast Broad Analysis (`FAST_MODEL`)

**Purpose:** Rapid triage across the full asset universe.

The fast model receives a compact summary table of every scored asset — one
line per ticker containing score, direction, strategy match, RSI, MACD state,
trend score, volume ratio, and momentum. It identifies which candidates are
worth deep analysis, flags obvious rejects, and notes any market-wide patterns.

**Optimised for:** Speed and breadth. The fast model processes the entire
watchlist in a single prompt.

**Output:** A ranked list of top candidates (typically 5–15) plus a market
observation paragraph.

**Fallback:** If the LLM is unavailable or returns unparseable JSON, the top-N
assets by composite score are used automatically.

### Stage 2 — Deep Reasoning (`DEEP_MODEL`)

**Purpose:** Thorough per-asset due diligence on each shortlisted candidate.

The deep model receives a full indicator dump for a single asset — every
calculated value, all six strategy signal breakdowns, sub-scores, historical
strategy performance context, and any past trade data for that specific asset.
It reasons step-by-step and returns a structured verdict.

**Optimised for:** Reasoning quality and risk identification. Each candidate
gets its own dedicated prompt and full context.

**Output per asset:**
- Verdict: `APPROVE`, `WATCH`, or `REJECT`
- Confidence score (0–100)
- Trade thesis (2–3 sentences)
- Reasoning chain (step-by-step)
- Key strengths and risks
- Invalidation conditions
- Monitoring conditions
- Volatility notes and timing assessment

**Fallback:** If the LLM fails, a score-based verdict is assigned and flagged
as a parse-error result.

---

## Ollama Integration

All LLM calls are routed through `core/ollama_client.py`.

**Endpoint:** `http://localhost:11434/api/generate`

**Features:**
- Connection pooling via `requests.Session`
- Retry logic: up to 3 attempts with exponential backoff (5s → 10s → 20s)
- Separate temperature settings for fast (0.3) and deep (0.1) stages
- Three-strategy JSON extraction from model responses:
  1. Direct parse of full response text
  2. Extract first `{...}` block via regex
  3. Extract from markdown ` ```json ``` ` code blocks
- Model availability check on startup
- Non-retryable 4xx errors fail fast; 5xx and connection errors retry

**Currently installed models:**

| Role       | Model          | Size   | Quantization |
|------------|----------------|--------|--------------|
| FAST_MODEL | llama3:latest  | 8.0B   | Q4_0         |
| DEEP_MODEL | llama3:latest  | 8.0B   | Q4_0         |

Both currently use the same model. When a larger model is available (e.g.
`deepseek-r1:14b`), update `config/config.json` or set the `DEEP_MODEL`
environment variable.

---

## Model Configuration

Models are never hardcoded. They are controlled by `config/config.json`:

```json
{
  "models": {
    "fast_model": "llama3:latest",
    "deep_model": "llama3:latest"
  }
}
```

Environment variables override the config file at runtime:

```bash
FAST_MODEL=llama3:latest DEEP_MODEL=deepseek-r1:14b ./scripts/run.sh
```

Supported overrides:

| Variable    | Overrides               |
|-------------|-------------------------|
| `FAST_MODEL` | `models.fast_model`    |
| `DEEP_MODEL` | `models.deep_model`    |
| `OLLAMA_URL` | `ollama.base_url`      |
| `LOG_LEVEL`  | Console logging level  |

---

## Pipeline Flow

The full execution sequence in `pipeline.py`:

```
Step 1  →  Startup diagnostics
           Ollama reachable? Models installed? Dirs present? Disk OK? Packages importable?

Step 2  →  Load historical performance data
           Import any new Pi feedback JSON files → SQLite
           Compute per-strategy win rates, P&L, drawdowns, expectancy
           Run confidence calibration (bins confidence vs actual win rate)

Step 3  →  Build asset universe
           Read active_lists from watchlists.json → deduplicated ticker list

Step 4  →  Fetch market data
           yfinance → OHLCV DataFrames (3-month, daily)
           Cache hit: skip download (4-hour TTL JSON cache per ticker)

Step 5  →  Calculate technical indicators
           TechnicalAnalyzer → IndicatorSet per ticker
           Skip tickers with fewer than 30 bars

Step 5b →  Market regime detection
           RegimeDetector → cross-asset breadth metrics
           Classify: TRENDING_BULL / TRENDING_BEAR / RANGING /
                     HIGH_VOLATILITY / LOW_VOLATILITY
           Produce weight_overrides dict for the scorer

Step 6  →  Evaluate strategy signals
           ALL_STRATEGIES.evaluate(ind) → StrategySignal per strategy per ticker

Step 7  →  Score and rank all assets
           OpportunityScorer → AssetScore per ticker (0–100 composite)
           Uses regime-adjusted sub-score weights (not static config weights)
           Apply historical strategy boost (±30%)
           Sort by adjusted_score descending

Step 8a →  Stage 1: Fast LLM triage
           Build compact summary lines for all candidates
           Inject market regime context into prompt
           Single prompt → FAST_MODEL → top_candidates list

Step 8b →  Stage 2: Deep LLM analysis
           One prompt per candidate → DEEP_MODEL → DeepAnalysisResult
           Inject market regime context into each prompt
           Apply confidence calibration to LLM-stated confidence
           APPROVE / WATCH / REJECT + full reasoning

Step 9  →  Write outputs
           Markdown report (reports/generated/) with regime and calibration sections
           JSON instruction files (v2 schema) with market_regime embedded
           JSON run summary (reports/generated/)
```

---

## How Data Moves Through the System

```
yfinance download
    │
    ▼
pandas DataFrame (OHLCV, date-indexed, clean/normalised)
    │
    ├── Cached as JSON in data/cache/ (4-hour TTL)
    │
    ▼
TechnicalAnalyzer.analyze(ticker, df)
    │
    ▼
IndicatorSet (dataclass with ~60 fields: values + boolean signals)
    │
    ├── Passed to ALL_STRATEGIES (6 strategies)
    │       │
    │       ▼
    │   List[StrategySignal] (score 0–100, direction, conditions met/missed)
    │
    ▼
OpportunityScorer.score_all(indicators, strategy_results)
    │
    ▼
List[AssetScore] sorted by adjusted_score
    (composite: trend 20% + momentum 20% + volatility 15% + signal 25% + strategy 20%)
    (adjusted: composite × (1 + history_boost))
    │
    ├── FastAnalyzer: compact summary lines → FAST_MODEL → top_candidates[]
    │
    ▼
DeepAnalyzer.analyze_candidates(top_candidates, ...)
    │   (one full-context prompt per asset → DEEP_MODEL)
    │
    ▼
List[DeepAnalysisResult] (verdict, confidence, thesis, risks, conditions)
    │
    ▼
ReportWriter.write_all(...)
    ├── reports/generated/report_RUNID.md
    ├── outputs/instructions/instruction_RUNID_TICKER.json  (APPROVE + WATCH)
    └── reports/generated/summary_RUNID.json
```

---

## Scoring Engine

Located in `scoring/scorer.py`. Produces a composite score (0–100) for every
asset from five independently computed sub-scores.

### Sub-scores (each 0–100)

| Sub-score           | Weight | What it measures                                              |
|---------------------|--------|---------------------------------------------------------------|
| Trend               | 20%    | EMA/SMA alignment, price position above key averages         |
| Momentum            | 20%    | MACD state, histogram direction, RSI zone, rate-of-change    |
| Volatility Quality  | 15%    | Whether current volatility is in the "tradeable" range       |
| Signal Strength     | 25%    | Raw bullish-vs-bearish signal count ratio across indicators  |
| Strategy Alignment  | 20%    | How many strategies agree and at what conviction level       |

### Composite → Adjusted Score

```
composite_score = Σ(weight × sub_score)
adjusted_score  = composite_score × (1 + history_boost)
history_boost   ∈ [-0.30, +0.30] (from PerformanceTracker)
```

The adjusted score is used for all ranking and LLM candidate selection.

---

## Strategy Engine

Located in `strategies/`. Each strategy is a standalone class that receives an
`IndicatorSet` and returns a `StrategySignal` with a score, direction,
conditions met, and risk notes. Strategies never call the market or Ollama —
they are pure functions over pre-computed indicator data.

| Strategy                | File                      | Primary Signal                                    |
|-------------------------|---------------------------|---------------------------------------------------|
| EMA Crossover           | `ema_crossover.py`        | EMA-short > EMA-medium > EMA-long, price above all |
| RSI Mean Reversion      | `rsi_mean_reversion.py`   | RSI < 35, near lower Bollinger Band, RSI turning up |
| MACD Confirmation       | `macd_confirmation.py`    | MACD above signal, histogram positive and expanding |
| Breakout Momentum       | `breakout_momentum.py`    | Price at resistance with high volume, BB upper break |
| Trend Following         | `trend_following.py`      | Full MA stack aligned, trend score ≥ 60, momentum+ |
| Multi-Factor Confluence | `confluence.py`           | 3+ independent categories confirming simultaneously |

Each strategy scores 0–100 independently and sets `is_valid_signal = True`
only when its minimum required conditions are all satisfied.

Adding a new strategy: subclass `BaseStrategy`, implement `name` and
`evaluate(ind)`, add to `ALL_STRATEGIES` in `strategies/__init__.py`.

---

## Technical Indicators

Located in `indicators/technical.py`. All computed from daily OHLCV data over
a 3-month window (configurable). Results stored in `IndicatorSet` dataclass.

| Indicator            | Parameters (default)        | Key outputs                              |
|----------------------|-----------------------------|------------------------------------------|
| RSI                  | 14-period                   | value, overbought (>70), oversold (<30), signal |
| MACD                 | 12 / 26 / 9                 | line, signal, histogram, bullish crossover |
| EMA                  | 9, 21, 50 period            | values, price-above flags, stack alignment |
| SMA                  | 20, 200 period              | values, golden/death cross detection     |
| ATR                  | 14-period                   | value, ATR as % of price                 |
| Bollinger Bands      | 20-period, 2 std            | upper/lower/middle, %B, width, squeeze   |
| Momentum             | 10-period                   | % price change over window               |
| Volume               | 20-period MA                | ratio to average, trend direction        |
| Trend Score          | composite                   | 0–100 from MA alignment and price position |
| Support/Resistance   | 20-bar high/low             | levels, near-support/resistance flags    |

---

## Market Regime Detection

Located in `market/regime_detector.py`. Runs after indicator calculation (Step 5b)
and before scoring (Step 7). Classifies the current macro environment from
cross-asset breadth metrics.

### Regime Types

| Regime | Trigger | Strategy Effect |
|--------|---------|-----------------|
| `TRENDING_BULL` | >55% assets in uptrend, MACD bullish consensus, median RSI >53 | Trend and momentum weights increased |
| `TRENDING_BEAR` | <40% uptrend, MACD bearish, median RSI <47 | LLM prompted to be more selective; weights unchanged |
| `RANGING` | Mixed breadth (40-55%), no directional consensus | Mean-reversion and confluence weights increased |
| `HIGH_VOLATILITY` | Median volatility >40% or >25% of assets flagged high-vol | Volatility quality weight increased; momentum reduced |
| `LOW_VOLATILITY` | Median volatility <12% with few high-vol flags | Signal strength and strategy alignment weights increased |

### Breadth Metrics Computed

| Metric | What it measures |
|--------|-----------------|
| `uptrend_pct` | % of assets with `uptrend=True` (EMA stack + price position) |
| `above_sma200_pct` | % of assets above their 200-day SMA |
| `macd_bull_pct` | % of assets with `macd_signal=True` |
| `high_vol_pct` | % of assets flagged as `high_volatility` |
| `median_rsi` | Median RSI across the universe |
| `median_volatility` | Median 20-day annualised volatility |
| `median_trend_score` | Median trend score (0-100) |

### Regime Weight Overrides

Each regime produces a complete set of scoring weight overrides that replace the
default `config.json` weights for the current run:

| Sub-score | Default | TRENDING_BULL | RANGING | HIGH_VOL | LOW_VOL |
|-----------|---------|--------------|---------|----------|---------|
| Trend | 20% | **25%** | **15%** | 20% | **15%** |
| Momentum | 20% | **25%** | **15%** | **15%** | **15%** |
| Volatility | 15% | **10%** | 15% | **25%** | **10%** |
| Signal Strength | 25% | **20%** | **30%** | 25% | **30%** |
| Strategy Alignment | 20% | 20% | **25%** | **15%** | **30%** |

The regime type and breadth metrics are embedded in every JSON instruction file
and in the LLM prompts for both Stage 1 and Stage 2.

---

## Confidence Calibration

Located in `learning/confidence_calibrator.py`. Tracks whether the LLM's stated
confidence scores correlate with actual trade outcomes.

### How it works

1. Buckets historical trades by the confidence stated at recommendation time
   (`recommendation_confidence` field in `TradeOutcome`).
2. Computes actual win rate per bucket (0-20, 20-40, 40-60, 60-80, 80-100).
3. If mean absolute calibration error > 15%, applies empirical adjustment:
   `calibrated = actual_win_rate × weight + raw × (1 − weight)` where
   `weight = min(1.0, samples / 20)`.
4. Reports a recommended APPROVE threshold — the lowest confidence bucket
   where actual win rate exceeds 50%.

### Activation threshold

Requires at least 10 trade outcomes with `recommendation_confidence` recorded.
Below this threshold, raw scores pass through unchanged and the system logs
the sample shortfall.

### Pi feedback integration

When the Raspberry Pi reports a trade outcome, it should include the
`recommendation_confidence` value it read from the instruction file. This
completes the feedback loop for calibration. See
`data/feedback/example_outcome.json.template` for the schema.

---

## Learning and Memory System

Located in `learning/`. Allows the system to improve recommendation quality
over time as trade outcomes accumulate.

### Feedback Ingestion (`feedback_store.py`)

The Raspberry Pi writes trade outcome JSON files to `data/feedback/`. At the
start of every pipeline run, `FeedbackStore.import_feedback_files()` scans for
new `.json` files, validates them, inserts them into the SQLite database at
`data/feedback/outcomes.db`, and renames them to `.imported.json` to prevent
double-processing.

**Trade outcome record schema:**

```json
{
  "trade_id":               "rpi_20260101_123456_AAPL",
  "timestamp_entry":        "2026-01-01T10:30:00Z",
  "timestamp_exit":         "2026-01-03T15:45:00Z",
  "asset":                  "AAPL",
  "strategy":               "EMA Crossover",
  "direction":              "LONG",
  "entry_price":            195.50,
  "exit_price":             201.25,
  "pnl_pct":                2.94,
  "fees_pct":               0.10,
  "holding_bars":           2,
  "exit_reason":            "target_hit",
  "recommendation_followed": true,
  "notes":                  "..."
}
```

### Performance Tracking (`performance_tracker.py`)

`PerformanceTracker` queries all outcomes from the last 90 days and computes
per-strategy `PerformanceStats`:

- Win rate, losing rate
- Average P&L, average net P&L (after fees)
- Expectancy (win_rate × avg_net_pnl)
- Maximum drawdown (peak-to-trough over trade sequence)
- Average holding duration in bars

### How Learning Affects the Pipeline

**Score boost:** Each strategy receives a boost multiplier applied to the
composite score. High-performing strategies (win rate ≥ 60%, positive
expectancy) get up to +30%. Underperforming strategies get up to −30%.
Strategies with fewer than 3 recorded trades contribute no boost.

**LLM context injection:** A formatted performance summary is injected into
both Stage 1 and Stage 2 prompts so the model is aware of which strategies
have historically worked and which have not.

**Per-asset context:** For each deep-analysis candidate, any past trades on
that specific asset are included in the Stage 2 prompt.

No code is self-modified. All adaptation is through data and prompt context.

---

## JSON Instruction File Schema

Produced for every `APPROVE` and `WATCH` verdict. Consumed by the Raspberry Pi.

**Schema version v2** (introduced in v0.2.0): adds `calibrated_confidence`,
`calibration_applied`, and `market_regime` fields.

```json
{
  "schema_version": "v2",
  "timestamp":      "2026-05-19T22:10:12.184687+00:00",
  "asset":          "NVDA",
  "direction":      "LONG",
  "verdict":        "APPROVE",

  "confidence_score":      85.0,
  "calibrated_confidence": 82.3,
  "calibration_applied":   true,

  "strategy_selected":  "EMA Crossover",
  "trade_thesis":       "...",
  "reasoning_summary":  "...",

  "key_strengths":           ["...", "..."],
  "key_risks":               ["...", "..."],
  "invalidation_conditions": ["...", "..."],
  "monitoring_conditions":   ["...", "..."],

  "volatility_notes":  "...",
  "timing":            "now — clean entry conditions",
  "position_notes":    "...",

  "indicators": {
    "current_price":    220.61,
    "rsi":              58.45,
    "macd_bullish":     true,
    "trend_score":      83.3,
    "volume_ratio":     0.89,
    "composite_score":  82.3,
    "adjusted_score":   82.3
  },

  "market_regime": {
    "regime_type":        "TRENDING_BULL",
    "confidence":         1.0,
    "uptrend_pct":        100.0,
    "above_sma200_pct":   75.0,
    "macd_bull_pct":      83.3,
    "high_vol_pct":       0.0,
    "median_rsi":         58.5,
    "median_volatility":  29.3,
    "median_trend_score": 78.0,
    "assets_analysed":    40,
    "description":        "Strong bullish breadth..."
  }
}
```

Files are named: `instruction_YYYYMMDD_HHMMSS_TICKER.json`

The Pi should forward `confidence_score` (or `calibrated_confidence`) back as
`recommendation_confidence` in the trade outcome file to enable calibration.

---

## Raspberry Pi Integration

The Raspberry Pi bot is a separate system not included in this repository.
Conceptually the integration works as follows:

1. **This server** writes instruction files to `outputs/instructions/`
2. **The Pi bot** polls or syncs that directory for new `.json` files
3. **The Pi bot** reads `verdict` — only acts on `APPROVE` (optionally `WATCH`)
4. **The Pi bot** checks `invalidation_conditions` before entry
5. **The Pi bot** executes the trade through its own broker integration
6. **After exit**, the Pi bot writes an outcome JSON file to a location
   this server can read (shared folder, rsync, scp, etc.)
7. **This server** picks up the outcome file in `data/feedback/` on the next run

The two systems are fully decoupled. This server never holds broker credentials
or executes orders.

---

## Logging and Error Handling

Logging is configured in `core/logger.py`.

**Log files:** `logs/ai_trader_YYYYMMDD.log` — rotating, 10 MB max per file,
5 backup files kept.

**Console:** INFO level by default (configurable with `--log-level`).

**Log file:** DEBUG level always — captures all indicator values, API calls,
retry attempts, and cache activity.

**Error handling philosophy:**
- Per-asset failures are caught and logged; the pipeline continues
- Ollama errors retry up to 3 times then fall back to score-based results
- JSON parse failures try three extraction strategies before flagging
- Startup diagnostics warn about issues without aborting (unless critical)
- Cache failures degrade gracefully (re-download attempted)
- All exceptions at the pipeline level are caught and logged before exit

---

## Setup

### 1. Activate the virtual environment

```bash
cd ~/ai-trader
source venv/bin/activate
```

Or use the full path directly (no activation needed):

```bash
~/ai-trader/venv/bin/python pipeline.py [flags]
```

### 2. Verify Ollama is running

```bash
curl http://localhost:11434/api/tags
```

Expected: JSON response listing installed models.

### 3. Verify the installed model

```bash
ollama list
```

Expected output includes `llama3:latest`. Pull additional models as needed:

```bash
ollama pull deepseek-r1:14b
```

### 4. Run a dry-run test (no LLM calls)

```bash
./scripts/run.sh --dry-run --tickers AAPL,NVDA
```

### 5. Run the full pipeline

```bash
./scripts/run.sh
```

---

## Running the Pipeline

### Using the shell wrapper (recommended)

```bash
./scripts/run.sh                                # full pipeline, full watchlist
./scripts/run.sh --dry-run                      # skip LLM, score-based output
./scripts/run.sh --fast-only                    # Stage 1 triage only
./scripts/run.sh --refresh                      # force fresh data download
./scripts/run.sh --tickers AAPL,NVDA,BTC-USD   # specific tickers only
./scripts/run.sh --log-level DEBUG              # verbose logging
```

### Using Python directly

```bash
~/ai-trader/venv/bin/python pipeline.py --dry-run --tickers NVDA,MSFT
```

### With model overrides

```bash
FAST_MODEL=llama3:latest DEEP_MODEL=deepseek-r1:14b ./scripts/run.sh
```

### Example: adding a new model and running deep analysis

```bash
ollama pull deepseek-r1:14b
# Edit config/config.json → "deep_model": "deepseek-r1:14b"
./scripts/run.sh --tickers NVDA,AAPL,MSFT
```

---

## CLI Flags Reference

| Flag            | Effect                                                     |
|-----------------|------------------------------------------------------------|
| `--dry-run`     | Skip all LLM calls; use score-based verdicts               |
| `--fast-only`   | Run Stage 1 triage only; skip deep analysis                |
| `--refresh`     | Force re-download all market data (ignore 4-hour cache)    |
| `--tickers X,Y` | Analyse specific tickers only (overrides watchlists.json)  |
| `--log-level`   | `DEBUG` / `INFO` / `WARNING` / `ERROR` (default: `INFO`)  |

---

## Configuration Files

### `config/config.json` — Main configuration

Controls models, Ollama connection, pipeline behaviour, scoring weights,
indicator parameters, and output settings. All paths are relative to the
project root and are auto-created if missing.

Key sections:
- `models` — fast and deep model names
- `ollama` — base URL, timeout, retries, temperatures
- `pipeline` — top-N candidates, minimum score threshold, data period/interval, cache TTL
- `scoring.weights` — the five sub-score weights (must sum to 1.0)
- `indicators` — all indicator periods and thresholds
- `paths` — where data, reports, and instruction files are stored

### `config/watchlists.json` — Asset universe

Organised by category (`stocks`, `etfs`, `crypto`) and sub-list within each.
The `_active_lists` section controls which sub-lists are included in each run.

**Active sub-lists (current defaults):**

| Category | Active sub-lists                                     | Approx tickers |
|----------|------------------------------------------------------|----------------|
| Stocks   | mega_cap_tech, semiconductors, momentum_watch        | ~25 unique     |
| ETFs     | broad_market, sector                                 | 16             |
| Crypto   | large_cap                                            | 5              |

To add a personal watchlist, add tickers to `custom.personal_watchlist` and
add `"personal_watchlist"` to `_active_lists.custom`.

---

## Output Locations

| Output                     | Location                                        |
|----------------------------|-------------------------------------------------|
| Markdown research report   | `reports/generated/report_YYYYMMDD_HHMMSS.md`  |
| JSON instruction files     | `outputs/instructions/instruction_RUNID_TICKER.json` |
| JSON run summary           | `reports/generated/summary_YYYYMMDD_HHMMSS.json` |
| Rotating log file          | `logs/ai_trader_YYYYMMDD.log`                   |
| Market data cache          | `data/cache/TICKER_3mo_1d.json`                 |
| Feedback database          | `data/feedback/outcomes.db`                     |
| Pi feedback inbox          | `data/feedback/*.json` (drop files here)        |

---

## Feedback Data

To submit a trade outcome from the Raspberry Pi:

1. Create a JSON file matching the schema in `data/feedback/example_outcome.json.template`
2. Ensure `trade_id` is unique (e.g. `rpi_TIMESTAMP_ASSET`)
3. Drop the file in `data/feedback/`
4. It will be imported automatically on the next pipeline run

After import, the file is renamed to `.imported.json`. The outcomes.db
SQLite database grows over time and drives the learning system.

---

## Troubleshooting

**Ollama not reachable:**
```bash
ollama serve          # start the Ollama server if not running
systemctl status ollama  # check if running as a service
```

**Model not found:**
```bash
ollama list           # see what's installed
ollama pull llama3    # pull the default fast model
```

**No market data for a ticker:**
The ticker may be delisted, invalid, or Yahoo Finance may be rate-limiting.
Try `--refresh` to force a new download. Check the log for per-ticker errors.

**LLM returns unparseable JSON:**
Check `logs/ai_trader_*.log` for the raw response. The system falls back to
score-based verdicts automatically. Consider trying a different model or
adjusting `ollama.deep_temperature` in `config.json`.

**Pipeline crashes during Stage 2:**
Run with `--fast-only` to confirm Stage 1 works, then check the log for the
specific asset that failed during deep analysis.

**Data looks stale:**
```bash
./scripts/run.sh --refresh    # bypass the 4-hour cache
```

**Scores seem too high/low:**
Review `config/config.json` → `scoring.weights` and
`pipeline.min_score_threshold`. The threshold controls which assets are
logged as qualified; scores below it are still ranked and reported.

---

## Full Project Structure

```
~/ai-trader/
│
├── pipeline.py                    ← Main entry point. Orchestrates all 9 pipeline
│                                    steps in sequence. Handles CLI flags, logging
│                                    setup, and top-level error recovery.
│
├── scripts/
│   └── run.sh                     ← Shell wrapper. Locates the venv Python and
│                                    passes all arguments through to pipeline.py.
│
├── config/
│   ├── config.json                ← Master configuration. Models, Ollama connection,
│   │                                pipeline parameters, scoring weights, indicator
│   │                                periods, output settings, and all directory paths.
│   └── watchlists.json            ← Asset universe. Sub-lists by category
│                                    (mega_cap_tech, semiconductors, etc.). The
│                                    _active_lists section controls what runs.
│
├── core/                          ← Infrastructure. Shared by every other module.
│   ├── __init__.py
│   ├── logger.py                  ← Rotating file handler (DEBUG) + console handler
│   │                                (INFO). Call setup_logging() once at startup,
│   │                                then get_logger(__name__) in each module.
│   ├── config_loader.py           ← Singleton Config object. Loads config.json and
│   │                                watchlists.json, applies env var overrides
│   │                                (FAST_MODEL, DEEP_MODEL, OLLAMA_URL), resolves
│   │                                relative paths to absolute. get_config() anywhere.
│   ├── ollama_client.py           ← HTTP client for Ollama /api/generate. Retry with
│   │                                exponential backoff. Three-strategy JSON extraction.
│   │                                is_available() and list_models() for diagnostics.
│   └── diagnostics.py             ← Startup health checks. Ollama reachable, models
│                                    installed, directories present, disk space,
│                                    Python packages importable. Returns pass/warn/fail.
│
├── ingestion/
│   ├── __init__.py
│   └── market_data.py             ← Downloads OHLCV via yfinance. JSON cache per
│                                    ticker with 4-hour TTL. Normalises column names.
│                                    fetch_all(tickers) → Dict[ticker, DataFrame].
│
├── indicators/
│   ├── __init__.py
│   └── technical.py               ← TechnicalAnalyzer.analyze(ticker, df) → IndicatorSet.
│                                    Computes RSI, MACD, EMA (9/21/50), SMA (20/200),
│                                    ATR, Bollinger Bands, momentum, volume ratio,
│                                    trend score, support/resistance. All ~60 fields
│                                    in IndicatorSet dataclass. Fails safe (None, not
│                                    exception) when insufficient data.
│
├── strategies/
│   ├── __init__.py                ← Imports all strategies. Defines ALL_STRATEGIES
│   │                                list — the single source of truth for what runs.
│   ├── base.py                    ← BaseStrategy ABC + StrategySignal dataclass +
│   │                                Direction enum (LONG/SHORT/FLAT).
│   ├── ema_crossover.py           ← EMA bullish stack: short > medium > long, price
│   │                                above all. Score 0–100. Valid signal needs stack
│   │                                fully aligned and score ≥ 60.
│   ├── rsi_mean_reversion.py      ← Oversold bounce: RSI < 40, turning up, near lower
│   │                                Bollinger Band, near support. Penalises downtrends.
│   ├── macd_confirmation.py       ← MACD line above signal, histogram positive and
│   │                                expanding. Volume and EMA alignment as bonus.
│   ├── breakout_momentum.py       ← Price at resistance with high volume, upper BB
│   │                                break, strong 10-period momentum.
│   ├── trend_following.py         ← Full MA stack aligned, trend score ≥ 60, positive
│   │                                momentum. Low volatility bonus, high vol penalty.
│   └── confluence.py              ← Multi-factor filter. Requires 3+ of 4 categories
│                                    (trend, momentum, volume, structure) confirming.
│                                    Highest-quality signal gate.
│
├── scoring/
│   ├── __init__.py
│   └── scorer.py                  ← OpportunityScorer.score_all() → sorted List[AssetScore].
│                                    Five sub-scores (trend/momentum/volatility/signal/
│                                    strategy). Composite = weighted average. Adjusted =
│                                    composite × (1 + history_boost). AssetScore holds
│                                    all sub-scores and all StrategySignals.
│
├── llm/
│   ├── __init__.py
│   ├── prompt_builder.py          ← All prompt templates. build_fast_analysis_prompt()
│   │                                (compact table → FAST_MODEL). build_deep_analysis_prompt()
│   │                                (full indicator dump + strategy signals → DEEP_MODEL).
│   │                                _format_indicators() and _format_strategy_signals()
│   │                                helpers produce structured text blocks.
│   ├── fast_analysis.py           ← FastAnalyzer.analyze(). Formats all scored assets
│   │                                as summary lines, calls FAST_MODEL once, parses
│   │                                top_candidates and market_observations from response.
│   │                                Falls back to top-N by score on any failure.
│   └── deep_analysis.py           ← DeepAnalyzer.analyze_candidates(). One prompt per
│                                    candidate → DEEP_MODEL. Maps JSON response onto
│                                    DeepAnalysisResult dataclass. DeepAnalysisResult
│                                    .to_instruction_dict() produces the Pi JSON schema.
│
├── market/
│   ├── __init__.py
│   └── regime_detector.py         ← RegimeDetector.detect(indicators) → MarketRegime.
│                                    Computes cross-asset breadth metrics (uptrend %,
│                                    MACD bullish %, median RSI/vol). Classifies into
│                                    TRENDING_BULL/BEAR, RANGING, HIGH/LOW_VOLATILITY.
│                                    Returns weight_overrides dict for the scorer.
│
├── learning/
│   ├── __init__.py
│   ├── feedback_store.py          ← FeedbackStore. SQLite via peewee. TradeOutcome
│   │                                model (now includes recommendation_confidence).
│   │                                Schema migration runs on startup. import_feedback_files()
│   │                                scans data/feedback/, imports new JSON outcome files.
│   ├── performance_tracker.py     ← PerformanceTracker. compute() builds PerformanceStats
│   │                                per strategy from last 90 days. get_strategy_boosts()
│   │                                → Dict[strategy_name, float] for OpportunityScorer.
│   │                                build_performance_context() → text for LLM prompts.
│   └── confidence_calibrator.py   ← ConfidenceCalibrator. Bins historical trades by stated
│                                    confidence vs actual win rate. calibrate(raw) → adjusted
│                                    score. Requires ≥10 trades with recommendation_confidence
│                                    recorded before any adjustment is applied.
│
├── outputs/
│   ├── __init__.py
│   └── report_writer.py           ← ReportWriter.write_all(). Writes markdown report,
│                                    JSON instruction files (one per APPROVE/WATCH),
│                                    and JSON run summary. All file paths use run_id
│                                    timestamp for uniqueness.
│
├── data/
│   ├── cache/                     ← JSON market data cache. One file per ticker per
│   │                                period/interval combo. 4-hour TTL. Auto-managed.
│   └── feedback/
│       ├── outcomes.db            ← SQLite database. Managed by FeedbackStore.
│       └── example_outcome.json.template  ← Documented Pi feedback schema.
│
├── reports/
│   └── generated/                 ← Markdown reports and JSON run summaries.
│                                    report_RUNID.md + summary_RUNID.json per run.
│
├── outputs/
│   └── instructions/              ← JSON instruction files for the Raspberry Pi.
│                                    instruction_RUNID_TICKER.json per APPROVE/WATCH.
│
├── logs/
│   └── ai_trader_YYYYMMDD.log    ← Rotating daily log. DEBUG level. 10 MB / 5 backups.
│
├── README.md                      ← This file. Current system state.
└── CHANGELOG.md                   ← Version history and project progression.
```

---

## Roadmap — Planned Future Systems

The following are planned but not yet implemented:

- **Adaptive strategy weighting** — automatically increase composite score
  weight for strategies performing above baseline in the current regime
- **Scheduled automated runs** — cron or systemd timer to run the pipeline
  at market open, midday, and close
- **Expanded data sources** — on-chain metrics for crypto, options flow signals,
  earnings calendar awareness
- **Report archiving** — compress and archive old reports/instruction files
  to manage disk usage over time
- **Raspberry Pi sync protocol** — formalised rsync/scp setup for two-way
  file exchange between this server and the Pi
- **Web dashboard** — lightweight local Flask/FastAPI dashboard to browse
  reports and track performance without SSH

---

*AI Trader Research Engine — local AI, full control, no external dependencies.*
