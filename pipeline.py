"""
AI Trader Research Engine — Main Pipeline Orchestrator.

Entry point for the full end-to-end research pipeline.  Coordinates all
modules in order:

  1. Startup diagnostics
  2. Load feedback & compute performance stats
  3. Fetch market data (with caching)
  4. Compute technical indicators
  5. Evaluate all strategy signals
  6. Score and rank all assets
  7. Stage 1: fast LLM triage → select top candidates
  8. Stage 2: deep LLM analysis → verdicts per candidate
  9. Write markdown reports and JSON instruction files
 10. Log summary statistics

Run with:
    ~/ai-trader/venv/bin/python pipeline.py [--dry-run] [--fast-only] [--refresh]

Flags:
  --dry-run     Skip LLM calls; produce score-based output only.
  --fast-only   Run Stage 1 only; skip deep analysis.
  --refresh     Force-refresh all market data (ignore cache).
  --tickers     Comma-separated list of specific tickers to analyse.
                Example: --tickers AAPL,NVDA,BTC-USD
"""

import argparse
import sys
import os
import traceback
from datetime import datetime, timezone
from typing import Dict, List, Optional

# ── Add project root to path so all imports work when run directly ─────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.config_loader import get_config
from core.diagnostics import run_diagnostics
from core.logger import get_logger, setup_logging
from core.ollama_client import OllamaClient
from ingestion.market_data import MarketDataFetcher
from indicators.technical import TechnicalAnalyzer, IndicatorSet
from strategies import ALL_STRATEGIES
from strategies.base import StrategySignal
from scoring.scorer import OpportunityScorer, AssetScore
from llm.fast_analysis import FastAnalyzer
from llm.deep_analysis import DeepAnalyzer, DeepAnalysisResult
from learning.feedback_store import FeedbackStore
from learning.performance_tracker import PerformanceTracker
from learning.confidence_calibrator import ConfidenceCalibrator
from market.regime_detector import RegimeDetector, MarketRegime
from outputs.report_writer import ReportWriter

# ── Logger is set up after we parse args (so we know the log level) ───────────
log = None  # initialised in main()


def run_pipeline(args: argparse.Namespace) -> dict:
    """
    Execute the full research pipeline.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Summary dict with counts and output file paths.
    """
    global log
    cfg = get_config()

    # Run ID is a UTC timestamp, used to name all output files for this run
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    log.info("=" * 70)
    log.info("AI TRADER RESEARCH ENGINE — RUN %s", run_id)
    log.info("=" * 70)
    log.info(
        "Config: fast_model=%s | deep_model=%s | fast_top_n=%d | deep_top_n=%d",
        cfg.fast_model, cfg.deep_model, cfg.fast_top_n, cfg.deep_top_n,
    )

    # ── Step 1: Diagnostics ────────────────────────────────────────────────────
    log.info("\n[STEP 1/9] Running startup diagnostics...")
    diag = run_diagnostics()
    if not diag["passed"]:
        log.error("Diagnostics failed — check log above. Proceeding with caution.")

    # ── Step 2: Learning / performance context ────────────────────────────────
    log.info("\n[STEP 2/9] Loading historical performance data...")
    feedback_store = FeedbackStore()
    feedback_store.import_feedback_files()  # ingest any new Pi feedback

    tracker = PerformanceTracker(store=feedback_store)
    tracker.compute()
    performance_context = tracker.build_performance_context()
    strategy_boosts = tracker.get_strategy_boosts()

    if performance_context:
        log.info("Historical context available:\n%s", performance_context)
    else:
        log.info("No historical trade data yet — boosts disabled")

    calibrator = ConfidenceCalibrator(store=feedback_store)
    calibration_result = calibrator.compute()
    if calibration_result.is_calibrated:
        log.info("Confidence calibration active: %s", calibration_result.calibration_note)
    else:
        log.info("Confidence calibration inactive: %s", calibration_result.calibration_note)

    # ── Step 3: Determine asset universe ─────────────────────────────────────
    log.info("\n[STEP 3/9] Building asset universe...")
    if args.tickers:
        tickers_by_type = {
            "stocks": [t.strip().upper() for t in args.tickers.split(",")],
            "etfs": [],
            "crypto": [],
        }
        all_tickers = tickers_by_type["stocks"]
    else:
        tickers_by_type = cfg.get_active_tickers()
        all_tickers = (
            tickers_by_type["stocks"] +
            tickers_by_type["etfs"] +
            tickers_by_type["crypto"]
        )

    log.info(
        "Universe: %d stocks, %d ETFs, %d crypto (%d total)",
        len(tickers_by_type.get("stocks", [])),
        len(tickers_by_type.get("etfs", [])),
        len(tickers_by_type.get("crypto", [])),
        len(all_tickers),
    )

    # ── Step 4: Fetch market data ─────────────────────────────────────────────
    log.info("\n[STEP 4/9] Fetching market data...")
    fetcher = MarketDataFetcher()
    raw_data = fetcher.fetch_all(all_tickers, force_refresh=args.refresh)

    if not raw_data:
        log.error("No market data fetched — aborting pipeline")
        return {"error": "No market data available", "run_id": run_id}

    log.info("Market data fetched for %d/%d tickers", len(raw_data), len(all_tickers))

    # ── Step 5: Calculate indicators ──────────────────────────────────────────
    log.info("\n[STEP 5/9] Calculating technical indicators...")
    analyzer = TechnicalAnalyzer()
    indicators: Dict[str, IndicatorSet] = {}

    for ticker, df in raw_data.items():
        if len(df) < cfg.min_data_bars:
            log.warning("%s: only %d bars (need %d) — skipping", ticker, len(df), cfg.min_data_bars)
            continue
        indicators[ticker] = analyzer.analyze(ticker, df)

    log.info("Indicators calculated for %d assets", len(indicators))

    # ── Step 5b: Market regime detection ──────────────────────────────────────
    log.info("\n[STEP 5b] Detecting market regime...")
    regime_detector = RegimeDetector()
    market_regime: MarketRegime = regime_detector.detect(indicators)
    log.info(
        "Regime: %s (confidence=%.0f%%) | uptrend=%.0f%% | weights: "
        "trend=%.0f%% mom=%.0f%% vol=%.0f%% sig=%.0f%% strat=%.0f%%",
        market_regime.regime_type, market_regime.confidence * 100,
        market_regime.uptrend_pct,
        market_regime.weight_overrides.get("trend", 0) * 100,
        market_regime.weight_overrides.get("momentum", 0) * 100,
        market_regime.weight_overrides.get("volatility", 0) * 100,
        market_regime.weight_overrides.get("signal_strength", 0) * 100,
        market_regime.weight_overrides.get("strategy_alignment", 0) * 100,
    )

    # ── Step 6: Evaluate strategy signals ─────────────────────────────────────
    log.info("\n[STEP 6/9] Evaluating strategy signals...")
    strategy_results: Dict[str, List[StrategySignal]] = {}

    for ticker, ind in indicators.items():
        signals = []
        for strategy in ALL_STRATEGIES:
            try:
                sig = strategy.evaluate(ind)
                signals.append(sig)
            except Exception as exc:
                log.error("Strategy %s failed for %s: %s", strategy.name, ticker, exc)
        strategy_results[ticker] = signals
        valid_count = sum(1 for s in signals if s.is_valid_signal)
        if valid_count > 0:
            log.debug("%s: %d valid signals out of %d", ticker, valid_count, len(signals))

    # ── Step 7: Score and rank ────────────────────────────────────────────────
    log.info("\n[STEP 7/9] Scoring and ranking assets...")
    scorer = OpportunityScorer(
        history_boosts=strategy_boosts,
        regime_weight_overrides=market_regime.weight_overrides,
    )
    all_scores: List[AssetScore] = scorer.score_all(indicators, strategy_results)
    scores_by_ticker = {s.ticker: s for s in all_scores}

    # Filter below minimum score
    qualified = [s for s in all_scores if s.adjusted_score >= cfg.min_score]
    log.info(
        "Ranking complete — %d/%d assets above minimum score (%.0f)",
        len(qualified), len(all_scores), cfg.min_score,
    )

    # Print top 10 to log
    log.info("\nTop 10 by score:")
    for s in all_scores[:10]:
        log.info("  %s", s.summary_line())

    # ── Step 8a: Stage 1 — Fast LLM triage ───────────────────────────────────
    log.info("\n[STEP 8/9] Stage 1 — Fast LLM analysis...")
    fast_analyzer = FastAnalyzer()

    if args.dry_run:
        log.info("DRY RUN — skipping LLM calls, using score-based selection")
        top_candidates = [s.ticker for s in all_scores[:cfg.fast_top_n]]
        market_observation = "Dry run — no LLM analysis performed"
        fast_raw = {}
    else:
        top_candidates, market_observation, fast_raw = fast_analyzer.analyze(
            scores=all_scores,
            indicators=indicators,
            performance_context=performance_context,
            regime_context=market_regime.context_text(),
        )

    log.info("Stage 1 selected %d candidates: %s", len(top_candidates), top_candidates)

    # ── Step 8b: Stage 2 — Deep LLM analysis ─────────────────────────────────
    deep_results: List[DeepAnalysisResult] = []

    if args.fast_only:
        log.info("--fast-only flag set — skipping deep analysis")
    else:
        log.info("\n[STEP 9/9] Stage 2 — Deep LLM analysis...")
        deep_analyzer = DeepAnalyzer()

        if args.dry_run:
            log.info("DRY RUN — generating score-based deep results")
            deep_results = _make_dry_run_results(top_candidates[:cfg.deep_top_n], scores_by_ticker, indicators)
        else:
            # Build per-asset past trade summaries
            past_summaries = {}
            for ticker in top_candidates[:cfg.deep_top_n]:
                ctx = tracker.get_asset_context(ticker)
                if ctx:
                    past_summaries[ticker] = ctx

            deep_results = deep_analyzer.analyze_candidates(
                candidate_tickers=top_candidates,
                scores=scores_by_ticker,
                indicators=indicators,
                strategy_results=strategy_results,
                performance_context=performance_context,
                past_trade_summaries=past_summaries,
                regime_context=market_regime.context_text(),
                calibrator=calibrator,
            )

    # ── Step 9: Write outputs ─────────────────────────────────────────────────
    log.info("\n[STEP 9/9] Writing reports and instruction files...")
    writer = ReportWriter()
    output_paths = writer.write_all(
        run_id=run_id,
        deep_results=deep_results,
        all_scores=all_scores,
        indicators=indicators,
        strategy_results=strategy_results,
        market_observation=market_observation,
        performance_summary=performance_context,
        market_regime=market_regime,
        calibration_result=calibration_result,
    )

    # ── Final summary ─────────────────────────────────────────────────────────
    approved = [r for r in deep_results if r.verdict == "APPROVE"]
    watched  = [r for r in deep_results if r.verdict == "WATCH"]

    log.info("\n" + "=" * 70)
    log.info("PIPELINE COMPLETE — Run ID: %s", run_id)
    log.info("  Assets scanned:    %d", len(all_scores))
    log.info("  Indicators ok:     %d", len(indicators))
    log.info("  Stage 1 selected:  %d candidates", len(top_candidates))
    log.info("  Deep analysed:     %d", len(deep_results))
    log.info("  APPROVED:          %d", len(approved))
    log.info("  WATCH:             %d", len(watched))
    log.info("  Markdown report:   %s", output_paths.get("markdown_report", "—"))
    log.info(
        "  Instruction files: %d written",
        len(output_paths.get("instruction_files", [])),
    )
    log.info("=" * 70)

    return {
        "run_id": run_id,
        "assets_scanned": len(all_scores),
        "approved": len(approved),
        "watched": len(watched),
        "top_candidates": top_candidates,
        "output_paths": output_paths,
    }


def _make_dry_run_results(
    tickers: List[str],
    scores: Dict[str, AssetScore],
    indicators: Dict[str, IndicatorSet],
) -> List[DeepAnalysisResult]:
    """
    Generate synthetic DeepAnalysisResult objects for dry-run mode.

    Uses scores and indicators to assign verdicts without LLM calls.
    """
    results = []
    for ticker in tickers:
        score = scores.get(ticker)
        ind   = indicators.get(ticker)
        if not score or not ind:
            continue

        result = DeepAnalysisResult(
            ticker=ticker,
            timestamp=datetime.now(timezone.utc).isoformat(),
            current_price=ind.current_price,
            rsi=ind.rsi,
            macd_signal=ind.macd_signal,
            trend_score=ind.trend_score,
            volume_ratio=ind.volume_ratio,
            composite_score=score.composite_score,
            adjusted_score=score.adjusted_score,
        )

        # Assign verdict based on score
        if score.adjusted_score >= 70 and score.has_valid_signal:
            result.verdict = "APPROVE"
        elif score.adjusted_score >= 50:
            result.verdict = "WATCH"
        else:
            result.verdict = "REJECT"

        result.direction             = score.direction.value
        result.confidence            = score.adjusted_score
        result.calibrated_confidence = score.adjusted_score
        result.primary_strategy      = score.best_strategy
        result.trade_thesis     = f"[DRY RUN] Score-based verdict: {score.adjusted_score:.1f}/100"
        result.reasoning_chain  = (
            f"Dry run verdict based on composite score {score.adjusted_score:.1f}. "
            f"Best strategy: {score.best_strategy}. "
            f"Trend score: {score.trend_score:.0f}/100."
            if score.trend_score else
            f"Dry run verdict based on composite score {score.adjusted_score:.1f}."
        )

        results.append(result)
    return results


# ── CLI entry point ────────────────────────────────────────────────────────────

def main() -> None:
    global log

    parser = argparse.ArgumentParser(
        description="AI Trader Research Engine — end-to-end market analysis pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Skip LLM calls and produce score-based output only",
    )
    parser.add_argument(
        "--fast-only",
        action="store_true",
        help="Run Stage 1 analysis only (no deep analysis)",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Force-refresh all market data (ignore cache)",
    )
    parser.add_argument(
        "--tickers",
        type=str,
        default=None,
        help="Comma-separated list of specific tickers (overrides watchlist)",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Console logging level (default: INFO)",
    )
    args = parser.parse_args()

    # Initialise logging before anything else
    cfg = get_config()
    setup_logging(log_dir=cfg.path("logs"), log_level=args.log_level)
    log = get_logger(__name__)

    try:
        result = run_pipeline(args)
        if "error" in result:
            sys.exit(1)
    except KeyboardInterrupt:
        log.info("\nPipeline interrupted by user")
        sys.exit(0)
    except Exception:
        log.critical("Unhandled exception in pipeline:\n%s", traceback.format_exc())
        sys.exit(2)


if __name__ == "__main__":
    main()
