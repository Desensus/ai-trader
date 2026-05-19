"""
Stage 2 — Deep Reasoning Analysis.

Uses the DEEP_MODEL to conduct thorough per-asset analysis on the shortlist
of top candidates selected by Stage 1.  Produces structured JSON verdicts
(APPROVE / WATCH / REJECT) with full reasoning chains.

The deep analysis results are the primary input for report and instruction
file generation.
"""

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Optional

from core.config_loader import get_config
from core.logger import get_logger
from core.ollama_client import OllamaClient, OllamaError
from indicators.technical import IndicatorSet
from llm.prompt_builder import build_deep_analysis_prompt, build_summary_prompt
from scoring.scorer import AssetScore
from strategies.base import StrategySignal

# Imported lazily to avoid circular imports; typed here for annotations
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from learning.confidence_calibrator import ConfidenceCalibrator
    from market.regime_detector import MarketRegime

log = get_logger(__name__)

DEEP_SYSTEM_PROMPT = (
    "You are a senior quantitative trading analyst with deep expertise in "
    "technical analysis, risk management, and market microstructure. "
    "Think carefully and reason step by step. "
    "Always respond with valid JSON only — no text outside the JSON structure."
)


@dataclass
class DeepAnalysisResult:
    """
    Structured output from Stage 2 deep analysis for a single asset.

    Fields map directly to the JSON instruction file schema for Raspberry Pi
    consumption.
    """

    ticker: str = ""
    timestamp: str = ""
    verdict: str = "REJECT"             # APPROVE | WATCH | REJECT
    direction: str = "FLAT"
    confidence: float = 0.0             # 0-100
    trade_thesis: str = ""
    primary_strategy: str = ""
    key_strengths: List[str] = field(default_factory=list)
    key_risks: List[str] = field(default_factory=list)
    invalidation_conditions: List[str] = field(default_factory=list)
    monitoring_conditions: List[str] = field(default_factory=list)
    volatility_notes: str = ""
    timing_assessment: str = ""
    reasoning_chain: str = ""
    suggested_position_notes: str = ""

    # Indicator snapshot (populated from IndicatorSet)
    current_price: Optional[float] = None
    rsi: Optional[float] = None
    macd_signal: bool = False
    trend_score: Optional[float] = None
    volume_ratio: Optional[float] = None
    composite_score: float = 0.0
    adjusted_score: float = 0.0

    # Confidence after empirical calibration (same as confidence if calibration inactive)
    calibrated_confidence: float = 0.0
    calibration_applied: bool = False

    # Error handling
    llm_parse_error: bool = False
    raw_response: str = ""

    def to_instruction_dict(self) -> dict:
        """
        Serialise to the JSON instruction file schema for Raspberry Pi.

        This is the canonical output format consumed by the trading bot.
        """
        return {
            "schema_version": "v2",
            "timestamp": self.timestamp,
            "asset": self.ticker,
            "direction": self.direction,
            "verdict": self.verdict,
            "confidence_score": round(self.confidence, 1),
            "calibrated_confidence": round(self.calibrated_confidence, 1),
            "calibration_applied": self.calibration_applied,
            "strategy_selected": self.primary_strategy,
            "trade_thesis": self.trade_thesis,
            "reasoning_summary": self.reasoning_chain,
            "key_strengths": self.key_strengths,
            "key_risks": self.key_risks,
            "invalidation_conditions": self.invalidation_conditions,
            "monitoring_conditions": self.monitoring_conditions,
            "volatility_notes": self.volatility_notes,
            "timing": self.timing_assessment,
            "position_notes": self.suggested_position_notes,
            "indicators": {
                "current_price": self.current_price,
                "rsi": self.rsi,
                "macd_bullish": self.macd_signal,
                "trend_score": self.trend_score,
                "volume_ratio": self.volume_ratio,
                "composite_score": round(self.composite_score, 1),
                "adjusted_score": round(self.adjusted_score, 1),
            },
        }


class DeepAnalyzer:
    """
    Runs Stage 2 deep LLM reasoning on shortlisted candidates.

    Each candidate is analysed individually (separate prompt) to give the
    deep model full context without diluting attention across assets.
    """

    def __init__(self, client: Optional[OllamaClient] = None) -> None:
        self._cfg = get_config()
        self._client = client or OllamaClient()

    def analyze_candidates(
        self,
        candidate_tickers: List[str],
        scores: Dict[str, AssetScore],
        indicators: Dict[str, IndicatorSet],
        strategy_results: Dict[str, List[StrategySignal]],
        performance_context: str = "",
        past_trade_summaries: Optional[Dict[str, str]] = None,
        regime_context: str = "",
        calibrator: Optional["ConfidenceCalibrator"] = None,
    ) -> List[DeepAnalysisResult]:
        """
        Run Stage 2 analysis on all shortlisted candidates.

        Args:
            candidate_tickers:     Tickers selected by Stage 1.
            scores:                Dict ticker → AssetScore.
            indicators:            Dict ticker → IndicatorSet.
            strategy_results:      Dict ticker → List[StrategySignal].
            performance_context:   Historical strategy performance summary.
            past_trade_summaries:  Dict ticker → past trade text summary.

        Returns:
            List of DeepAnalysisResult objects (one per candidate).
        """
        cfg = self._cfg
        model = cfg.deep_model
        results: List[DeepAnalysisResult] = []
        total = min(len(candidate_tickers), cfg.deep_top_n)

        log.info(
            "Stage 2 deep analysis — model=%s  candidates=%d  analysing top %d",
            model, len(candidate_tickers), total,
        )

        for i, ticker in enumerate(candidate_tickers[:total], 1):
            ind = indicators.get(ticker)
            score = scores.get(ticker)
            signals = strategy_results.get(ticker, [])

            if ind is None or score is None:
                log.warning("Missing data for candidate %s — skipping", ticker)
                continue

            past_trades = (past_trade_summaries or {}).get(ticker, "")

            log.info("  Analysing %s (%d/%d)...", ticker, i, total)
            result = self._analyze_one(
                ticker, ind, score, signals,
                model, performance_context, past_trades,
                regime_context, calibrator,
            )
            results.append(result)
            log.info("  %s → verdict=%s  confidence=%.0f",
                     ticker, result.verdict, result.confidence)

        approved = [r for r in results if r.verdict == "APPROVE"]
        watched  = [r for r in results if r.verdict == "WATCH"]
        rejected = [r for r in results if r.verdict == "REJECT"]
        log.info(
            "Stage 2 complete — APPROVE=%d  WATCH=%d  REJECT=%d",
            len(approved), len(watched), len(rejected),
        )
        return results

    def _analyze_one(
        self,
        ticker: str,
        ind: IndicatorSet,
        score: AssetScore,
        signals: List[StrategySignal],
        model: str,
        performance_context: str,
        past_trades: str,
        regime_context: str = "",
        calibrator: Optional["ConfidenceCalibrator"] = None,
    ) -> DeepAnalysisResult:
        """Run deep analysis on a single asset."""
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

        prompt = build_deep_analysis_prompt(
            ticker, ind, score, signals,
            performance_context, past_trades, regime_context,
        )

        try:
            raw_text = self._client.generate(
                model=model,
                prompt=prompt,
                temperature=self._cfg.deep_temperature,
                system=DEEP_SYSTEM_PROMPT,
            )
            result.raw_response = raw_text
        except OllamaError as exc:
            log.error("Stage 2 Ollama error for %s: %s", ticker, exc)
            result.verdict = "REJECT"
            result.trade_thesis = f"LLM analysis failed: {exc}"
            result.llm_parse_error = True
            return result

        parsed = self._client.extract_json(raw_text)
        if not parsed:
            log.warning("Stage 2 JSON parse failed for %s", ticker)
            result.llm_parse_error = True
            # Fallback: populate from our own score data
            result.verdict = "WATCH" if score.adjusted_score >= 60 else "REJECT"
            result.trade_thesis = "LLM parse error — score-based verdict assigned"
            result.primary_strategy = score.best_strategy
            result.direction = score.direction.value
            result.confidence = score.adjusted_score
            result.calibrated_confidence = score.adjusted_score
            return result

        # Map parsed fields onto result
        result.verdict                 = parsed.get("verdict", "REJECT")
        result.direction               = parsed.get("direction", "FLAT")
        result.confidence              = float(parsed.get("confidence", 0))

        # Apply confidence calibration if a calibrator was provided
        if calibrator is not None:
            raw_conf = result.confidence
            result.calibrated_confidence = calibrator.calibrate(raw_conf)
            result.calibration_applied = (result.calibrated_confidence != raw_conf)
        else:
            result.calibrated_confidence = result.confidence
        result.trade_thesis            = parsed.get("trade_thesis", "")
        result.primary_strategy        = parsed.get("primary_strategy", score.best_strategy)
        result.key_strengths           = parsed.get("key_strengths", [])
        result.key_risks               = parsed.get("key_risks", [])
        result.invalidation_conditions = parsed.get("invalidation_conditions", [])
        result.monitoring_conditions   = parsed.get("monitoring_conditions", [])
        result.volatility_notes        = parsed.get("volatility_notes", "")
        result.timing_assessment       = parsed.get("timing_assessment", "")
        result.reasoning_chain         = parsed.get("reasoning_chain", "")
        result.suggested_position_notes = parsed.get("suggested_position_notes", "")

        # Validate verdict values
        if result.verdict not in ("APPROVE", "WATCH", "REJECT"):
            log.warning("%s: invalid verdict '%s' — defaulting to WATCH", ticker, result.verdict)
            result.verdict = "WATCH"

        return result
