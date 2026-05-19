"""
Report and instruction file writer.

Generates two types of output for each pipeline run:

1. Markdown report (human-readable)  — saved to reports/generated/
2. JSON instruction files (Pi-ready) — saved to outputs/instructions/
3. JSON run summary                  — single file with all results

The markdown report includes: executive summary, top recommendations,
full indicator tables, strategy signal breakdowns, and rejected assets.

The JSON instruction files follow the DeepAnalysisResult.to_instruction_dict()
schema and are designed to be directly consumed by the Raspberry Pi trading bot.
"""

import json
import os
from datetime import datetime, timezone
from typing import Dict, List, Optional

from core.config_loader import get_config
from core.logger import get_logger
from indicators.technical import IndicatorSet
from learning.confidence_calibrator import CalibrationResult
from llm.deep_analysis import DeepAnalysisResult
from market.regime_detector import MarketRegime
from scoring.scorer import AssetScore
from strategies.base import StrategySignal

log = get_logger(__name__)


class ReportWriter:
    """
    Writes all pipeline output files for a single research run.

    Usage::

        writer = ReportWriter()
        paths = writer.write_all(
            run_id, deep_results, all_scores, indicators, strategy_results,
            fast_market_obs, performance_summary
        )
    """

    def __init__(self) -> None:
        cfg = get_config()
        self._report_dir = cfg.path("reports")
        self._instr_dir  = cfg.path("instructions")
        os.makedirs(self._report_dir, exist_ok=True)
        os.makedirs(self._instr_dir,  exist_ok=True)

    def write_all(
        self,
        run_id: str,
        deep_results: List[DeepAnalysisResult],
        all_scores: List[AssetScore],
        indicators: Dict[str, IndicatorSet],
        strategy_results: Dict[str, List[StrategySignal]],
        market_observation: str = "",
        performance_summary: str = "",
        market_regime: Optional[MarketRegime] = None,
        calibration_result: Optional[CalibrationResult] = None,
    ) -> Dict[str, str]:
        """
        Write all output files for a pipeline run.

        Args:
            run_id:             Unique run identifier (e.g. timestamp string).
            deep_results:       Deep analysis results for top candidates.
            all_scores:         All scored assets (full ranked list).
            indicators:         Dict ticker → IndicatorSet.
            strategy_results:   Dict ticker → List[StrategySignal].
            market_observation: Stage 1 LLM market commentary.
            performance_summary: Historical performance text.

        Returns:
            Dict of output_type → file_path for all written files.
        """
        paths: Dict[str, str] = {}

        # ── Markdown report ───────────────────────────────────────────────────
        md_path = os.path.join(self._report_dir, f"report_{run_id}.md")
        md_content = self._build_markdown(
            run_id, deep_results, all_scores, indicators,
            strategy_results, market_observation, performance_summary,
            market_regime, calibration_result,
        )
        _write_file(md_path, md_content)
        paths["markdown_report"] = md_path
        log.info("Markdown report written: %s", md_path)

        # ── JSON instruction files (one per APPROVE/WATCH result) ─────────────
        approved_paths = []
        for result in deep_results:
            if result.verdict in ("APPROVE", "WATCH"):
                fname = f"instruction_{run_id}_{result.ticker}.json"
                fpath = os.path.join(self._instr_dir, fname)
                instr = result.to_instruction_dict()
                if market_regime is not None:
                    instr["market_regime"] = market_regime.to_dict()
                _write_json(fpath, instr)
                approved_paths.append(fpath)
                log.info("Instruction file written: %s", fpath)
        paths["instruction_files"] = approved_paths

        # ── JSON run summary (all results) ────────────────────────────────────
        summary_path = os.path.join(self._report_dir, f"summary_{run_id}.json")
        summary_data = self._build_summary_json(
            run_id, deep_results, all_scores, market_observation, performance_summary,
            market_regime, calibration_result,
        )
        _write_json(summary_path, summary_data)
        paths["run_summary"] = summary_path
        log.info("Run summary JSON written: %s", summary_path)

        return paths

    # ── Markdown builder ───────────────────────────────────────────────────────

    def _build_markdown(
        self,
        run_id: str,
        deep_results: List[DeepAnalysisResult],
        all_scores: List[AssetScore],
        indicators: Dict[str, IndicatorSet],
        strategy_results: Dict[str, List[StrategySignal]],
        market_observation: str,
        performance_summary: str,
        market_regime: Optional[MarketRegime] = None,
        calibration_result: Optional[CalibrationResult] = None,
    ) -> str:
        now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        approved = [r for r in deep_results if r.verdict == "APPROVE"]
        watched  = [r for r in deep_results if r.verdict == "WATCH"]
        rejected_deep = [r for r in deep_results if r.verdict == "REJECT"]

        parts = []

        # ── Header ────────────────────────────────────────────────────────────
        parts.append(f"# AI Trader Research Report")
        parts.append(f"\n**Run ID:** `{run_id}`  \n**Generated:** {now}  \n**Assets Scanned:** {len(all_scores)}")

        # ── Executive Summary ─────────────────────────────────────────────────
        parts.append("\n---\n## Executive Summary")
        parts.append(
            f"- **Total assets scanned:** {len(all_scores)}\n"
            f"- **Deep analysis candidates:** {len(deep_results)}\n"
            f"- **APPROVE:** {len(approved)}\n"
            f"- **WATCH:** {len(watched)}\n"
            f"- **REJECT (deep):** {len(rejected_deep)}"
        )

        if market_observation:
            parts.append(f"\n**Market Observation (Stage 1):**  \n> {market_observation}")

        # ── Market Regime ─────────────────────────────────────────────────────
        if market_regime is not None:
            regime = market_regime
            parts.append("\n---\n## Market Regime")
            parts.append(
                f"**Regime:** `{regime.regime_type}`  "
                f"**Confidence:** {regime.confidence:.0%}  "
                f"**Assets analysed:** {regime.assets_analysed}"
            )
            parts.append(
                f"\n| Metric | Value |\n|--------|-------|\n"
                f"| Uptrend breadth | {regime.uptrend_pct:.0f}% |\n"
                f"| Above SMA-200 | {regime.above_sma200_pct:.0f}% |\n"
                f"| MACD bullish | {regime.macd_bull_pct:.0f}% |\n"
                f"| High volatility | {regime.high_vol_pct:.0f}% |\n"
                + (f"| Median RSI | {regime.median_rsi:.1f} |\n" if regime.median_rsi else "")
                + (f"| Median volatility | {regime.median_volatility:.0f}% ann. |\n" if regime.median_volatility else "")
                + (f"| Median trend score | {regime.median_trend_score:.0f}/100 |" if regime.median_trend_score else "")
            )
            parts.append(f"\n> {regime.description}")
            if regime.weight_overrides:
                w = regime.weight_overrides
                parts.append(
                    f"\n**Active weight overrides for `{regime.regime_type}`:**  "
                    f"trend={w.get('trend',0):.0%} | "
                    f"momentum={w.get('momentum',0):.0%} | "
                    f"volatility={w.get('volatility',0):.0%} | "
                    f"signal_strength={w.get('signal_strength',0):.0%} | "
                    f"strategy_alignment={w.get('strategy_alignment',0):.0%}"
                )

        # ── Calibration ───────────────────────────────────────────────────────
        if calibration_result is not None:
            parts.append("\n---")
            parts.append(calibration_result.report_section())

        # ── Performance Context ───────────────────────────────────────────────
        if performance_summary:
            parts.append("\n---\n## Historical Performance Context")
            parts.append(f"```\n{performance_summary}\n```")

        # ── APPROVED Recommendations ──────────────────────────────────────────
        if approved:
            parts.append("\n---\n## ✅ APPROVED Recommendations")
            for r in sorted(approved, key=lambda x: x.confidence, reverse=True):
                parts.append(self._format_deep_result(r, indicators.get(r.ticker), strategy_results.get(r.ticker, [])))

        # ── WATCH List ────────────────────────────────────────────────────────
        if watched:
            parts.append("\n---\n## 👁 WATCH List")
            for r in sorted(watched, key=lambda x: x.confidence, reverse=True):
                parts.append(self._format_deep_result(r, indicators.get(r.ticker), strategy_results.get(r.ticker, []), compact=True))

        # ── Rejected (deep analysis) ──────────────────────────────────────────
        if rejected_deep:
            parts.append("\n---\n## ❌ Rejected (Deep Analysis)")
            rows = ["| Ticker | Confidence | Reason |", "|--------|-----------|--------|"]
            for r in rejected_deep:
                reason = r.trade_thesis[:60] if r.trade_thesis else "—"
                rows.append(f"| {r.ticker} | {r.confidence:.0f} | {reason} |")
            parts.append("\n".join(rows))

        # ── Full Score Rankings ───────────────────────────────────────────────
        parts.append("\n---\n## Full Asset Rankings")
        parts.append(self._format_score_table(all_scores, indicators))

        # ── Footer ────────────────────────────────────────────────────────────
        parts.append(f"\n---\n*Generated by AI Trader Research Engine | Run: {run_id}*")

        return "\n\n".join(parts)

    def _format_deep_result(
        self,
        r: DeepAnalysisResult,
        ind: Optional[IndicatorSet],
        signals: List[StrategySignal],
        compact: bool = False,
    ) -> str:
        lines = []
        price_str = f"${r.current_price:.4f}" if r.current_price else "N/A"
        conf_str  = f"{r.confidence:.0f}/100"

        cal_str = (
            f"  |  Calibrated: {r.calibrated_confidence:.0f}"
            if r.calibration_applied else ""
        )
        lines.append(f"\n### {r.ticker}  |  {r.verdict}  |  {r.direction}  |  Confidence: {conf_str}{cal_str}")
        lines.append(f"**Price:** {price_str}  |  **Strategy:** {r.primary_strategy}  |  **Score:** {r.adjusted_score:.1f}/100")

        if r.trade_thesis:
            lines.append(f"\n**Trade Thesis:**  \n{r.trade_thesis}")

        if not compact:
            if r.reasoning_chain:
                lines.append(f"\n**Reasoning:**  \n{r.reasoning_chain}")

            if r.key_strengths:
                lines.append("\n**Key Strengths:**")
                for s in r.key_strengths:
                    lines.append(f"- {s}")

            if r.key_risks:
                lines.append("\n**Key Risks:**")
                for s in r.key_risks:
                    lines.append(f"- {s}")

            if r.invalidation_conditions:
                lines.append("\n**Invalidation Conditions:**")
                for s in r.invalidation_conditions:
                    lines.append(f"- {s}")

            if r.monitoring_conditions:
                lines.append("\n**Monitor For:**")
                for s in r.monitoring_conditions:
                    lines.append(f"- {s}")

            if r.volatility_notes:
                lines.append(f"\n**Volatility Notes:** {r.volatility_notes}")

            if r.timing_assessment:
                lines.append(f"\n**Timing:** {r.timing_assessment}")

            # Indicator snapshot
            if ind:
                rsi_s   = f"{ind.rsi:.1f}"          if ind.rsi          is not None else "N/A"
                trend_s = f"{ind.trend_score:.0f}"  if ind.trend_score  is not None else "N/A"
                vol_s   = f"{ind.volume_ratio:.1f}" if ind.volume_ratio is not None else "N/A"
                mom_s   = f"{ind.momentum_10:+.1f}" if ind.momentum_10  is not None else "N/A"
                macd_s  = "Bull" if ind.macd_signal else "Bear"
                lines.append("\n**Indicator Snapshot:**")
                lines.append(
                    f"```\n"
                    f"RSI: {rsi_s} | MACD: {macd_s} | Trend: {trend_s}/100 | "
                    f"Vol: {vol_s}x | Momentum: {mom_s}%"
                    f"\n```"
                )

            # Strategy signals table
            if signals:
                lines.append("\n**Strategy Signals:**")
                rows = ["| Strategy | Score | Direction | Valid |", "|----------|-------|-----------|-------|"]
                for sig in sorted(signals, key=lambda s: s.score, reverse=True):
                    rows.append(
                        f"| {sig.strategy_name} | {sig.score:.0f} | {sig.direction.value} | {'✓' if sig.is_valid_signal else '—'} |"
                    )
                lines.append("\n".join(rows))

        return "\n".join(lines)

    def _format_score_table(
        self,
        scores: List[AssetScore],
        indicators: Dict[str, IndicatorSet],
    ) -> str:
        """Format all scored assets as a markdown table."""
        header = (
            "| # | Ticker | Score | Direction | Strategy | RSI | MACD | Trend | Volume | Valid? |"
        )
        sep = (
            "|---|--------|-------|-----------|----------|-----|------|-------|--------|--------|"
        )
        rows = [header, sep]

        for i, s in enumerate(scores, 1):
            ind = indicators.get(s.ticker)
            rsi   = f"{ind.rsi:.0f}"     if ind and ind.rsi       else "—"
            macd  = "Bull"               if ind and ind.macd_signal else "Bear"
            trend = f"{ind.trend_score:.0f}" if ind and ind.trend_score else "—"
            vol   = f"{ind.volume_ratio:.1f}x" if ind and ind.volume_ratio else "—"
            valid = "✓" if s.has_valid_signal else "—"

            rows.append(
                f"| {i} | {s.ticker} | {s.adjusted_score:.1f} | {s.direction.value} | "
                f"{s.best_strategy[:20]} | {rsi} | {macd} | {trend} | {vol} | {valid} |"
            )

        return "\n".join(rows)

    # ── JSON summary builder ───────────────────────────────────────────────────

    def _build_summary_json(
        self,
        run_id: str,
        deep_results: List[DeepAnalysisResult],
        all_scores: List[AssetScore],
        market_observation: str,
        performance_summary: str,
        market_regime: Optional[MarketRegime] = None,
        calibration_result: Optional[CalibrationResult] = None,
    ) -> dict:
        summary: dict = {
            "run_id": run_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "assets_scanned": len(all_scores),
            "deep_analysis_count": len(deep_results),
            "market_observation": market_observation,
            "performance_context": performance_summary,
        }
        if market_regime is not None:
            summary["market_regime"] = market_regime.to_dict()
        if calibration_result is not None:
            summary["confidence_calibration"] = {
                "active": calibration_result.is_calibrated,
                "total_samples": calibration_result.total_samples,
                "mean_calibration_error": round(calibration_result.mean_calibration_error, 3),
                "recommended_approve_threshold": calibration_result.recommended_approve_threshold,
                "note": calibration_result.calibration_note,
            }
        summary["results"] = [r.to_instruction_dict() for r in deep_results]
        summary["full_rankings"] = [
            {
                "ticker": s.ticker,
                "score": round(s.adjusted_score, 1),
                "direction": s.direction.value,
                "strategy": s.best_strategy,
                "valid_signal": s.has_valid_signal,
            }
            for s in all_scores
        ]
        return summary


# ── File I/O helpers ───────────────────────────────────────────────────────────

def _write_file(path: str, content: str) -> None:
    try:
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(content)
    except OSError as exc:
        log.error("Failed to write file %s: %s", path, exc)


def _write_json(path: str, data: dict) -> None:
    try:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, default=str)
    except (OSError, TypeError) as exc:
        log.error("Failed to write JSON file %s: %s", path, exc)
