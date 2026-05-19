"""
Stage 1 — Fast Broad Analysis.

Uses the FAST_MODEL to rapidly triage all scored assets, identify the top
candidates for deep analysis, and flag any interesting market observations.

The fast model works from compact summary lines (not full indicator dumps)
to maximise speed and throughput.
"""

import json
from typing import Dict, List, Optional, Tuple

from core.config_loader import get_config
from core.logger import get_logger
from core.ollama_client import OllamaClient, OllamaError
from indicators.technical import IndicatorSet
from llm.prompt_builder import build_fast_analysis_prompt
from scoring.scorer import AssetScore

log = get_logger(__name__)

FAST_SYSTEM_PROMPT = (
    "You are a quantitative trading research assistant. "
    "Be concise, data-driven, and always respond with valid JSON only. "
    "No explanations outside the JSON structure."
)


class FastAnalyzer:
    """
    Runs Stage 1 LLM analysis across all scored assets.

    Converts AssetScore objects into compact summary lines, sends them to the
    fast model in a single prompt, and parses the response to obtain the
    shortlist of candidates for deep analysis.
    """

    def __init__(self, client: Optional[OllamaClient] = None) -> None:
        self._cfg = get_config()
        self._client = client or OllamaClient()

    def analyze(
        self,
        scores: List[AssetScore],
        indicators: Dict[str, IndicatorSet],
        performance_context: str = "",
        regime_context: str = "",
    ) -> Tuple[List[str], str, dict]:
        """
        Run Stage 1 analysis.

        Args:
            scores:               All scored assets (sorted best-first).
            indicators:           Dict ticker → IndicatorSet.
            performance_context:  Historical performance summary from learning module.

        Returns:
            Tuple of:
              - top_candidates: list of ticker strings the LLM selected
              - market_observation: string with the LLM's market commentary
              - raw_response: full parsed response dict (for logging)
        """
        cfg = self._cfg
        model = cfg.fast_model

        # Only send the top N to the fast model (already sorted by scorer)
        candidates = scores[:cfg.fast_top_n * 2]  # send extra to give LLM choice

        if not candidates:
            log.warning("No candidates to send to fast analysis")
            return [], "", {}

        # Build compact summary lines
        summary_lines = [
            self._format_summary_line(s, indicators.get(s.ticker))
            for s in candidates
        ]

        prompt = build_fast_analysis_prompt(summary_lines, performance_context, regime_context)

        log.info(
            "Stage 1 fast analysis — model=%s  assets=%d",
            model,
            len(candidates),
        )

        try:
            raw_text = self._client.generate(
                model=model,
                prompt=prompt,
                temperature=cfg.fast_temperature,
                system=FAST_SYSTEM_PROMPT,
            )
        except OllamaError as exc:
            log.error("Stage 1 Ollama error: %s", exc)
            # Graceful degradation: fall back to top-N by score alone
            top_n = [s.ticker for s in scores[:cfg.fast_top_n]]
            log.warning("Falling back to score-based selection: %s", top_n)
            return top_n, "LLM unavailable — score-based fallback used", {}

        parsed = self._client.extract_json(raw_text)
        if not parsed:
            log.warning(
                "Stage 1 JSON parse failed — raw response (first 500): %s",
                raw_text[:500],
            )
            top_n = [s.ticker for s in scores[:cfg.fast_top_n]]
            return top_n, "LLM response parse error — score-based fallback", {}

        top_candidates = parsed.get("top_candidates", [])
        market_obs = parsed.get("market_observations", "")
        rejected = parsed.get("rejected", [])

        # Validate: ensure all returned tickers exist in our data
        valid_tickers = {s.ticker for s in scores}
        top_candidates = [t for t in top_candidates if t in valid_tickers]

        # If LLM returned too few, pad with score-based candidates
        if len(top_candidates) < cfg.deep_top_n:
            existing = set(top_candidates)
            for s in scores:
                if s.ticker not in existing and len(top_candidates) >= cfg.fast_top_n:
                    break
                if s.ticker not in existing:
                    top_candidates.append(s.ticker)
                    existing.add(s.ticker)

        log.info(
            "Stage 1 complete — LLM selected %d candidates, rejected %d, market_obs=%s",
            len(top_candidates),
            len(rejected),
            f"'{market_obs[:80]}...'" if len(market_obs) > 80 else f"'{market_obs}'",
        )

        return top_candidates, market_obs, parsed

    @staticmethod
    def _format_summary_line(score: AssetScore, ind: Optional[IndicatorSet]) -> str:
        """
        Build a compact one-line summary for the fast model prompt.

        Format: TICKER | score | dir | strategy | RSI | MACD | Trend | Volume | Mom
        """
        rsi   = f"{ind.rsi:.0f}"    if ind and ind.rsi        else "N/A"
        macd  = "Bull" if (ind and ind.macd_signal)           else "Bear"
        trend = f"{ind.trend_score:.0f}" if ind and ind.trend_score else "N/A"
        vol   = f"{ind.volume_ratio:.1f}x" if ind and ind.volume_ratio else "N/A"
        mom   = f"{ind.momentum_10:+.1f}%" if ind and ind.momentum_10 is not None else "N/A"
        valid = "*" if score.has_valid_signal else " "

        return (
            f"{valid}{score.ticker:<10} | "
            f"score={score.adjusted_score:5.1f} | "
            f"{score.direction.value:<5} | "
            f"{score.best_strategy:<22} | "
            f"RSI={rsi:<5} | MACD={macd:<4} | "
            f"Trend={trend:<5} | Vol={vol:<6} | Mom={mom}"
        )
