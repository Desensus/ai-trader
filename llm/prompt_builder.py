"""
Prompt construction for the two-stage LLM pipeline.

Builds structured, information-dense prompts that give the LLM exactly the
data it needs to reason about trading opportunities — no more, no less.
Prompts are designed to be model-agnostic and work with any instruction-tuned
Ollama model.
"""

from typing import Dict, List, Optional

from indicators.technical import IndicatorSet
from scoring.scorer import AssetScore
from strategies.base import StrategySignal


def build_fast_analysis_prompt(
    asset_summaries: List[str],
    performance_context: str = "",
    regime_context: str = "",
) -> str:
    """
    Build a Stage 1 (fast, broad) analysis prompt for the small model.

    The fast model receives a compact summary table of all candidate assets
    and must quickly rank them, identify the most promising setups, and flag
    anything worth deep analysis.

    Args:
        asset_summaries: List of one-line asset summaries (ticker + key indicators).
        performance_context: Optional paragraph summarising historical strategy
                             performance from the learning module.

    Returns:
        Formatted prompt string.
    """
    assets_block = "\n".join(asset_summaries)
    perf_block = (
        f"\n## Historical Performance Context\n{performance_context}\n"
        if performance_context
        else ""
    )
    regime_block = (
        f"\n## Current Market Regime\n{regime_context}\n"
        if regime_context
        else ""
    )

    return f"""You are a quantitative market analyst performing rapid triage of trading opportunities.

Your task is to review the following asset opportunity scores and indicators, then identify the TOP candidates for deeper analysis.

{regime_block}{perf_block}
## Asset Opportunity Table
(Format: TICKER | Score | Direction | Strategy | RSI | MACD | Trend | Volume | Momentum)

{assets_block}

## Your Task
1. Review all assets above.
2. Identify the 5-8 BEST opportunities based on score, signal alignment, and strategy quality.
3. Identify any assets that are clearly NOT worth analyzing further (explain why briefly).
4. Note any interesting patterns or market conditions you observe across the asset list.
5. Output your response in this exact JSON format:

{{
  "top_candidates": ["TICKER1", "TICKER2", "TICKER3"],
  "rejected": [{{"ticker": "TICKER", "reason": "brief reason"}}],
  "market_observations": "2-3 sentences about overall market conditions seen in this data",
  "fast_analysis_confidence": "high/medium/low",
  "notes": "any other important observations"
}}

Be concise and data-driven. Prioritise assets with multiple confirming signals and strong trend alignment."""


def build_deep_analysis_prompt(
    ticker: str,
    ind: IndicatorSet,
    score: AssetScore,
    signals: List[StrategySignal],
    performance_context: str = "",
    similar_past_trades: str = "",
    regime_context: str = "",
) -> str:
    """
    Build a Stage 2 (deep reasoning) prompt for a single top-ranked asset.

    The deep model receives full indicator data, all strategy signals, and
    historical context to produce a thorough reasoning chain and structured
    recommendation.

    Args:
        ticker:               Asset symbol.
        ind:                  Full IndicatorSet for this asset.
        score:                AssetScore with composite and sub-scores.
        signals:              All StrategySignal objects for this asset.
        performance_context:  Historical strategy performance summary.
        similar_past_trades:  Summary of past trades on this asset, if any.

    Returns:
        Formatted deep analysis prompt string.
    """
    # Build indicator summary
    indicator_block = _format_indicators(ind)

    # Build strategy signals block
    strategy_block = _format_strategy_signals(signals)

    # Context blocks
    regime_block = (
        f"\n## Current Market Regime\n{regime_context}\n"
        if regime_context
        else ""
    )
    perf_block = (
        f"\n## Historical Strategy Performance\n{performance_context}\n"
        if performance_context
        else ""
    )
    past_trades_block = (
        f"\n## Past Trades on {ticker}\n{similar_past_trades}\n"
        if similar_past_trades
        else ""
    )

    price_str = f"{ind.current_price:.4f}" if ind.current_price is not None else "N/A"

    return f"""You are a senior quantitative trading analyst performing deep due diligence on a potential trading opportunity.

Asset: {ticker}
Current Price: ${price_str}
Composite Score: {score.composite_score:.1f}/100
Adjusted Score: {score.adjusted_score:.1f}/100
Direction: {score.direction.value}
Best Strategy Match: {score.best_strategy}

{regime_block}{perf_block}{past_trades_block}

## Technical Indicators
{indicator_block}

## Strategy Signals
{strategy_block}

## Sub-Scores
- Trend:              {score.trend_score:.1f}/100
- Momentum:           {score.momentum_score:.1f}/100
- Volatility Quality: {score.volatility_score:.1f}/100
- Signal Strength:    {score.signal_strength_score:.1f}/100
- Strategy Alignment: {score.strategy_alignment_score:.1f}/100

## Your Task
Perform deep analysis of this opportunity. Think step by step through:

1. **Setup Quality**: Is this a genuinely strong setup or are there hidden weaknesses? What makes this compelling or concerning?

2. **Strategy Fit**: Which strategy best fits current conditions for {ticker}? Why? Are there conflicts between strategies?

3. **Risk Assessment**: What are the primary risks? What could invalidate this trade? What's the downside scenario?

4. **Reward/Risk Evaluation**: Is the potential upside justified given the risks?

5. **Timing**: Is now the right time to enter, or should monitoring continue?

6. **Final Verdict**: APPROVE, WATCH, or REJECT this opportunity.

Respond in this exact JSON format:
{{
  "ticker": "{ticker}",
  "verdict": "APPROVE|WATCH|REJECT",
  "direction": "LONG|SHORT|FLAT",
  "confidence": 0-100,
  "trade_thesis": "2-3 sentence summary of why this setup works",
  "primary_strategy": "strategy name",
  "key_strengths": ["strength1", "strength2", "strength3"],
  "key_risks": ["risk1", "risk2"],
  "invalidation_conditions": ["condition1", "condition2"],
  "monitoring_conditions": ["what to watch for after entry"],
  "volatility_notes": "assessment of current volatility context",
  "timing_assessment": "now/watch/wait - brief explanation",
  "reasoning_chain": "detailed step-by-step reasoning (3-5 sentences)",
  "suggested_position_notes": "sizing/caution notes (no specific $ amounts)"
}}

Be thorough but precise. Your analysis will be used directly by a trading bot."""


def build_summary_prompt(
    approved_tickers: List[str],
    all_scores: List[AssetScore],
    market_observation: str = "",
) -> str:
    """
    Build a final summary prompt to rank and compare approved opportunities.

    Args:
        approved_tickers:   List of APPROVE-verdict tickers from deep analysis.
        all_scores:         All scored assets (for context).
        market_observation: Stage 1 market observation text.

    Returns:
        Formatted prompt string.
    """
    approved_block = "\n".join(
        f"- {t}" for t in approved_tickers
    ) or "None approved"

    return f"""You are a portfolio risk manager reviewing today's approved trading opportunities.

## Market Context
{market_observation or 'No market observation available.'}

## Approved Opportunities
{approved_block}

## Total Assets Scanned
{len(all_scores)} assets evaluated today.

## Your Task
1. Rank the approved opportunities from HIGHEST to LOWEST priority.
2. Identify if any approved opportunities are in the same sector/correlated (concentration risk).
3. Provide a one-sentence executive summary of today's overall market opportunity landscape.

Respond in JSON:
{{
  "ranked_opportunities": ["TICKER1", "TICKER2"],
  "concentration_warnings": ["warning if any"],
  "executive_summary": "one sentence",
  "overall_market_bias": "bullish/bearish/neutral/mixed"
}}"""


# ── Formatting helpers ─────────────────────────────────────────────────────────

def _format_indicators(ind: IndicatorSet) -> str:
    """Format an IndicatorSet into a readable text block for LLM prompts."""
    lines = []

    def f(label: str, value, fmt: str = ".2f", suffix: str = "") -> None:
        if value is not None:
            try:
                lines.append(f"  {label:<30} {value:{fmt}}{suffix}")
            except (TypeError, ValueError):
                lines.append(f"  {label:<30} {value}{suffix}")
        else:
            lines.append(f"  {label:<30} N/A")

    def b(label: str, value: bool) -> None:
        lines.append(f"  {label:<30} {'YES ✓' if value else 'NO'}")

    lines.append("Price & Returns:")
    f("  Current Price",      ind.current_price, ".4f", " USD")
    f("  1-day change",       ind.price_change_1d,  ".2f", "%")
    f("  5-day change",       ind.price_change_5d,  ".2f", "%")
    f("  20-day change",      ind.price_change_20d, ".2f", "%")

    lines.append("\nRSI:")
    f("  RSI (14)",           ind.rsi, ".1f")
    b("  Oversold (<30)",     ind.rsi_oversold)
    b("  Overbought (>70)",   ind.rsi_overbought)
    b("  Bullish signal",     ind.rsi_signal)

    lines.append("\nMACD:")
    f("  MACD line",          ind.macd_line, ".4f")
    f("  Signal line",        ind.macd_signal_line, ".4f")
    f("  Histogram",          ind.macd_histogram, ".4f")
    b("  Bullish crossover",  ind.macd_signal)
    b("  Histogram expanding",ind.macd_bullish)

    lines.append("\nMoving Averages:")
    f("  EMA-short",          ind.ema_short, ".4f")
    f("  EMA-medium",         ind.ema_medium, ".4f")
    f("  EMA-long",           ind.ema_long, ".4f")
    f("  SMA-200",            ind.sma_long, ".4f")
    b("  Price > EMA-short",  ind.price_above_ema_short)
    b("  Price > EMA-medium", ind.price_above_ema_medium)
    b("  Price > EMA-long",   ind.price_above_ema_long)
    b("  Price > SMA-200",    ind.price_above_sma_long)
    b("  Golden cross",       ind.golden_cross)
    b("  Death cross",        ind.death_cross)

    lines.append("\nVolatility:")
    f("  ATR",                ind.atr, ".4f")
    f("  ATR % of price",     ind.atr_pct, ".2f", "%")
    f("  20d volatility",     ind.volatility_20d, ".1f", "% annualised")
    b("  High volatility",    ind.high_volatility)
    b("  Low volatility",     ind.low_volatility)

    lines.append("\nBollinger Bands:")
    f("  Upper band",         ind.bb_upper, ".4f")
    f("  Middle band",        ind.bb_middle, ".4f")
    f("  Lower band",         ind.bb_lower, ".4f")
    f("  %B position",        ind.bb_pct_b, ".2f")
    f("  Band width",         ind.bb_width, ".4f")
    b("  Near lower band",    ind.near_bb_lower)
    b("  Near upper band",    ind.near_bb_upper)
    b("  BB squeeze",         ind.bb_squeeze)

    lines.append("\nMomentum & Volume:")
    f("  10-period momentum", ind.momentum_10, ".2f", "%")
    f("  Volume ratio",       ind.volume_ratio, ".2f", "x avg")
    b("  High volume",        ind.high_volume)
    b("  Low volume",         ind.low_volume)

    lines.append("\nTrend:")
    f("  Trend score",        ind.trend_score, ".1f", "/100")
    b("  Uptrend",            ind.uptrend)
    b("  Downtrend",          ind.downtrend)
    b("  Sideways",           ind.sideways)

    lines.append("\nSignal Count:")
    lines.append(f"  {'Bullish signals':<30} {ind.raw_bullish_signals}")
    lines.append(f"  {'Bearish signals':<30} {ind.raw_bearish_signals}")

    return "\n".join(lines)


def _format_strategy_signals(signals: List[StrategySignal]) -> str:
    """Format a list of StrategySignals into a readable text block."""
    if not signals:
        return "  No strategy signals available."
    lines = []
    for sig in sorted(signals, key=lambda s: s.score, reverse=True):
        lines.append(
            f"\n  [{sig.strategy_name}]  "
            f"Score={sig.score:.1f}  "
            f"Dir={sig.direction.value}  "
            f"Valid={'YES' if sig.is_valid_signal else 'no'}"
        )
        if sig.conditions_met:
            lines.append(f"    Signals met:   {'; '.join(sig.conditions_met[:3])}")
        if sig.conditions_missed:
            lines.append(f"    Signals missed: {'; '.join(sig.conditions_missed[:2])}")
        if sig.entry_rationale:
            lines.append(f"    Rationale:     {sig.entry_rationale[:100]}")
    return "\n".join(lines)
