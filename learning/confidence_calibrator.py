"""
Confidence Calibration.

Tracks whether the LLM's stated confidence scores (0-100) correlate with
actual trade outcomes.  Identifies over-confidence or under-confidence
patterns and applies an empirical adjustment to future confidence outputs.

Algorithm:
  1. Bucket historical trades by the confidence stated at recommendation time.
     This requires the 'recommendation_confidence' field in TradeOutcome,
     which is populated when the Pi reports back its outcome JSON.
  2. Compute actual win rate per bucket.
  3. Compare actual win rate to stated confidence (treated as P(win)).
  4. If mean absolute calibration error exceeds ERROR_THRESHOLD (15%),
     blend the raw confidence toward the empirical win rate.
  5. Recommend a revised APPROVE threshold based on which confidence level
     actually produces >50% win rates in the historical data.

With fewer than MIN_SAMPLES qualifying trades, calibration is disabled and
raw confidence passes through unchanged.

Example:
  If the model states confidence=82 but only 48% of such trades win, the
  calibrator returns ~58 (blended toward 48, weighted by sample size).
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from core.logger import get_logger
from learning.feedback_store import FeedbackStore, TradeOutcome

log = get_logger(__name__)

MIN_SAMPLES = 10       # trades needed before any calibration is applied
ERROR_THRESHOLD = 0.15  # mean abs error above which we apply adjustment

# Bins: (lower_inclusive, upper_exclusive, midpoint, label)
_BINS: List[Tuple[float, float, float, str]] = [
    (0,   20,  10,  "0-20"),
    (20,  40,  30,  "20-40"),
    (40,  60,  50,  "40-60"),
    (60,  80,  70,  "60-80"),
    (80, 101,  90,  "80-100"),
]


@dataclass
class BinStats:
    """Statistics for one confidence bucket."""

    label: str
    midpoint: float          # centre of the bin (used as stated P(win))
    total: int = 0
    wins: int = 0

    @property
    def actual_win_rate(self) -> float:
        return self.wins / self.total if self.total > 0 else 0.0

    @property
    def expected_win_rate(self) -> float:
        """Stated confidence expressed as a probability (0-1)."""
        return self.midpoint / 100.0

    @property
    def calibration_error(self) -> float:
        if self.total == 0:
            return 0.0
        return abs(self.actual_win_rate - self.expected_win_rate)

    def summary(self) -> str:
        if self.total == 0:
            return f"  [{self.label}]: no data"
        return (
            f"  [{self.label}]: {self.total} trades | "
            f"actual_win={self.actual_win_rate:.0%} | "
            f"stated={self.expected_win_rate:.0%} | "
            f"error={self.calibration_error:.0%}"
        )


@dataclass
class CalibrationResult:
    """Full output from a calibration computation run."""

    total_samples: int = 0
    bins: Dict[str, BinStats] = field(default_factory=dict)
    mean_calibration_error: float = 0.0
    is_calibrated: bool = False         # True once MIN_SAMPLES is reached
    calibration_note: str = ""
    recommended_approve_threshold: float = 70.0

    def context_text(self) -> str:
        """Short text for LLM prompt injection."""
        if not self.is_calibrated:
            return f"Confidence calibration: {self.calibration_note}"
        bias = "over-confident" if self.mean_calibration_error > ERROR_THRESHOLD else "well-calibrated"
        bin_lines = [b.summary() for b in self.bins.values() if b.total > 0]
        lines = [
            f"Confidence Calibration ({self.total_samples} trades, model is {bias}):",
        ] + bin_lines + [
            f"  Mean calibration error: {self.mean_calibration_error:.0%}",
            f"  Recommended APPROVE threshold: {self.recommended_approve_threshold:.0f}",
        ]
        return "\n".join(lines)

    def report_section(self) -> str:
        """Markdown section for inclusion in pipeline reports."""
        if not self.is_calibrated:
            return f"> Confidence calibration inactive: {self.calibration_note}"

        lines = [
            "### Confidence Calibration",
            f"**Total samples:** {self.total_samples}  ",
            f"**Mean calibration error:** {self.mean_calibration_error:.0%}  ",
            f"**Recommended APPROVE threshold:** {self.recommended_approve_threshold:.0f}  ",
            "",
            "| Confidence Bin | Trades | Actual Win Rate | Stated P(win) | Error |",
            "|----------------|--------|----------------|---------------|-------|",
        ]
        for b in self.bins.values():
            if b.total > 0:
                lines.append(
                    f"| {b.label} | {b.total} | {b.actual_win_rate:.0%} | "
                    f"{b.expected_win_rate:.0%} | {b.calibration_error:.0%} |"
                )
        return "\n".join(lines)


class ConfidenceCalibrator:
    """
    Calibrates LLM confidence scores against actual trade outcomes.

    Usage::

        calibrator = ConfidenceCalibrator(store)
        calibrator.compute()
        adjusted = calibrator.calibrate(raw_confidence=82.0)
        result = calibrator.get_result()
    """

    def __init__(self, store: Optional[FeedbackStore] = None) -> None:
        self._store = store or FeedbackStore()
        self._result: Optional[CalibrationResult] = None
        self._bin_stats: Dict[str, BinStats] = {}
        self._computed = False

    def compute(self, days: int = 180) -> CalibrationResult:
        """
        Compute calibration statistics from historical trade outcomes.

        Only uses outcomes that include a recorded recommendation_confidence.
        Below MIN_SAMPLES, calibration is disabled and raw scores pass through.

        Args:
            days: How many days of history to include.

        Returns:
            CalibrationResult with bin stats, error metrics, and threshold.
        """
        result = CalibrationResult()
        result.bins = {b[3]: BinStats(label=b[3], midpoint=b[2]) for b in _BINS}

        outcomes = self._store.get_recent_outcomes(days=days)
        qualifying = [o for o in outcomes if _get_confidence(o) is not None]
        result.total_samples = len(qualifying)

        if len(qualifying) < MIN_SAMPLES:
            result.is_calibrated = False
            result.calibration_note = (
                f"{len(qualifying)} trades with confidence data recorded "
                f"(need {MIN_SAMPLES}). Scores pass through unchanged."
            )
            self._result = result
            self._computed = True
            log.info(
                "ConfidenceCalibrator: %d qualifying trades (need %d) — inactive",
                len(qualifying), MIN_SAMPLES,
            )
            return result

        # Bin the outcomes
        for outcome in qualifying:
            conf = _get_confidence(outcome)
            net  = outcome.net_pnl_pct or 0.0
            label = _bin_label(conf)
            if label and label in result.bins:
                result.bins[label].total += 1
                if net > 0:
                    result.bins[label].wins += 1

        # Mean calibration error across populated bins
        populated = [b for b in result.bins.values() if b.total > 0]
        if populated:
            result.mean_calibration_error = (
                sum(b.calibration_error for b in populated) / len(populated)
            )

        result.is_calibrated = True

        # Recommend the lowest confidence level where actual win rate > 50%
        rec_threshold = 70.0
        for lo, hi, mid, label in reversed(_BINS):
            bstats = result.bins[label]
            if bstats.total >= 3 and bstats.actual_win_rate > 0.50:
                rec_threshold = float(lo)
                break
        result.recommended_approve_threshold = rec_threshold

        if result.mean_calibration_error > ERROR_THRESHOLD:
            result.calibration_note = (
                f"Model shows calibration error of {result.mean_calibration_error:.0%}. "
                "Confidence scores adjusted toward empirical win rates."
            )
        else:
            result.calibration_note = (
                f"Model is well-calibrated (error: {result.mean_calibration_error:.0%})."
            )

        self._result = result
        self._bin_stats = result.bins
        self._computed = True

        log.info(
            "ConfidenceCalibrator: %d trades | mean_error=%.0f%% | threshold=%.0f | %s",
            result.total_samples,
            result.mean_calibration_error * 100,
            result.recommended_approve_threshold,
            result.calibration_note,
        )
        return result

    def calibrate(self, raw_confidence: float) -> float:
        """
        Apply calibration to a raw LLM confidence score.

        If calibration is inactive (insufficient data), returns raw_confidence.
        Otherwise blends toward the observed win rate for the matching bin,
        weighted by how many samples are in that bin (full weight at 20+).

        Args:
            raw_confidence: LLM-stated confidence, 0-100.

        Returns:
            Calibrated confidence, 0-100.
        """
        if not self._computed:
            self.compute()

        if not self._result or not self._result.is_calibrated:
            return raw_confidence

        label = _bin_label(raw_confidence)
        if label is None:
            return raw_confidence

        bstats = self._bin_stats.get(label)
        if bstats is None or bstats.total < 3:
            return raw_confidence

        # Blend toward actual win rate, weight scales 0→1 over 0→20 samples
        empirical = bstats.actual_win_rate * 100.0
        weight = min(1.0, bstats.total / 20.0)
        calibrated = empirical * weight + raw_confidence * (1.0 - weight)
        return round(max(0.0, min(100.0, calibrated)), 1)

    def get_result(self) -> Optional[CalibrationResult]:
        """Return the most recent CalibrationResult, computing if needed."""
        if not self._computed:
            self.compute()
        return self._result


# ── Helpers ────────────────────────────────────────────────────────────────────

def _get_confidence(outcome: TradeOutcome) -> Optional[float]:
    """Safely read recommendation_confidence from a TradeOutcome row."""
    try:
        conf = outcome.recommendation_confidence
        if conf is not None and 0 <= conf <= 100:
            return float(conf)
    except AttributeError:
        pass
    return None


def _bin_label(confidence: float) -> Optional[str]:
    """Return the bin label string for a given confidence value."""
    for lo, hi, _, label in _BINS:
        if lo <= confidence < hi:
            return label
    return None
