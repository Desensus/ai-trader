"""
Trade Outcome Feedback Store.

Persists trade outcome records received from the Raspberry Pi trading bot
into a local SQLite database (via peewee ORM).  Each record captures the
full lifecycle of a trade — from recommendation to exit — so the learning
module can analyse strategy performance over time.

The Raspberry Pi writes outcome JSON files to the shared data/feedback/
directory.  This module reads those files, validates them, and imports them
into the database.  Duplicate records (same trade_id) are silently skipped.

Schema overview:
  TradeOutcome  — one row per completed trade
  Recommendation — one row per JSON instruction file we generated (optional
                   cross-reference)
"""

import json
import os
from datetime import datetime
from typing import Any, Dict, List, Optional

from peewee import (
    CharField,
    DateTimeField,
    FloatField,
    IntegerField,
    Model,
    SqliteDatabase,
    BooleanField,
    TextField,
)

from core.config_loader import get_config
from core.logger import get_logger

log = get_logger(__name__)

# Database is initialised lazily in FeedbackStore.__init__
_db = SqliteDatabase(None)


class BaseModel(Model):
    class Meta:
        database = _db


class TradeOutcome(BaseModel):
    """One completed trade reported back by the Raspberry Pi."""

    trade_id         = CharField(primary_key=True)  # UUID or timestamp-based ID from Pi
    timestamp_entry  = DateTimeField(null=True)
    timestamp_exit   = DateTimeField(null=True)
    recorded_at      = DateTimeField(default=datetime.utcnow)

    asset            = CharField(index=True)
    strategy         = CharField(index=True)
    direction        = CharField()           # LONG | SHORT | FLAT

    entry_price      = FloatField(null=True)
    exit_price       = FloatField(null=True)
    pnl_pct          = FloatField(null=True)  # % profit/loss
    fees_pct         = FloatField(null=True)  # fees as % of position
    net_pnl_pct      = FloatField(null=True)  # pnl_pct - fees_pct

    holding_bars     = IntegerField(null=True)  # number of candles held
    exit_reason      = CharField(null=True)     # target_hit|stop_hit|manual|timeout
    recommendation_followed = BooleanField(default=True)

    # Confidence the research engine stated when it generated this recommendation.
    # Populated from the Pi's outcome JSON (pi copies it from the instruction file).
    recommendation_confidence = FloatField(null=True)

    # Optional fields from the Pi
    notes            = TextField(null=True)
    error_flags      = TextField(null=True)

    class Meta:
        table_name = "trade_outcomes"


class FeedbackStore:
    """
    Manages trade outcome persistence and retrieval.

    Usage::

        store = FeedbackStore()
        store.import_feedback_files()   # ingest any new JSON files from Pi
        outcomes = store.get_recent_outcomes(days=30)
    """

    def __init__(self) -> None:
        cfg = get_config()
        db_path = cfg.path("learning_db")

        # Ensure parent directory exists
        os.makedirs(os.path.dirname(db_path), exist_ok=True)

        _db.init(db_path)
        _db.connect(reuse_if_open=True)
        _db.create_tables([TradeOutcome], safe=True)
        self._migrate_schema()

        self._feedback_dir = cfg.path("feedback")
        log.info("FeedbackStore initialised — db=%s", db_path)

    # ── Schema migration ───────────────────────────────────────────────────────

    def _migrate_schema(self) -> None:
        """Add any columns introduced after the initial schema without data loss."""
        try:
            cols = {row[1] for row in _db.execute_sql("PRAGMA table_info(trade_outcomes)")}
            if "recommendation_confidence" not in cols:
                _db.execute_sql(
                    "ALTER TABLE trade_outcomes ADD COLUMN recommendation_confidence REAL"
                )
                log.info("Schema migrated: added recommendation_confidence column")
        except Exception as exc:
            log.warning("Schema migration check failed (non-fatal): %s", exc)

    # ── Import ─────────────────────────────────────────────────────────────────

    def import_feedback_files(self) -> int:
        """
        Scan the feedback directory for JSON outcome files from the Pi and
        import any that haven't been processed yet.

        Each file should contain either a single outcome dict or a list of them.
        Successfully imported files are renamed to *.imported.json to prevent
        double-processing.

        Returns:
            Number of new records imported.
        """
        imported = 0
        if not os.path.isdir(self._feedback_dir):
            return 0

        for fname in os.listdir(self._feedback_dir):
            if not fname.endswith(".json") or fname.endswith(".imported.json"):
                continue
            fpath = os.path.join(self._feedback_dir, fname)
            try:
                with open(fpath, "r", encoding="utf-8") as fh:
                    data = json.load(fh)

                records = data if isinstance(data, list) else [data]
                for record in records:
                    if self._import_record(record):
                        imported += 1

                # Rename so we don't re-import
                done_path = fpath.replace(".json", ".imported.json")
                os.rename(fpath, done_path)
                log.info("Imported %s → %s", fname, os.path.basename(done_path))

            except (json.JSONDecodeError, OSError) as exc:
                log.error("Failed to import feedback file %s: %s", fname, exc)

        if imported:
            log.info("Imported %d new trade outcomes from feedback files", imported)
        return imported

    def _import_record(self, record: Dict[str, Any]) -> bool:
        """
        Insert a single trade outcome record.

        Returns True if newly inserted, False if duplicate or invalid.
        """
        trade_id = record.get("trade_id")
        if not trade_id:
            log.warning("Outcome record missing trade_id — skipping: %s", record)
            return False

        if TradeOutcome.get_or_none(TradeOutcome.trade_id == trade_id):
            log.debug("Duplicate trade_id %s — skipping", trade_id)
            return False

        try:
            pnl = record.get("pnl_pct")
            fees = record.get("fees_pct", 0.0)
            net_pnl = (pnl - fees) if (pnl is not None and fees is not None) else None

            TradeOutcome.create(
                trade_id    = trade_id,
                timestamp_entry = _parse_dt(record.get("timestamp_entry")),
                timestamp_exit  = _parse_dt(record.get("timestamp_exit")),
                asset       = record.get("asset", ""),
                strategy    = record.get("strategy", ""),
                direction   = record.get("direction", "LONG"),
                entry_price = record.get("entry_price"),
                exit_price  = record.get("exit_price"),
                pnl_pct     = pnl,
                fees_pct    = fees,
                net_pnl_pct = net_pnl,
                holding_bars = record.get("holding_bars"),
                exit_reason  = record.get("exit_reason"),
                recommendation_followed = record.get("recommendation_followed", True),
                recommendation_confidence = record.get("recommendation_confidence"),
                notes        = record.get("notes"),
                error_flags  = record.get("error_flags"),
            )
            return True
        except Exception as exc:
            log.error("Failed to insert trade record %s: %s", trade_id, exc)
            return False

    # ── Retrieval ──────────────────────────────────────────────────────────────

    def get_all_outcomes(self) -> List[TradeOutcome]:
        """Return all trade outcomes ordered by recorded_at descending."""
        return list(TradeOutcome.select().order_by(TradeOutcome.recorded_at.desc()))

    def get_recent_outcomes(self, days: int = 30) -> List[TradeOutcome]:
        """Return outcomes from the last N days."""
        cutoff = datetime.utcnow().timestamp() - days * 86400
        return list(
            TradeOutcome.select()
            .where(TradeOutcome.recorded_at.is_null(False))
            .order_by(TradeOutcome.recorded_at.desc())
        )

    def get_outcomes_for_asset(self, asset: str) -> List[TradeOutcome]:
        """Return all outcomes for a specific asset."""
        return list(
            TradeOutcome.select()
            .where(TradeOutcome.asset == asset)
            .order_by(TradeOutcome.recorded_at.desc())
        )

    def add_outcome_manually(self, record: Dict[str, Any]) -> bool:
        """
        Manually add a trade outcome (for testing or manual entry).

        Args:
            record: Dict matching the expected Pi feedback format.

        Returns:
            True on success.
        """
        return self._import_record(record)

    def count(self) -> int:
        """Return total number of stored outcomes."""
        return TradeOutcome.select().count()


def _parse_dt(value: Optional[str]) -> Optional[datetime]:
    """Parse an ISO datetime string to a datetime object, or return None."""
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (ValueError, AttributeError):
        return None
