"""
Centralized logging configuration for the AI Trader Research Engine.

Sets up rotating file handlers and a console handler. Every module in the
project should obtain its logger via get_logger(__name__) rather than calling
logging.getLogger directly, so that formatting and destinations stay consistent.
"""

import logging
import os
import sys
from logging.handlers import RotatingFileHandler
from datetime import datetime

# Maximum size per log file before rotation kicks in (10 MB)
MAX_LOG_BYTES = 10 * 1024 * 1024
# How many rotated backup files to keep alongside the active one
BACKUP_COUNT = 5

# Module-level flag so we only initialise the root logger once per process
_initialized = False


def setup_logging(log_dir: str = "logs", log_level: str = "INFO") -> None:
    """
    Initialise the root logger with a rotating file handler and a console handler.

    Should be called once at application startup (e.g. in pipeline.py) before
    any module calls get_logger().  Subsequent calls are silently ignored so that
    importing multiple modules does not duplicate handlers.

    Args:
        log_dir:   Directory where log files will be written.  Created if absent.
        log_level: String log level for the console handler ("DEBUG", "INFO", ...).
                   The file handler always captures DEBUG and above.
    """
    global _initialized
    if _initialized:
        return

    os.makedirs(log_dir, exist_ok=True)

    timestamp = datetime.utcnow().strftime("%Y%m%d")
    log_path = os.path.join(log_dir, f"ai_trader_{timestamp}.log")

    numeric_level = getattr(logging, log_level.upper(), logging.INFO)

    root = logging.getLogger()
    root.setLevel(logging.DEBUG)  # capture everything; handlers filter

    # ── File handler (DEBUG+, rotating) ──────────────────────────────────────
    file_fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)-35s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    file_handler = RotatingFileHandler(
        log_path,
        maxBytes=MAX_LOG_BYTES,
        backupCount=BACKUP_COUNT,
        encoding="utf-8",
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(file_fmt)

    # ── Console handler (INFO+ or whatever caller requests) ───────────────────
    console_fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%H:%M:%S",
    )
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(numeric_level)
    console_handler.setFormatter(console_fmt)

    root.addHandler(file_handler)
    root.addHandler(console_handler)

    _initialized = True
    logging.getLogger(__name__).info(
        "Logging initialised — file: %s | console level: %s", log_path, log_level
    )


def get_logger(name: str) -> logging.Logger:
    """
    Return a named logger.

    If setup_logging() has not been called yet (e.g. during unit tests) this
    will still return a usable logger; messages will go to the root logger's
    default handler (stderr, WARNING+).

    Args:
        name: Typically __name__ of the calling module.

    Returns:
        A configured logging.Logger instance.
    """
    return logging.getLogger(name)
