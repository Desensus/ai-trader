"""
Startup diagnostics for the AI Trader Research Engine.

Checks that all external dependencies (Ollama, disk, memory) and internal
directories are available before the pipeline begins.  Returns a structured
report so that the caller can decide whether to abort or proceed degraded.
"""

import os
import shutil
from typing import Dict, List

from core.config_loader import get_config
from core.logger import get_logger
from core.ollama_client import OllamaClient

log = get_logger(__name__)


def run_diagnostics() -> Dict[str, object]:
    """
    Run all startup health checks and return a summary.

    Returns:
        A dict with keys:
          'passed'  – bool, True only if ALL critical checks passed
          'checks'  – list of (name, status, message) tuples
          'warnings'– list of non-critical issue strings
    """
    cfg = get_config()
    checks: List[tuple] = []
    warnings: List[str] = []

    # ── 1. Ollama availability ────────────────────────────────────────────────
    client = OllamaClient()
    if client.is_available():
        checks.append(("Ollama service", "OK", f"Reachable at {cfg.ollama_base_url}"))
    else:
        checks.append(
            ("Ollama service", "FAIL", f"Not reachable at {cfg.ollama_base_url}")
        )

    # ── 2. Model availability ─────────────────────────────────────────────────
    available_models = client.list_models()
    for label, model_name in [("Fast model", cfg.fast_model), ("Deep model", cfg.deep_model)]:
        if model_name in available_models:
            checks.append((label, "OK", f"{model_name} is available"))
        else:
            # Non-fatal if Ollama itself is unavailable (already flagged above)
            msg = f"{model_name} not in Ollama — available: {available_models or 'none'}"
            checks.append((label, "WARN", msg))
            warnings.append(msg)

    # ── 3. Required directories ───────────────────────────────────────────────
    for path_key in ("data_cache", "feedback", "reports", "instructions", "logs"):
        path = cfg.path(path_key)
        if path and os.path.isdir(path):
            checks.append((f"Dir:{path_key}", "OK", path))
        else:
            try:
                os.makedirs(path, exist_ok=True)
                checks.append((f"Dir:{path_key}", "OK", f"Created {path}"))
            except OSError as exc:
                checks.append((f"Dir:{path_key}", "FAIL", str(exc)))

    # ── 4. Disk space (warn if < 2 GB free) ──────────────────────────────────
    project_root = str(cfg.project_root)
    total, used, free = shutil.disk_usage(project_root)
    free_gb = free / (1024 ** 3)
    if free_gb >= 2.0:
        checks.append(("Disk space", "OK", f"{free_gb:.1f} GB free"))
    else:
        msg = f"Only {free_gb:.1f} GB free on {project_root}"
        checks.append(("Disk space", "WARN", msg))
        warnings.append(msg)

    # ── 5. Python package spot-check ─────────────────────────────────────────
    required_packages = ["requests", "pandas", "numpy", "yfinance", "ta"]
    for pkg in required_packages:
        try:
            __import__(pkg)
            checks.append((f"Package:{pkg}", "OK", "importable"))
        except ImportError:
            checks.append((f"Package:{pkg}", "FAIL", f"'{pkg}' not installed"))

    # ── Print summary ─────────────────────────────────────────────────────────
    log.info("=" * 60)
    log.info("STARTUP DIAGNOSTICS")
    log.info("=" * 60)
    all_passed = True
    for name, status, message in checks:
        if status == "FAIL":
            all_passed = False
            log.error("  %-25s [%s] %s", name, status, message)
        elif status == "WARN":
            log.warning("  %-25s [%s] %s", name, status, message)
        else:
            log.info("  %-25s [%s] %s", name, status, message)

    if all_passed and not warnings:
        log.info("All diagnostics PASSED — system ready")
    elif all_passed:
        log.warning("Diagnostics passed with warnings — check above")
    else:
        log.error("One or more CRITICAL diagnostics FAILED — pipeline may not run")
    log.info("=" * 60)

    return {"passed": all_passed, "checks": checks, "warnings": warnings}
