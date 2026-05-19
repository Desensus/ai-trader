#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# AI Trader Research Engine — Convenience Run Script
#
# Usage:
#   ./scripts/run.sh              # Full pipeline
#   ./scripts/run.sh --dry-run    # Skip LLM calls (score-based only)
#   ./scripts/run.sh --fast-only  # Stage 1 only
#   ./scripts/run.sh --refresh    # Force fresh data download
#   ./scripts/run.sh --tickers AAPL,NVDA,BTC-USD  # Specific tickers
#
# All arguments are passed through to pipeline.py
# ─────────────────────────────────────────────────────────────────────────────

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
VENV_PYTHON="${PROJECT_ROOT}/venv/bin/python"

if [[ ! -f "$VENV_PYTHON" ]]; then
    echo "ERROR: Virtual environment not found at $PROJECT_ROOT/venv"
    echo "Create it with: python3 -m venv $PROJECT_ROOT/venv"
    exit 1
fi

echo "Starting AI Trader Research Engine..."
echo "Project root: $PROJECT_ROOT"
echo "Python:       $VENV_PYTHON"
echo ""

cd "$PROJECT_ROOT"
exec "$VENV_PYTHON" pipeline.py "$@"
