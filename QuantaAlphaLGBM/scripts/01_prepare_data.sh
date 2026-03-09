#!/bin/bash
# 01_prepare_data.sh - Prepare daily_pv.pkl from CSV data
# Usage: 01_prepare_data.sh <WINDOW_DIR>
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
source "$SCRIPT_DIR/lib.sh"

WINDOW_DIR="${1:?Usage: 01_prepare_data.sh <WINDOW_DIR>}"

if [ -f "$WINDOW_DIR/daily_pv.pkl" ]; then
    log "daily_pv.pkl already exists, skipping"
    exit 0
fi

log "Preparing data from $FUTURES_CSV_DIR..."
$PYTHON "$PROJECT_DIR/python/prepare_data.py" "$FUTURES_CSV_DIR" "$WINDOW_DIR/daily_pv.pkl" "${MAX_INSTRUMENTS:-0}" "${INSTRUMENTS:-}"
log "Data prepared: $WINDOW_DIR/daily_pv.pkl"
