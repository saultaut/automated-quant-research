#!/bin/bash
# 04_select_best.sh - Select best model from population
# Usage: 04_select_best.sh <WINDOW_DIR>
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
source "$SCRIPT_DIR/lib.sh"

WINDOW_DIR="${1:?Usage: 04_select_best.sh <WINDOW_DIR>}"

POP_PATH="$WINDOW_DIR/population.json"

log "Selecting best model from population..."
$PYTHON "$PROJECT_DIR/python/select_best_model.py" \
    --population "$POP_PATH" \
    --out "$WINDOW_DIR/best_model.json"

log "Best model selected"
