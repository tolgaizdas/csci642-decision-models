#!/usr/bin/env bash
# Step 5 (CPU, seconds): success rates with 95% intervals, paired tests, seed spread, speed ratios -> results/summary.md
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"
"$PY_DM" "$SRC/stats.py" --closed "$RESULTS/closed" --offline "$RESULTS/offline_summary.json" --out "$RESULTS"
