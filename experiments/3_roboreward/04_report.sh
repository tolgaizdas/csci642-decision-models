#!/usr/bin/env bash
# Step 4 (CPU, ~1 min): coverage check, metrics on the videos both models scored and bootstrap intervals
# -> results/summary.md
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"

"$PY_DM" "$SRC/roboreward_eval.py" score \
  "$RESULTS/scores/elephant.jsonl" "$RESULTS/scores/roboreward-8b-video.jsonl" \
  --frames "$FRAMES" --out "$RESULTS"
