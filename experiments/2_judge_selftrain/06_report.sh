#!/usr/bin/env bash
# Step 6 (seconds): one table with every rule, both success definitions and the paired comparisons -> results/summary.md
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"
mkdir -p "$RESULTS"
for P in $PRACTICE_SEEDS; do   # keep the small per-practice files with the results
  mkdir -p "$RESULTS/p$P"
  cp "$RAW/p$P/practice/summary.json" "$RESULTS/p$P/practice_summary.json"
  [ -f "$RAW/p$P/judge/metrics.json" ] && cp "$RAW/p$P/judge/metrics.json" "$RESULTS/p$P/judge_metrics.json"
  [ -f "$RAW/p$P/filters/overview.json" ] && cp "$RAW/p$P/filters/overview.json" "$RESULTS/p$P/filters_overview.json"
done
"$PY_LIBERO" "$SRC/aggregate.py" --raw "$RAW" --out "$RESULTS" --k $TOPK
