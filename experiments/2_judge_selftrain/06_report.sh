#!/usr/bin/env bash
# Step 6 (seconds): one table with every rule, both success definitions and the paired comparisons
# -> results/summary.md
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"

# Copy if the source exists.
copy_if() { if [ -f "$1" ]; then cp "$1" "$2"; fi; }

# Keep the small per-practice files with the results.
mkdir -p "$RESULTS"
for P in $PRACTICE_SEEDS; do
  src="$RAW/p$P"
  dst="$RESULTS/p$P"
  mkdir -p "$dst"
  cp "$src/practice/summary.json" "$dst/practice_summary.json"
  copy_if "$src/judge/metrics.json" "$dst/judge_metrics.json"
  copy_if "$src/judge_$VLM_TAG/metrics.json" "$dst/judge_${VLM_TAG}_metrics.json"
  copy_if "$src/judge_elephant_bidir/metrics.json" "$dst/judge_elephant_bidir_metrics.json"
  copy_if "$src/filters/overview.json" "$dst/filters_overview.json"
done

"$PY_LIBERO" "$SRC/aggregate.py" --raw "$RAW" --out "$RESULTS" --k $TOPK
