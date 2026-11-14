#!/usr/bin/env bash
# Step 4 (CPU, seconds): build every keep-list (judge, random control, perfect judge, ...) from the same practice attempts.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"

for P in $PRACTICE_SEEDS; do
  scores=()
  if [ -s "$RAW/p$P/judge/scores.jsonl" ]; then scores=(--scores "$RAW/p$P/judge/scores.jsonl")
  else echo "WARNING: no judge scores for practice seed $P (run 03_judge.sh); only non-judge rules are built"; fi
  "$PY_LIBERO" "$SRC/filters.py" --rollouts "$RAW/p$P/practice" ${scores[@]+"${scores[@]}"} --out "$RAW/p$P/filters" \
    --k $TOPK --seeds $TRAIN_SEEDS
done
