#!/usr/bin/env bash
# Step 4 (CPU, seconds): build every keep-list (judge, random control, perfect judge, ...) from the same practice
# attempts.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"

for P in $PRACTICE_SEEDS; do
  scores=()
  if [ -s "$RAW/p$P/judge/scores.jsonl" ]; then
    scores=(--scores "$RAW/p$P/judge/scores.jsonl")
  else
    echo "WARNING: no judge scores for practice seed $P (run 03_judge.sh); only non-judge rules are built"
  fi

  # Extra judges, each giving its own rules: the VLM baseline, and Elephant-1 served with its block-bidirectional
  # attention (judge.py --configured).
  vlm="$RAW/p$P/judge_$VLM_TAG/scores.jsonl"
  bidir="$RAW/p$P/judge_elephant_bidir/scores.jsonl"
  [ -s "$vlm" ] && scores+=(--extra "$VLM_TAG=$vlm")
  [ -s "$bidir" ] && scores+=(--extra "elephant_bidir=$bidir")

  "$PY_LIBERO" "$SRC/filters.py" --rollouts "$RAW/p$P/practice" ${scores[@]+"${scores[@]}"} \
    --out "$RAW/p$P/filters" --k $TOPK --seeds $TRAIN_SEEDS
done
