#!/usr/bin/env bash
# Step 3 (GPU, a few minutes): Elephant-1 grades the final photo of every practice attempt.
# If steps 1-2 ran on a CPU machine, copy $RAW/p*/practice to the GPU machine (same paths) and run this there.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"

for P in $PRACTICE_SEEDS; do
  out="$RAW/p$P/judge"
  [ -s "$out/scores.jsonl" ] && { echo "exists: $out"; continue; }
  run_logged "$LOGS/judge_p$P.log" "$PY_DM" "$SRC/judge.py" \
    --rollouts "$RAW/p$P/practice" --model "$ELEPHANT" --out "$out"
  cat "$out/metrics.json"
done
