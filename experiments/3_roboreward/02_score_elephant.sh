#!/usr/bin/env bash
# Step 2 (GPU, L4 is enough): Elephant-1 scores every video zero-shot. Resumes if interrupted.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"

mkdir -p "$RESULTS/scores"
run_logged "$LOGS/elephant.log" "$PY_DM" "$SRC/roboreward_eval.py" elephant \
  --frames "$FRAMES" --model "$ELEPHANT" --out "$RESULTS/scores/elephant.jsonl"
tail -n 1 "$LOGS/elephant.log"
