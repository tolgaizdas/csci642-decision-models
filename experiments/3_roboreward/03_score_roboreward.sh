#!/usr/bin/env bash
# Step 3 (GPU, L4 is enough, a few hours): RoboReward-8B scores every video with its official input (2 fps video).
# Resumes if interrupted.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"

mkdir -p "$RESULTS/scores"
run_logged "$LOGS/roboreward8b.log" "$PY_DM" "$SRC/roboreward_eval.py" roboreward \
  --frames "$FRAMES" --root "$RR_DATA" --model "$RR_MODEL" --out "$RESULTS/scores/roboreward-8b-video.jsonl"
tail -n 1 "$LOGS/roboreward8b.log"
