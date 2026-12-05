#!/usr/bin/env bash
# Step 1 (CPU, ~10 min): 8 evenly spaced frames per video -> a 4x2 grid image + the final frame (Elephant-1's input).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"

run_logged "$LOGS/frames.log" "$PY_DM" "$SRC/roboreward_eval.py" frames \
  --root "$RR_DATA" --out "$FRAMES" --procs "$NPROC"
tail -n 1 "$LOGS/frames.log"
