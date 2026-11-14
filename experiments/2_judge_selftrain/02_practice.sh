#!/usr/bin/env bash
# Step 2 (CPU): the starting policy practices: $N_PRACTICE attempts per task with action noise, from random start
# layouts (not the evaluation layouts). One final photo and the trajectory are saved per attempt.
# Practice seed P uses episode seeds 100000*P + 1000*task + i; P=1 reproduces the original 300 attempts.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"

for P in $PRACTICE_SEEDS; do
  out="$RAW/p$P/practice"
  [ -s "$out/summary.json" ] && { echo "exists: $out"; continue; }
  run_logged "$LOGS/practice_p$P.log" lb "$SRC/libero_bc.py" rollout --policy "$RAW/base" --mode explore \
    --n "$N_PRACTICE" --seed0 $((100000 * P)) --noise "$NOISE" --procs "$NPROC" --out "$out"
  cat "$out/summary.json"
done
