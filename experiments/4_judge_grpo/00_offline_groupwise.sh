#!/usr/bin/env bash
# Step 0 (GPU, minutes): does Elephant-1 pick the right attempt out of a group of G better when it sees the whole group?
# Uses Experiment 2's practice attempts and pointwise scores (run 2_judge_selftrain steps 1-3 first).
# POINTWISE_ONLY=1 skips the groupwise judge and needs no GPU (a quick check of the pointwise numbers).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"

out="$RESULTS/step0_G$G"
[ -s "$out/metrics.json" ] && [ -z "${POINTWISE_ONLY:-}" ] && { echo "exists: $out"; cat "$out/metrics.json"; exit 0; }
extra=(); [ -n "${POINTWISE_ONLY:-}" ] && { extra=(--pointwise-only); out="$out/pointwise_only"; }
run_logged "$LOGS/step0_G$G.log" "$PY_DM" "$SRC/groupwise_offline.py" \
  --practice "$PRACTICE" --scores "$PRACTICE_SCORES" --out "$out" --model "$ELEPHANT" \
  --G "$G" --groups-per-task "$GROUPS_PER_TASK" --orderings "$ORDERINGS" \
  --point-threshold "$POINT_THRESHOLD" --seed "$GROUP_SEED" "${extra[@]}"
cat "$out/metrics.json"
