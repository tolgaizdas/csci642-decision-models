#!/usr/bin/env bash
# Runs the whole planner experiment after setup.sh. Each step skips work that is already done.
set -euo pipefail
D="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
for step in 01_make_data 02_finetune 03_offline_eval 04_closed_loop 05_stats; do
  echo "=== $step"
  bash "$D/$step.sh"
done
