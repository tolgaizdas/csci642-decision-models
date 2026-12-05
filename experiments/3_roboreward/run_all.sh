#!/usr/bin/env bash
# Runs the whole RoboRewardBench experiment after setup.sh.
set -euo pipefail
D="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
for step in 01_frames 02_score_elephant 03_score_roboreward 04_report; do
  echo "=== $step"
  bash "$D/$step.sh"
done
