#!/usr/bin/env bash
# Runs the whole self-training experiment on one GPU machine after setup.sh. Each step skips work already done.
set -euo pipefail
D="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
for step in 01_base_policy 02_practice 03_judge 04_filters 05_retrain_eval 06_report; do
  echo "=== $step"
  bash "$D/$step.sh"
done
