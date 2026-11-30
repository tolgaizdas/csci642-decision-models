#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"
ppo_python "$PPO_DIR/../shared/ppo_report.py" --runs "$PPO_RAW/runs" --out "$PPO_RESULTS"
