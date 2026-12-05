#!/usr/bin/env bash
# Original BC-40 controller and its expert demonstration pairs (shared by every PPO reward/seed).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"
mkdir -p "$PPO_RAW"
if [ -s "$PPO_INIT/policy.pt" ] && [ -s "$PPO_INIT/demos.npz" ]; then
  echo "exists: $PPO_INIT"
else
  run_logged "$PPO_LOGS/bc40.log" ppo_python "$PPO_CODE/ll_train.py" bc --demos 40 \
    --n "$PPO_EVAL_N" --procs "$PPO_PROCS" --out "$PPO_INIT"
fi
