#!/usr/bin/env bash
# Original PPO actor-critic + decaying demo-BC loss. Judge supplies reward; the robot controller is updated.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"
[[ "$PPO_JUDGE_TAG" =~ ^[A-Za-z0-9_-]+$ ]] || { echo "Invalid PPO_JUDGE_TAG" >&2; exit 1; }
[ -s "$PPO_INIT/policy.pt" ] && [ -s "$PPO_INIT/demos.npz" ] || {
  echo "Missing BC checkpoint/demos in $PPO_INIT; run ppo/skilltable3d/01_base.sh first." >&2; exit 1;
}
for reward in $PPO_REWARDS; do
  case "$reward" in
    judge|judge01|cor|cor_margin) method="${reward}_${PPO_JUDGE_TAG}" ;;
    priv|none) method="$reward" ;;
    *) echo "Unknown PPO reward: $reward" >&2; exit 1 ;;
  esac
  for seed in $PPO_SEEDS; do
    out="$PPO_RAW/runs/$method/s$seed"
    # A completed run saves policy.pt last; interrupted runs are restarted from the common BC init.
    if [ -s "$out/policy.pt" ]; then
      echo "exists: $out (use a fresh PPO_RAW or judge tag for changed settings)"
      continue
    fi
    run_logged "$PPO_LOGS/${method}_s$seed.log" ppo_python "$PPO_CODE/ll_rl.py" \
      --init "$PPO_INIT" --reward "$reward" --judge "$PPO_JUDGE" --seed "$seed" \
      --iters "$PPO_ITERS" --eps "$PPO_EPS" --eval_n "$PPO_EVAL_N" --eval_every "$PPO_EVAL_EVERY" \
      --procs "$PPO_PROCS" --bc_w "$PPO_BC_W" --lr "$PPO_LR" --out "$out"
  done
done
