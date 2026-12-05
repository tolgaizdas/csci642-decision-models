#!/usr/bin/env bash
# LIBERO-Object PPO with Experiment 2's controller and judge (libero_ppo.py). Sourced by the libero_* scripts.
# shellcheck disable=SC2034
# Experiment 2's config: LIBERO env, RAW, PY_LIBERO, lb()
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/config.sh"
LPPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LPPO_RAW="${LPPO_RAW:-$WORK/selftrain_ppo_libero}"
LPPO_RESULTS="${LPPO_RESULTS:-$LPPO_DIR/../../results/ppo_libero}"
LPPO_INIT="${LPPO_INIT:-$RAW/base}"              # Experiment 2's starting policy (5 demos per task, 45.2%)
LPPO_DEMOS="${LPPO_DEMOS:-$RAW/demos.npz}"
# Rewards: priv = simulator success; judge_yes = Elephant-1 P(yes) to "Is the <item> inside the basket?";
# judge_margin = Elephant-1 outcome margin (cor_margin)
LPPO_REWARDS="${LPPO_REWARDS:-priv judge_yes judge_margin}"
LPPO_SEEDS="${LPPO_SEEDS:-0 1 2}"
LPPO_ITERS="${LPPO_ITERS:-50}"
LPPO_EPS="${LPPO_EPS:-128}"
LPPO_EVAL_EVERY="${LPPO_EVAL_EVERY:-10}"
LPPO_TARGET_KL="${LPPO_TARGET_KL:-0.02}"
LPPO_INIT_STD="${LPPO_INIT_STD:-0.05}"
LPPO_LR="${LPPO_LR:-3e-6}"                        # see libero_ppo.py --lr
