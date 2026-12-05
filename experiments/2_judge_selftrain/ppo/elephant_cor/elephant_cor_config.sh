#!/usr/bin/env bash
# Elephant-1 with the outcome-margin reward (cor_margin): zero-shot, and fine-tuned on "where is object N now?" rows.
# Same BC-40 init, judge data, PPO budget (50 iterations x 128 episodes) and seeds as the small-model and Mammoth runs.
# shellcheck disable=SC2034
el_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$el_dir/../../../common/paths.sh"
export PPO_RAW="${PPO_RAW:-$WORK/selftrain_ppo_elephant_cor}"
export PPO_RESULTS="${PPO_RESULTS:-$el_dir/../../results/ppo_elephant_cor}"
export PPO_ITERS="${PPO_ITERS:-50}" PPO_PROCS="${PPO_PROCS:-12}"
source "$el_dir/../skilltable3d/config.sh"
RM_BASELINE="${RM_BASELINE:-$PPO_CODE/data3d/rm_baseline}"
export PPO_INIT="$RM_BASELINE/bc40"
JUDGE_TRAIN="${JUDGE_TRAIN:-$RM_BASELINE/judge3d/train}"
JUDGE_TEST="${JUDGE_TEST:-$RM_BASELINE/judge3d/test}"
EL_FT_DIR="${EL_FT_DIR:-$PPO_RAW/models/elephant_outcome_ft}"
EL_FT_STEPS="${EL_FT_STEPS:-150}"    # the original Elephant-1 judge fine-tune (colab/p3b_judge.sh)
EL_FT_SEED="${EL_FT_SEED:-0}"
export PPO_REWARDS=cor_margin
