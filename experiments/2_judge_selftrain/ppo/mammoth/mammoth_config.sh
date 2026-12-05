#!/usr/bin/env bash
# Mammoth outcome-margin reward; PPO budget matches the existing 50-iteration runs.
# shellcheck disable=SC2034
mammoth_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$mammoth_dir/../../../common/paths.sh"
export PPO_RAW="${PPO_RAW:-$WORK/selftrain_ppo_mammoth}"
export PPO_RESULTS="${PPO_RESULTS:-$mammoth_dir/../../results/ppo_mammoth}"
export PPO_INIT="${PPO_INIT:-$EXP_ROOT/../dmrobot3d/data3d/rm_baseline/bc40}"
export PPO_ITERS="${PPO_ITERS:-50}" PPO_PROCS="${PPO_PROCS:-12}"
export PPO_REWARDS="${PPO_REWARDS:-cor_margin}"
export PPO_JUDGE="${PPO_JUDGE:-qev_cfg:baselabs/mammoth-1}" PPO_JUDGE_TAG="${PPO_JUDGE_TAG:-mammoth_zs}"
source "$mammoth_dir/../skilltable3d/config.sh"
