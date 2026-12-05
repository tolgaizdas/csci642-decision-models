#!/usr/bin/env bash
# SkillTable-3D PPO alongside Experiment 2's LIBERO filtered-BC experiment.
# Variables are consumed by the scripts sourcing this file.
# shellcheck disable=SC2034
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)/common/paths.sh"
PPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PPO_CODE="$(cd "$EXP_ROOT/../dmrobot3d" && pwd)"
export PANDA_DIR="${PANDA_DIR:-$WORK/assets/panda}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"

PPO_RAW="${PPO_RAW:-$WORK/selftrain_ppo}"
PPO_INIT="${PPO_INIT:-$PPO_RAW/bc40}"
PPO_LOGS="${PPO_LOGS:-$PPO_RAW/logs}"
PPO_RESULTS="${PPO_RESULTS:-$PPO_DIR/../../results/ppo}"
# Defaults match the original p3_ppo.sh, with three independent PPO seeds.
PPO_SEEDS="${PPO_SEEDS:-0 1 2}"
PPO_REWARDS="${PPO_REWARDS:-judge priv}"
PPO_JUDGE="${PPO_JUDGE:-qev:$ELEPHANT}"
PPO_JUDGE_TAG="${PPO_JUDGE_TAG:-elephant_zs}"   # use a different tag for a fine-tuned judge
PPO_ITERS="${PPO_ITERS:-60}"
PPO_EPS="${PPO_EPS:-128}"
PPO_EVAL_N="${PPO_EVAL_N:-200}"
PPO_EVAL_EVERY="${PPO_EVAL_EVERY:-10}"
PPO_PROCS="${PPO_PROCS:-10}"
PPO_BC_W="${PPO_BC_W:-0.5}"
PPO_LR="${PPO_LR:-1e-4}"

ppo_python() { PYTHONPATH="$ONEJEV_DIR${PYTHONPATH:+:$PYTHONPATH}" "$PY_DM" "$@"; }
