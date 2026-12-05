#!/usr/bin/env bash
# ManiSkill3 StackCube-v1 PPO with the Elephant-1 judge (ms_ppo.py). Sourced by the maniskill_* scripts.
# Start policy: ManiSkill's released StackCube PPO checkpoint, which reaches ~15% in this ManiSkill version (3.0.1);
# its demonstrations do not replay here (recorded on an older branch), so there is no BC term.
# PPO settings from the 60-iteration ground-truth tuning sweep (work/maniskill/tune_{a,b,c}): c was best, 15% -> 32%.
# shellcheck disable=SC2034
MPPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$MPPO_DIR/../../../common/paths.sh"
export PY_MS="${PY_MS:-$VENVS/maniskill/bin/python}"
export MS_ASSET_DIR="${MS_ASSET_DIR:-$WORK/maniskill/data}"
MPPO_RAW="${MPPO_RAW:-$WORK/selftrain_ppo_maniskill}"
MPPO_RESULTS="${MPPO_RESULTS:-$MPPO_DIR/../../results/ppo_maniskill}"
MPPO_TASK="${MPPO_TASK:-StackCube-v1}"
MPPO_CKPT="${MPPO_CKPT:-$WORK/maniskill/demos/StackCube-v1/rl/ppo_pd_ee_delta_pos_ckpt.pt}"
MPPO_INIT="${MPPO_INIT:-$MPPO_RAW/init}"
MPPO_REWARDS="${MPPO_REWARDS:-priv judge_yes judge_margin}"
MPPO_SEEDS="${MPPO_SEEDS:-0 1 2}"
MPPO_HORIZON="${MPPO_HORIZON:-100}"
MPPO_ITERS="${MPPO_ITERS:-100}"
MPPO_EPS="${MPPO_EPS:-256}"
MPPO_EVAL_EVERY="${MPPO_EVAL_EVERY:-10}"
MPPO_INIT_STD="${MPPO_INIT_STD:-0.05}"
MPPO_LR="${MPPO_LR:-3e-5}"
MPPO_TARGET_KL="${MPPO_TARGET_KL:-0.05}"
# Trained reward-model baseline: Qwen3.5-4B + scalar head (dmrobot3d/reward_model.py, the SkillTable baseline's
# recipe) on simulator-labelled photos of the start policy's rollouts.
MPPO_RM_DATA="${MPPO_RM_DATA:-$MPPO_RAW/rm_data}"
MPPO_RM="${MPPO_RM:-$MPPO_RAW/models/qwen4b_rm}"
MPPO_RM_BASE="${MPPO_RM_BASE:-Qwen/Qwen3.5-4B}"
# Fine-tuned decision-model judges (run_maniskill.sh ft_prep): Joey-1 (2B) and Elephant-1 (9B), each fine-tuned
# separately on the yes/no and the outcome question, on the reward model's 50 / 1,500 labelled photos.
JOEY="${JOEY:-baselabs/joey-1}"
MPPO_FT_STEPS="${MPPO_FT_STEPS:-150}"   # x 16 rows: the reward model's budget
