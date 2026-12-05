#!/usr/bin/env bash
# Universal judge / reward model across ManiSkill3 tasks (ms_ppo.py, one PPO seed). Sourced by run_univ.sh.
# shellcheck disable=SC2034
UNIV_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$UNIV_DIR/../maniskill/maniskill_config.sh"   # PY_MS, PY_DM, ELEPHANT, JOEY, ONEJEV_DIR, run_logged
UNIV_RAW="${UNIV_RAW:-$WORK/maniskill_univ}"
UNIV_RESULTS="${UNIV_RESULTS:-$UNIV_DIR/../../results/maniskill_univ}"
UNIV_TASKS="${UNIV_TASKS:-PushCube-v1 PullCube-v1 PokeCube-v1 LiftPegUpright-v1 PushT-v1 StackCube-v1}"
UNIV_DEMOS="${UNIV_DEMOS:-$WORK/maniskill/demos}"   # released checkpoints: <task>/rl/ppo_<controller>_ckpt.pt
UNIV_MIN_START="${UNIV_MIN_START:-0.10}"            # released checkpoint good enough as the start policy
UNIV_TARGET_START="${UNIV_TARGET_START:-0.20}"      # otherwise: first dense-reward checkpoint at this success
UNIV_PRE_ITERS="${UNIV_PRE_ITERS:-300}"
UNIV_PRE_EPS="${UNIV_PRE_EPS:-1024}"
UNIV_TRAIN_N="${UNIV_TRAIN_N:-500}"   # labelled photos per task (45% successes) -> 3,000 pooled
UNIV_TEST_N="${UNIV_TEST_N:-200}"     # held-out photos per task, balanced the same way
UNIV_FT_STEPS="${UNIV_FT_STEPS:-300}" # x 16 rows (~1.6 passes over the pooled photos), Qwen and decision models alike
UNIV_ITERS="${UNIV_ITERS:-200}"       # PPO iterations, one seed
# run_univ.sh --variant new: tasks never in any judge's training
UNIV_NEW_TASKS="${UNIV_NEW_TASKS:-PickCube-v1 PlaceSphere-v1 TwoRobotStackCube-v1 RollBall-v1}"
UNIV_SCRATCH_PICK="${UNIV_SCRATCH_PICK:-0.30}"   # from scratch: start from the saved checkpoint nearest this success
UNIV_SCRATCH_STEPS="${UNIV_SCRATCH_STEPS:-30000000}"   # start policy from scratch (ManiSkill's PPO) when none released
UNIV_NEW_REWARDS="${UNIV_NEW_REWARDS:-priv dense zs_elephant_yes zs_elephant_margin zs_joey_yes zs_joey_margin rm_qwen ft_elephant_yes ft_elephant_margin ft_joey_yes ft_joey_margin}"
UNIV_RM9_BASE="${UNIV_RM9_BASE:-Qwen/Qwen3.5-9B}"   # second trained reward model (train_rm9 -> models/qwen9b_rm)
UNIV_RM9_TASKS="${UNIV_RM9_TASKS:-PushCube-v1 PullCube-v1 PokeCube-v1 LiftPegUpright-v1 StackCube-v1}"   # its PPO runs
UNIV_VLM="${UNIV_VLM:-Qwen/Qwen3.5-4B}"          # off-the-shelf baseline: general VLM, zero-shot (the Qwen RM's base)
UNIV_RR="${UNIV_RR:-teetone/RoboReward-8B}"       # off-the-shelf baseline: robot reward model (3_roboreward)
UNIV_BASE_REWARDS="${UNIV_BASE_REWARDS:-vlm_yes vlm_margin roboreward}"
UNIV_BASE_NEW_TASKS="${UNIV_BASE_NEW_TASKS:-PickCube-v1 PlaceSphere-v1 TwoRobotStackCube-v1}"   # usable new tasks
# run_univ.sh --variant xfer: tasks left out of the judges' training
UNIV_HOLDOUT="${UNIV_HOLDOUT:-PokeCube-v1 StackCube-v1}"
UNIV_XFER_REWARDS="${UNIV_XFER_REWARDS:-rm_qwen ft_elephant_yes ft_elephant_margin ft_joey_yes ft_joey_margin}"
UNIV_REWARDS="${UNIV_REWARDS:-priv dense zs_elephant_yes zs_elephant_margin zs_joey_yes zs_joey_margin rm_qwen mlp ft_elephant_yes ft_elephant_margin ft_joey_yes ft_joey_margin}"
