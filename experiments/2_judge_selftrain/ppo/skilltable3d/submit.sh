#!/usr/bin/env bash
# Submit the standalone PPO experiment after setup.sh; optional arguments are passed to sbatch.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"
mkdir -p "$WORK/slurm_logs"
# Pass experiment settings explicitly; the job's default --export=NONE would discard overrides.
export PPO_RAW PPO_INIT PPO_LOGS PPO_RESULTS PPO_SEEDS PPO_REWARDS PPO_JUDGE PPO_JUDGE_TAG
export PPO_ITERS PPO_EPS PPO_EVAL_N PPO_EVAL_EVERY PPO_PROCS PPO_BC_W PPO_LR
pass_env="WORK,VENVS,PY_DM,ONEJEV_DIR,ELEPHANT,PANDA_DIR,OMP_NUM_THREADS,MKL_NUM_THREADS"
pass_env+=",PPO_RAW,PPO_INIT,PPO_LOGS,PPO_RESULTS,PPO_SEEDS,PPO_REWARDS,PPO_JUDGE,PPO_JUDGE_TAG"
pass_env+=",PPO_ITERS,PPO_EPS,PPO_EVAL_N,PPO_EVAL_EVERY,PPO_PROCS,PPO_BC_W,PPO_LR"
if [ -n "${QEV_HEAD_DTYPE:-}" ]; then export QEV_HEAD_DTYPE; pass_env+=",QEV_HEAD_DTYPE"; fi
sbatch --parsable --account="${ACCOUNT:-robinjia_875}" --partition="${PARTITION:-nlp_hiprio}" \
  --chdir="$EXP_ROOT" --output="$WORK/slurm_logs/%x-%j.out" --export="$pass_env" "$@" "$EXP_ROOT/slurm/p2_ppo.sbatch"
