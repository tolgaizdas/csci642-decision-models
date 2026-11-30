#!/bin/bash -l
#SBATCH --job-name=p2_ppo_maniskill
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=8:00:00
#SBATCH --export=NONE
# ManiSkill3 PPO: array task = PPO seed. Arguments: <reward> [iterations] [tag]; the submit scripts add the GPU.
set -euo pipefail
source slurm/_job_env.sh
[ -n "${2:-}" ] && export MPPO_ITERS="$2"
[ -n "${3:-}" ] && export MPPO_TAG="$3"
bash 2_judge_selftrain/ppo/maniskill/run_maniskill.sh "${1:?reward}" "$SLURM_ARRAY_TASK_ID"
