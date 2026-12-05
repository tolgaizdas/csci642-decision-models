#!/bin/bash -l
#SBATCH --job-name=p2_ppo_libero
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --export=NONE
# LIBERO-Object PPO: array task = PPO seed; the reward is the first argument. submit_libero.sh adds a GPU for judge rewards.
set -euo pipefail
source slurm/_job_env.sh
bash 2_judge_selftrain/ppo/libero_ppo/run_libero.sh "${1:?reward}" "$SLURM_ARRAY_TASK_ID"
