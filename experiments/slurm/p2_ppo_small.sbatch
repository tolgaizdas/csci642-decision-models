#!/bin/bash -l
#SBATCH --job-name=p2_ppo_small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --gres=gpu:rtxa6000:1
#SBATCH --export=NONE
set -euo pipefail
source slurm/_job_env.sh
export PPO_PROCS="${SLURM_CPUS_PER_TASK:-12}"
bash 2_judge_selftrain/ppo/small_judges/run_small.sh "${1:?model is joey, joey_ft, or qwen}"
