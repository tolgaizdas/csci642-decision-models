#!/bin/bash -l
#SBATCH --job-name=p2_ppo_elephant_cor
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --gres=gpu:rtxa6000:1
#SBATCH --export=NONE
set -euo pipefail
source slurm/_job_env.sh
export PPO_PROCS="${PPO_PROCS:-12}"
bash 2_judge_selftrain/ppo/elephant_cor/run_elephant_cor.sh "${1:?mode is zs or ft}"
