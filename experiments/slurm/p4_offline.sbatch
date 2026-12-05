#!/bin/bash -l
#SBATCH --job-name=p4_offline
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --gres=gpu:rtxa6000:1
#SBATCH --export=NONE
set -euo pipefail
source slurm/_job_env.sh
bash 4_judge_grpo/00_offline_groupwise.sh
