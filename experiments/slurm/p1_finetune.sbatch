#!/bin/bash -l
#SBATCH --job-name=p1_finetune
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --gres=gpu:a100:1
#SBATCH --export=NONE
set -euo pipefail
source slurm/_job_env.sh
bash 1_planner/02_finetune.sh
