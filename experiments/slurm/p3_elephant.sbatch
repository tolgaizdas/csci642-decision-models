#!/bin/bash -l
#SBATCH --job-name=p3_elephant
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --gres=gpu:rtxa6000:1
#SBATCH --export=NONE
set -euo pipefail
source slurm/_job_env.sh
bash 3_roboreward/02_score_elephant.sh
