#!/bin/bash -l
#SBATCH --job-name=p1_data
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --gres=gpu:rtxa6000:1
#SBATCH --export=NONE
set -euo pipefail
source slurm/_job_env.sh
# GPU only for EGL rendering, so the training images come from the same renderer as the closed-loop runs
bash 1_planner/01_make_data.sh
