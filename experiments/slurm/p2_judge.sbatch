#!/bin/bash -l
#SBATCH --job-name=p2_judge
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --gres=gpu:rtxa6000:1
#SBATCH --export=NONE
set -euo pipefail
source slurm/_job_env.sh
bash 2_judge_selftrain/03_judge.sh
bash 2_judge_selftrain/04_filters.sh
