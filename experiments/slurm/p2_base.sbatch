#!/bin/bash -l
#SBATCH --job-name=p2_base
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --export=NONE
set -euo pipefail
source slurm/_job_env.sh
bash 2_judge_selftrain/01_base_policy.sh
bash 2_judge_selftrain/02_practice.sh
