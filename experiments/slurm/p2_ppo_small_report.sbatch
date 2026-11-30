#!/bin/bash -l
#SBATCH --job-name=p2_ppo_small_report
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --export=NONE
set -euo pipefail
source slurm/_job_env.sh
bash 2_judge_selftrain/ppo/small_judges/run_small.sh report
