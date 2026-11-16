#!/bin/bash -l
#SBATCH --job-name=p3_report
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --export=NONE
set -euo pipefail
source slurm/_job_env.sh
bash 3_roboreward/04_report.sh
