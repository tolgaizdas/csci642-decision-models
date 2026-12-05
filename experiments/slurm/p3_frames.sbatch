#!/bin/bash -l
#SBATCH --job-name=p3_frames
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --export=NONE
set -euo pipefail
source slurm/_job_env.sh
bash 3_roboreward/01_frames.sh
