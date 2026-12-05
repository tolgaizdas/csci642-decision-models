#!/bin/bash -l
#SBATCH --job-name=p2_univ
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --export=NONE
# Universal judge experiment: one run_univ.sh step. Arguments: run_univ.sh's. submit_univ.sh adds GPUs and limits.
set -euo pipefail
source slurm/_job_env.sh
export MS_ASSET_DIR="$PWD/work/maniskill/data"
bash 2_judge_selftrain/ppo/univ/run_univ.sh "$@"
