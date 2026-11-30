#!/bin/bash -l
#SBATCH --job-name=p2_ppo
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --gres=gpu:rtxa6000:1
#SBATCH --export=NONE
set -euo pipefail
source slurm/_job_env.sh
# This is separate from the LIBERO p2_base -> p2_judge -> p2_retrain chain.
export PPO_PROCS="${SLURM_CPUS_PER_TASK:-10}"
bash 2_judge_selftrain/ppo/skilltable3d/run_all.sh
