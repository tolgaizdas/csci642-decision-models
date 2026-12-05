#!/bin/bash -l
#SBATCH --job-name=p2_mammoth_margin
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --gres=gpu:a100:1
#SBATCH --export=NONE
set -euo pipefail
source slurm/_job_env.sh
# Keep the matched PPO worker count; the allocation matches the working A100 planner jobs (16 CPUs / 128 GB).
export PPO_PROCS="${PPO_PROCS:-12}"
bash 2_judge_selftrain/ppo/mammoth/run_mammoth.sh
