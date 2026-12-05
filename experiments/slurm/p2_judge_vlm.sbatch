#!/bin/bash -l
#SBATCH --job-name=p2_judge_vlm
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --gres=gpu:rtxa6000:1
#SBATCH --export=NONE
# Self-training baseline: a general VLM (Qwen3.5-9B) grades the practice photos, then every keep-list is rebuilt
# (the existing ones come out identical; the qwen9b_* ones are new).
set -euo pipefail
source slurm/_job_env.sh
bash 2_judge_selftrain/03b_judge_vlm.sh
bash 2_judge_selftrain/04_filters.sh
