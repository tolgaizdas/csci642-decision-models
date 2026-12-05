#!/bin/bash -l
#SBATCH --job-name=p2_retrain
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --export=NONE
set -euo pipefail
source slurm/_job_env.sh
# array job: task i retrains + evaluates rule i of $RULES (all training seeds)
source 2_judge_selftrain/config.sh
read -r -a ALL_RULES <<< "$RULES"
export RULES="${ALL_RULES[$SLURM_ARRAY_TASK_ID]}"
echo "rule: $RULES | training seeds: $TRAIN_SEEDS"
bash 2_judge_selftrain/05_retrain_eval.sh
