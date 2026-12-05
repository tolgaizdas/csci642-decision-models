#!/bin/bash -l
#SBATCH --job-name=p2_retrain_rules
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --export=NONE
# Array job over the rules given as arguments: task i retrains + evaluates rule i (all training seeds).
#   sbatch --array=0-3 p2_retrain_rules.sbatch qwen9b_top1 qwen9b_top3 qwen9b_top5 qwen9b_t0.5
set -euo pipefail
source slurm/_job_env.sh
ALL_RULES=("$@")
export RULES="${ALL_RULES[$SLURM_ARRAY_TASK_ID]}"
echo "rule: $RULES"
bash 2_judge_selftrain/05_retrain_eval.sh
