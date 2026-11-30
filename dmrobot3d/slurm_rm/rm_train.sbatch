#!/bin/bash -l
#SBATCH --job-name=rm_train
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --gres=gpu:rtxa6000:1
#SBATCH --export=NONE
# Train the Qwen3.5-4B scalar-head reward model on the judge data, then score the 800 held-out judge questions with the
# same metrics as the Elephant-1 judges (judge3d.py eval).
set -euo pipefail
source slurm_rm/_env.sh
RM="$R/qwen4b_rm"
[ -f "$RM/head.pt" ] || "$PY" reward_model.py train --base Qwen/Qwen3.5-4B --data "$R/judge3d/train" --out "$RM"
"$PY" judge3d.py eval "$R/judge3d/test" --judge "rm:$RM" --out "$R/results/judge_test_qwen4b_rm.json"
