#!/bin/bash -l
#SBATCH --job-name=rm_ppo
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --gres=gpu:rtxa6000:1
#SBATCH --export=NONE
# PPO from BC-40 with the Qwen3.5-4B reward model as the only reward. Array task i = PPO seed i. Settings match the
# fine-tuned Elephant-1 judge's PPO re-run (ppo_judge_ft_l4): 50 iterations, 128 episodes each, eval on 200 held-out
# scenes every 10 iterations, 12 simulation processes, BC weight 0.5, lr 1e-4.
set -euo pipefail
source slurm_rm/_env.sh
S="$SLURM_ARRAY_TASK_ID"
"$PY" ll_rl.py --init "$R/bc40" --reward judge --judge "rm:$R/qwen4b_rm" --seed "$S" --iters 50 --eps 128 \
  --eval_n 200 --eval_every 10 --procs 12 --bc_w 0.5 --lr 1e-4 --out "$R/ppo_qwen4b_rm_s$S"
