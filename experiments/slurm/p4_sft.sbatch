#!/bin/bash -l
#SBATCH --job-name=p4_sft
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --gres=gpu:rtxa6000:1
#SBATCH --export=NONE
# Experiment 4 step 2: one K per array task (K_DEMOS_LIST order), fine-tune + quick evaluation of each checkpoint.
#   sbatch --array=0-2 slurm/p4_sft.sbatch
# Extra variables (SFT_EPOCHS=..., SFT_EVAL_LAYOUTS=...) pass through with --export=NONE,VAR=value.
set -euo pipefail
source slurm/_job_env.sh
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
source 4_judge_grpo/config.sh
read -r -a KS <<< "$K_DEMOS_LIST"
bash 4_judge_grpo/02_sft.sh "${KS[${SLURM_ARRAY_TASK_ID:-0}]}"
