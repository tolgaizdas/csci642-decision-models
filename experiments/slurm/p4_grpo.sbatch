#!/bin/bash -l
#SBATCH --job-name=p4_grpo
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --mem=160G
#SBATCH --time=2-00:00:00
#SBATCH --gres=gpu:rtxa6000:2
#SBATCH --export=NONE
# Experiment 4 steps 3-4: one GRPO run per job.   sbatch --export=NONE,REWARD=judge,SEED=0 slurm/p4_grpo.sbatch
set -euo pipefail
source slurm/_job_env.sh
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
bash 4_judge_grpo/03_grpo.sh "${REWARD:?set REWARD}" "${SEED:-0}"
