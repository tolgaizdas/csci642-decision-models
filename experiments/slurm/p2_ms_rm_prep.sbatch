#!/bin/bash -l
#SBATCH --job-name=p2_ms_rm_prep
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=4:00:00
#SBATCH --export=NONE
# ManiSkill reward-model baseline: labelled photos, Qwen3.5-4B reward model, held-out scores. Argument: [N labels].
set -euo pipefail
source slurm/_job_env.sh
bash 2_judge_selftrain/ppo/maniskill/run_maniskill.sh rm_prep "${1:-1500}"
