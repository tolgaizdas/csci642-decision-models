#!/bin/bash -l
#SBATCH --job-name=p2_univ_start
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=8:00:00
#SBATCH --export=NONE
# Universal judge experiment: start policy for one ManiSkill task. Argument: <task>. The submit command adds the GPU.
set -euo pipefail
source slurm/_job_env.sh
export MS_ASSET_DIR="$PWD/work/maniskill/data"
bash 2_judge_selftrain/ppo/univ/run_univ.sh start "${1:?task}"
