#!/bin/bash -l
#SBATCH --job-name=p2_ppo_maniskill_report
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --export=NONE
# Argument: [tag] (e.g. long) to summarize runs_<tag>/ into results/ppo_maniskill_<tag>/.
set -euo pipefail
source slurm/_job_env.sh
[ -n "${1:-}" ] && export MPPO_TAG="$1"
bash 2_judge_selftrain/ppo/maniskill/run_maniskill.sh report
