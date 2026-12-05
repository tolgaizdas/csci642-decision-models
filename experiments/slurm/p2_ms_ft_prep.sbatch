#!/bin/bash -l
#SBATCH --job-name=p2_ms_ft_prep
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=4:00:00
#SBATCH --export=NONE
# Fine-tune a decision-model judge (yes/no and outcome question) on N labelled ManiSkill photos and score the held-out
# photos. Arguments: <elephant|joey> <N>. The submit script adds the GPU.
set -euo pipefail
source slurm/_job_env.sh
bash 2_judge_selftrain/ppo/maniskill/run_maniskill.sh ft_prep "${1:?elephant|joey}" "${2:?N}"
