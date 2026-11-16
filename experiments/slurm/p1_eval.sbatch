#!/bin/bash -l
#SBATCH --job-name=p1_eval
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=3-00:00:00
#SBATCH --gres=gpu:a100:1
#SBATCH --export=NONE
set -euo pipefail
source slurm/_job_env.sh
# vLLM's FlashInfer sampler JIT-compiles CUDA on first use: it needs nvcc matching vLLM's torch (cu130) and ninja
# (from the vLLM venv). cuda/13.0.3 is only visible under the ver/2607 + gcc/15.3.0 stack; load one at a time.
set +u; module load ver/2607; module load gcc/15.3.0; module load cuda/13.0.3; set -u
export CUDA_HOME="$(dirname "$(dirname "$(command -v nvcc)")")"
export PATH="$PWD/work/venvs/vllm/bin:$PATH"
echo "nvcc: $(command -v nvcc) | CUDA_HOME=$CUDA_HOME"
bash 1_planner/03_offline_eval.sh
bash 1_planner/04_closed_loop.sh
bash 1_planner/05_stats.sh
