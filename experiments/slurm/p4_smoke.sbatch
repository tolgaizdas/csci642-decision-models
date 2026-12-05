#!/bin/bash -l
#SBATCH --job-name=p4_smoke
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --gres=gpu:rtxa6000:1
#SBATCH --export=NONE
# Experiment 4 smoke test: MiniVLA (LIBERO-90 checkpoint) on 3 LIBERO-90 tasks x 3 layouts and, zero-shot,
# 5 LIBERO-Object tasks x 2 layouts. Both run at once on the one GPU (~3-5 GB each). Outputs:
# work/judge_grpo/smoke/{l90_greedy,lobj_greedy}/{run.log,results.json,rollouts/}
set -euo pipefail
source slurm/_job_env.sh
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
S="$PWD/work/judge_grpo/smoke"
"$S/run_smoke.sh" "$S/l90_greedy" libero_90 "0 1 2" 3 &
"$S/run_smoke.sh" "$S/lobj_greedy" libero_object "0 1 2 3 4" 2 &
wait
for d in l90_greedy lobj_greedy; do echo "== $d"; tail -n 2 "$S/$d/run.log"; done
