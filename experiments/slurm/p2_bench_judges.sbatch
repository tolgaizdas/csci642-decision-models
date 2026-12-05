#!/bin/bash -l
#SBATCH --job-name=p2_bench_judges
#SBATCH --account=robinjia_875
#SBATCH --partition=nlp_hiprio
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --gres=gpu:rtxa6000:1
#SBATCH --export=NONE
#SBATCH --output=work/slurm_logs/%x-%j.out
# Check batched decision-model scoring against decide() and time Elephant-1 vs Qwen3.5-9B on the same 300 practice
# photos and GPU. elephant_cfg = Elephant-1 with the block-bidirectional attention its config declares.
# Writes only to work/selftrain/bench_judges/; the existing judge scores and results are not touched.
set -euo pipefail
source slurm/_job_env.sh
source 2_judge_selftrain/config.sh
export HF_HUB_OFFLINE=1
"$PY_DM" 2_judge_selftrain/src/bench_judges.py --rollouts "$RAW/p1/practice" --out "$RAW/bench_judges" \
  --judge "elephant=decision:$ELEPHANT" --judge "elephant_cfg=decision_cfg:$ELEPHANT" --judge "qwen9b=vlm:$VLM_JUDGE"
