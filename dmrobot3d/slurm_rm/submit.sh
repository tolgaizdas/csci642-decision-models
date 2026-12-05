#!/usr/bin/env bash
# Reward-model baseline: train + evaluate the Qwen3.5-4B reward model, then PPO with it (seeds 0-2).
#   bash slurm_rm/submit.sh                 PARTITION=nlp bash slurm_rm/submit.sh   SEEDS=0-2 (array spec)
# Needs data3d/rm_baseline/{bc40,judge3d/train,judge3d/test} (made by reward_model.py demos + judge3d.py gen).
set -euo pipefail
D="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
L="$D/data3d/rm_baseline/logs"; mkdir -p "$L" "$D/data3d/rm_baseline/results"
common=(--parsable --account="${ACCOUNT:-robinjia_875}" --partition="${PARTITION:-nlp_hiprio}" --chdir="$D")
a=$(sbatch "${common[@]}" --output="$L/%x-%j.out" "$D/slurm_rm/rm_train.sbatch")
b=$(sbatch "${common[@]}" --output="$L/%x-%A_%a.out" --dependency=afterok:$a --array="${SEEDS:-0-2}" "$D/slurm_rm/rm_ppo.sbatch")
echo "reward model train+eval: $a -> PPO seeds ${SEEDS:-0-2}: $b   logs: $L"
