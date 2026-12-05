#!/usr/bin/env bash
# One array job per reward (array task = PPO seed), then a dependent report. Simulator-reward runs are CPU-only;
# judge-reward runs get one RTX A6000 for Elephant-1.  --dry-run prints the commands only.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/libero_config.sh"
dry=0; if [ "${1:-}" = --dry-run ]; then dry=1; shift; fi
mkdir -p "$LPPO_RAW/logs" "$WORK/slurm_logs"
common=(--parsable --account="${ACCOUNT:-robinjia_875}" --partition="${PARTITION:-nlp_hiprio}" --chdir="$EXP_ROOT")
seeds=$(echo $LPPO_SEEDS | tr ' ' ',')
ids=()
for reward in $LPPO_REWARDS; do
  gpu=()
  case "$reward" in
    judge*) gpu=(--gres=gpu:rtxa6000:1) ;;
  esac
  cmd=(sbatch "${common[@]}" --job-name="p2_ppo_libero_$reward" --array="$seeds" ${gpu[@]+"${gpu[@]}"}
       --output="$WORK/slurm_logs/%x-%A_%a.out" "$@" "$EXP_ROOT/slurm/p2_ppo_libero.sbatch" "$reward")
  if [ "$dry" = 1 ]; then
    printf '%q ' "${cmd[@]}"; echo
    ids+=(12345)
  else
    job=$("${cmd[@]}")
    ids+=("$job")
    echo "libero_ppo $reward $job" | tee -a "$LPPO_RAW/logs/submissions.txt"
  fi
done

# The report runs after every PPO job succeeds.
dep=$(IFS=:; echo "${ids[*]}")
cmd=(sbatch "${common[@]}" --dependency="afterok:$dep" --output="$WORK/slurm_logs/%x-%j.out"
     "$EXP_ROOT/slurm/p2_ppo_libero_report.sbatch")
if [ "$dry" = 1 ]; then
  printf '%q ' "${cmd[@]}"; echo
else
  job=$("${cmd[@]}")
  echo "report $job" | tee -a "$LPPO_RAW/logs/submissions.txt"
fi
