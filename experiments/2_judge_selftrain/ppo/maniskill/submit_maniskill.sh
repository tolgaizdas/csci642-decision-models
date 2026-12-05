#!/usr/bin/env bash
# One array job per reward (array task = PPO seed), each on one RTX A6000 (ManiSkill simulates on the GPU; judge
# rewards share it with Elephant-1), then a dependent report. Run `run_maniskill.sh init` once first (needs a GPU).
# --dry-run prints the commands only.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/maniskill_config.sh"
dry=0; if [ "${1:-}" = --dry-run ]; then dry=1; shift; fi
[ -s "$MPPO_INIT/policy.pt" ] \
  || { echo "Missing $MPPO_INIT/policy.pt: run run_maniskill.sh init on a GPU first" >&2; exit 1; }
mkdir -p "$MPPO_RAW/logs" "$WORK/slurm_logs"
common=(--parsable --account="${ACCOUNT:-robinjia_875}" --partition="${PARTITION:-nlp_hiprio}" --chdir="$EXP_ROOT")
seeds=$(echo $MPPO_SEEDS | tr ' ' ',')
ids=()
for reward in $MPPO_REWARDS; do
  cmd=(sbatch "${common[@]}" --job-name="p2_ppo_ms_$reward" --array="$seeds" --gres=gpu:rtxa6000:1
       --output="$WORK/slurm_logs/%x-%A_%a.out" "$@" "$EXP_ROOT/slurm/p2_ppo_maniskill.sbatch" "$reward")
  if [ "$dry" = 1 ]; then
    printf '%q ' "${cmd[@]}"; echo
    ids+=(12345)
  else
    job=$("${cmd[@]}")
    ids+=("$job")
    echo "maniskill_ppo $reward $job" | tee -a "$MPPO_RAW/logs/submissions.txt"
  fi
done

# The report runs after every PPO job succeeds.
dep=$(IFS=:; echo "${ids[*]}")
cmd=(sbatch "${common[@]}" --dependency="afterok:$dep" --output="$WORK/slurm_logs/%x-%j.out"
     "$EXP_ROOT/slurm/p2_ppo_maniskill_report.sbatch")
if [ "$dry" = 1 ]; then
  printf '%q ' "${cmd[@]}"; echo
else
  job=$("${cmd[@]}")
  echo "report $job" | tee -a "$MPPO_RAW/logs/submissions.txt"
fi
