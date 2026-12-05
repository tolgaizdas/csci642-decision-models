#!/usr/bin/env bash
# Two GPU jobs (zero-shot, fine-tuned), each: judge eval on the 800 test questions + PPO with cor_margin, seeds 0-2;
# then a dependent CPU report. --dry-run prints the commands only.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/elephant_cor_config.sh"
dry=0; if [ "${1:-}" = --dry-run ]; then dry=1; shift; fi
mkdir -p "$PPO_LOGS" "$WORK/slurm_logs"
common=(--parsable --account="${ACCOUNT:-robinjia_875}" --partition="${PARTITION:-nlp_hiprio}" --chdir="$EXP_ROOT"
        --output="$WORK/slurm_logs/%x-%j.out")
ids=()
for mode in ${EL_MODES:-zs ft}; do
  cmd=(sbatch "${common[@]}" --job-name="p2_ppo_elephant_cor_$mode" "$@"
       "$EXP_ROOT/slurm/p2_ppo_elephant_cor.sbatch" "$mode")
  if [ "$dry" = 1 ]; then
    printf '%q ' "${cmd[@]}"; echo
    ids+=(12345)
  else
    job=$("${cmd[@]}")
    ids+=("$job")
    echo "elephant_cor $mode $job" | tee -a "$PPO_LOGS/submissions.txt"
  fi
done

# The report runs after every PPO job succeeds.
dep=$(IFS=:; echo "${ids[*]}")
cmd=(sbatch "${common[@]}" --dependency="afterok:$dep" "$EXP_ROOT/slurm/p2_ppo_elephant_cor_report.sbatch")
if [ "$dry" = 1 ]; then
  printf '%q ' "${cmd[@]}"; echo
else
  job=$("${cmd[@]}")
  echo "report $job" | tee -a "$PPO_LOGS/submissions.txt"
fi
