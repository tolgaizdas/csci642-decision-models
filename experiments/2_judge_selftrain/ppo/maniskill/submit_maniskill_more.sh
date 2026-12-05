#!/usr/bin/env bash
# Two follow-ups to the 100-iteration ManiSkill comparison (same start policy, PPO settings and seeds):
#   1. label-scarce reward model: Qwen3.5-4B trained on only $N_LABELS labelled photos (rm_n<N>), 100 iterations,
#      reported with the original runs (results/ppo_maniskill/)
#   2. long runs: every reward for $LONG_ITERS iterations, to see where each plateaus and whether any judge gets
#      exploited under more optimization (runs_long/, results/ppo_maniskill_long/)
# --dry-run prints the commands only.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/maniskill_config.sh"
dry=0; if [ "${1:-}" = --dry-run ]; then dry=1; shift; fi
N_LABELS="${N_LABELS:-50}"
LONG_ITERS="${LONG_ITERS:-400}"
LONG_REWARDS="${LONG_REWARDS:-priv dense judge_yes judge_margin rm rm_n$N_LABELS}"
[ -s "$MPPO_INIT/policy.pt" ] \
  || { echo "Missing $MPPO_INIT/policy.pt: run run_maniskill.sh init on a GPU first" >&2; exit 1; }
[ -s "$MPPO_RM/head.pt" ] || { echo "Missing $MPPO_RM: run submit_maniskill_baselines.sh first" >&2; exit 1; }
mkdir -p "$MPPO_RAW/logs" "$WORK/slurm_logs"
common=(--parsable --account="${ACCOUNT:-robinjia_875}" --partition="${PARTITION:-nlp_hiprio}" --chdir="$EXP_ROOT")
gpu=(--gres=gpu:rtxa6000:1)
seeds=$(echo $MPPO_SEEDS | tr ' ' ',')
run() {   # run <var> <sbatch args...>
  local var=$1; shift
  if [ "$dry" = 1 ]; then
    printf '%q ' sbatch "$@"; echo
    printf -v "$var" 12345
  else
    local _jid
    _jid=$(sbatch "$@")
    printf -v "$var" "%s" "$_jid"
    echo "$var $_jid" | tee -a "$MPPO_RAW/logs/submissions.txt"
  fi
}

ppo="$EXP_ROOT/slurm/p2_ppo_maniskill.sbatch"
out_arr="$WORK/slurm_logs/%x-%A_%a.out"

# 1. Label-scarce reward model
run prep "${common[@]}" "${gpu[@]}" --job-name="p2_ms_rm_prep_n$N_LABELS" --output="$WORK/slurm_logs/%x-%j.out" \
  "$EXP_ROOT/slurm/p2_ms_rm_prep.sbatch" "$N_LABELS"
run rm_short "${common[@]}" "${gpu[@]}" --job-name="p2_ppo_ms_rm_n$N_LABELS" --array="$seeds" \
  --dependency="afterok:$prep" --output="$out_arr" "$ppo" "rm_n$N_LABELS"
run report "${common[@]}" --dependency="afterok:$rm_short" --output="$WORK/slurm_logs/%x-%j.out" \
  "$EXP_ROOT/slurm/p2_ppo_maniskill_report.sbatch"

# 2. Long runs (16 h limit: a judge iteration takes ~80 s)
long_ids=()
for reward in $LONG_REWARDS; do
  dep=(); [ "$reward" = "rm_n$N_LABELS" ] && dep=(--dependency="afterok:$prep")
  run j "${common[@]}" "${gpu[@]}" --time=16:00:00 --job-name="p2_ppo_ms_long_$reward" --array="$seeds" \
    ${dep[@]+"${dep[@]}"} --output="$out_arr" "$ppo" "$reward" "$LONG_ITERS" long
  long_ids+=("$j")
done
run report_long "${common[@]}" --dependency="afterok:$(IFS=:; echo "${long_ids[*]}")" \
  --output="$WORK/slurm_logs/%x-%j.out" "$EXP_ROOT/slurm/p2_ppo_maniskill_report.sbatch" long
