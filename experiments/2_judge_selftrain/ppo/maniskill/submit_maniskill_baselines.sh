#!/usr/bin/env bash
# Baselines for the ManiSkill judge-reward PPO, same start policy and PPO budget as submit_maniskill.sh:
#   dense  ManiSkill's shaped reward (upper reference)
#   rm     Qwen3.5-4B reward model trained on simulator-labelled photos (rm_prep job first, unless already trained)
# then a report over every run in $MPPO_RAW/runs. --dry-run prints the commands only.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/maniskill_config.sh"
dry=0; if [ "${1:-}" = --dry-run ]; then dry=1; shift; fi
[ -s "$MPPO_INIT/policy.pt" ] \
  || { echo "Missing $MPPO_INIT/policy.pt: run run_maniskill.sh init on a GPU first" >&2; exit 1; }
mkdir -p "$MPPO_RAW/logs" "$WORK/slurm_logs"
common=(--parsable --account="${ACCOUNT:-robinjia_875}" --partition="${PARTITION:-nlp_hiprio}" --chdir="$EXP_ROOT")
seeds=$(echo $MPPO_SEEDS | tr ' ' ',')
run() {   # run <var> <sbatch args...>: submit (or print) and store the job id in <var>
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

run dense "${common[@]}" --job-name=p2_ppo_ms_dense --array="$seeds" --gres=gpu:rtxa6000:1 \
  --output="$WORK/slurm_logs/%x-%A_%a.out" "$EXP_ROOT/slurm/p2_ppo_maniskill.sbatch" dense
dep_rm=()
if [ ! -s "$MPPO_RM/head.pt" ]; then
  run prep "${common[@]}" --job-name=p2_ms_rm_prep --gres=gpu:rtxa6000:1 --output="$WORK/slurm_logs/%x-%j.out" \
    "$EXP_ROOT/slurm/p2_ms_rm_prep.sbatch"
  dep_rm=(--dependency="afterok:$prep")
fi
run rm "${common[@]}" --job-name=p2_ppo_ms_rm --array="$seeds" --gres=gpu:rtxa6000:1 ${dep_rm[@]+"${dep_rm[@]}"} \
  --output="$WORK/slurm_logs/%x-%A_%a.out" "$EXP_ROOT/slurm/p2_ppo_maniskill.sbatch" rm
run report "${common[@]}" --dependency="afterok:$dense:$rm" --output="$WORK/slurm_logs/%x-%j.out" \
  "$EXP_ROOT/slurm/p2_ppo_maniskill_report.sbatch"
