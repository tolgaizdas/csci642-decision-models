#!/usr/bin/env bash
# Trained judges for the 400-iteration ManiSkill comparison (runs_long/, results/ppo_maniskill_long/):
#   decision models  Joey-1 (2B) and Elephant-1 (9B) fine-tuned on 50 / 1,500 labelled photos, one model per
#                    question (yes/no -> yes_<model>_n<N>, outcome -> margin_<model>_n<N>)
#   MLP reward model the policy's MLP architecture on final states, 50 / 1,500 labels (mlp_n<N>; mlp_prep must be done)
# Each fine-tune job also scores the 500 held-out photos (results/ppo_maniskill/judge_heldout_<model>_n<N>.json).
# --dry-run prints the commands only.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/maniskill_config.sh"
dry=0; if [ "${1:-}" = --dry-run ]; then dry=1; shift; fi
LONG_ITERS="${LONG_ITERS:-400}"
for n in 50 1500; do
  [ -s "$MPPO_RAW/models/mlp_rm_n$n/mlp_rm.pt" ] \
    || { echo "Missing MLP reward model n$n (run_maniskill.sh mlp_prep $n)" >&2; exit 1; }
done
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
ids=()

# Decision models: one fine-tune job per model and label count, then PPO with each question.
for model in elephant joey; do
  for n in 1500 50; do
    run prep "${common[@]}" "${gpu[@]}" --job-name="p2_ms_ft_${model}_n$n" --output="$WORK/slurm_logs/%x-%j.out" \
      "$EXP_ROOT/slurm/p2_ms_ft_prep.sbatch" "$model" "$n"
    for q in yes margin; do
      run j "${common[@]}" "${gpu[@]}" --time=16:00:00 --dependency="afterok:$prep" \
        --job-name="p2_ppo_ms_long_${q}_${model}_n$n" --array="$seeds" --output="$WORK/slurm_logs/%x-%A_%a.out" "$ppo" "${q}_${model}_n$n" "$LONG_ITERS" long
      ids+=("$j")
    done
  done
done

# MLP reward models (already trained by mlp_prep).
for n in 1500 50; do
  run j "${common[@]}" "${gpu[@]}" --time=16:00:00 --job-name="p2_ppo_ms_long_mlp_n$n" --array="$seeds" \
    --output="$WORK/slurm_logs/%x-%A_%a.out" "$ppo" "mlp_n$n" "$LONG_ITERS" long
  ids+=("$j")
done

run report "${common[@]}" --dependency="afterok:$(IFS=:; echo "${ids[*]}")" --output="$WORK/slurm_logs/%x-%j.out" \
  "$EXP_ROOT/slurm/p2_ppo_maniskill_report.sbatch" long
