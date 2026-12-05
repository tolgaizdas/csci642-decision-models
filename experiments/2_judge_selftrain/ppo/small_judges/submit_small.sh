#!/usr/bin/env bash
# One GPU job per selected model, then one dependent CPU report. --dry-run prints without sending jobs.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/small_config.sh"
dry=0
if [ "${1:-}" = --dry-run ]; then dry=1; shift; fi
for f in "$PPO_INIT/policy.pt" "$PPO_INIT/demos.npz" "$JUDGE_TRAIN/items.jsonl" "$JUDGE_TEST/items.jsonl"; do
  [ -s "$f" ] || { echo "Missing prerequisite: $f" >&2; exit 1; }
done
for model in $SMALL_MODELS; do
  case "$model" in joey|joey_ft|qwen) ;; *) echo "Unknown smaller model: $model" >&2; exit 1 ;; esac
done
mkdir -p "$PPO_LOGS" "$WORK/slurm_logs"

# Settings the batch jobs need, exported and passed through sbatch --export.
export PPO_INIT PPO_RAW PPO_LOGS PPO_RESULTS PPO_SEEDS PPO_ITERS PPO_EPS PPO_EVAL_N PPO_EVAL_EVERY PPO_PROCS PPO_BC_W PPO_LR
export SMALL_INIT="$PPO_INIT" JOEY QWEN_SMALL QWEN_SMALL_TAG QWEN_SMALL_DIR JUDGE_TRAIN JUDGE_TEST RM_STEPS
export JOEY_FT_DIR JOEY_FT_STEPS JOEY_FT_SEED
pass_env="WORK,VENVS,PY_DM,ONEJEV_DIR,ELEPHANT,PANDA_DIR,OMP_NUM_THREADS,MKL_NUM_THREADS"
pass_env+=",PPO_INIT,PPO_RAW,PPO_LOGS,PPO_RESULTS,PPO_SEEDS,PPO_ITERS,PPO_EPS,PPO_EVAL_N,PPO_EVAL_EVERY"
pass_env+=",PPO_PROCS,PPO_BC_W,PPO_LR"
pass_env+=",SMALL_INIT,JOEY,QWEN_SMALL,QWEN_SMALL_TAG,QWEN_SMALL_DIR,JUDGE_TRAIN,JUDGE_TEST,RM_STEPS"
pass_env+=",JOEY_FT_DIR,JOEY_FT_STEPS,JOEY_FT_SEED"
if [ -n "${QEV_HEAD_DTYPE:-}" ]; then export QEV_HEAD_DTYPE; pass_env+=",QEV_HEAD_DTYPE"; fi
common=(--parsable --account="${ACCOUNT:-robinjia_875}" --partition="${PARTITION:-nlp_hiprio}" --chdir="$EXP_ROOT"
        --output="$WORK/slurm_logs/%x-%j.out" --export="$pass_env")
ids=()
for model in $SMALL_MODELS; do
  cmd=(sbatch "${common[@]}" --job-name="p2_ppo_$model" "$@" "$EXP_ROOT/slurm/p2_ppo_small.sbatch" "$model")
  if [ "$dry" = 1 ]; then
    printf '%q ' "${cmd[@]}"; printf '\n'
    ids+=(12345)
  else
    job=$("${cmd[@]}"); job="${job%%;*}"; ids+=("$job")
    printf '%s %s\n' "$model" "$job" | tee -a "$PPO_LOGS/submissions.txt"
  fi
done
[ "${#ids[@]}" -gt 0 ] || { echo "No SMALL_MODELS selected" >&2; exit 1; }
dep=$(IFS=:; echo "${ids[*]}")
cmd=(sbatch "${common[@]}" --dependency="afterok:$dep" "$EXP_ROOT/slurm/p2_ppo_small_report.sbatch")
if [ "$dry" = 1 ]; then
  printf '%q ' "${cmd[@]}"; printf '\n'
else
  job=$("${cmd[@]}")
  printf 'report %s\n' "$job" | tee -a "$PPO_LOGS/submissions.txt"
fi
