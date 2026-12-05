#!/usr/bin/env bash
# One 80 GB GPU job runs all three PPO seeds, then writes the report. --dry-run prints the command only.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/mammoth_config.sh"
dry=0
if [ "${1:-}" = --dry-run ]; then dry=1; shift; fi
for f in "$PPO_INIT/policy.pt" "$PPO_INIT/demos.npz"; do
  [ -s "$f" ] || { echo "Missing BC-40 prerequisite: $f" >&2; exit 1; }
done
mkdir -p "$PPO_LOGS" "$WORK/slurm_logs"
export PPO_RAW PPO_INIT PPO_LOGS PPO_RESULTS PPO_SEEDS PPO_REWARDS PPO_JUDGE PPO_JUDGE_TAG
export PPO_ITERS PPO_EPS PPO_EVAL_N PPO_EVAL_EVERY PPO_PROCS PPO_BC_W PPO_LR
pass_env="WORK,VENVS,PY_DM,ONEJEV_DIR,ELEPHANT,PANDA_DIR,OMP_NUM_THREADS,MKL_NUM_THREADS"
pass_env+=",PPO_RAW,PPO_INIT,PPO_LOGS,PPO_RESULTS,PPO_SEEDS,PPO_REWARDS,PPO_JUDGE,PPO_JUDGE_TAG"
pass_env+=",PPO_ITERS,PPO_EPS,PPO_EVAL_N,PPO_EVAL_EVERY,PPO_PROCS,PPO_BC_W,PPO_LR"
if [ -n "${QEV_HEAD_DTYPE:-}" ]; then export QEV_HEAD_DTYPE; pass_env+=",QEV_HEAD_DTYPE"; fi
# Match p1_finetune.sbatch: its logs confirm the group's gpu:a100 allocation is an 80 GB A100.
# Do not add Discovery's a100-80gb feature constraint to this partition; check memory at job startup instead.
cmd=(sbatch --parsable --account="${ACCOUNT:-robinjia_875}" --partition="${PARTITION:-nlp_hiprio}" --chdir="$EXP_ROOT"
     --gres=gpu:a100:1 --cpus-per-task=16 --mem=128G --time=12:00:00
     --output="$WORK/slurm_logs/%x-%j.out" --export="$pass_env" "$@" "$EXP_ROOT/slurm/p2_ppo_mammoth.sbatch")
if [ "$dry" = 1 ]; then printf '%q ' "${cmd[@]}"; printf '\n'
else
  job=$("${cmd[@]}"); job="${job%%;*}"
  printf 'mammoth_cor_margin %s\n' "$job" | tee -a "$PPO_LOGS/submissions.txt"
fi
