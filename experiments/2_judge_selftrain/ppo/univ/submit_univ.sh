#!/usr/bin/env bash
# Submit the universal judge experiment after the start-policy jobs (submitted separately; their ids are read from
# $UNIV_RAW/logs/submissions.txt): photos per task -> pool -> Qwen reward model + 4 decision-model fine-tunes ->
# held-out eval; PPO per task x reward (one seed) as soon as its start policy and judge exist; then the report.
# --dry-run prints the commands only.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/univ_config.sh"
dry=0; if [ "${1:-}" = --dry-run ]; then dry=1; shift; fi
ftonly=0; if [ "${1:-}" = --ft-only ]; then ftonly=1; shift; fi   # resubmit fine-tunes, eval, ft_* PPO and report only
new=""; if [ "${1:-}" = --new ]; then new="${2:?--new start|rest}"; shift 2; fi   # brand-new tasks, judges as they are
xfer=0; if [ "${1:-}" = --xfer ]; then xfer=1; shift; fi        # transfer test: judges retrained without UNIV_HOLDOUT
mlponly=0; if [ "${1:-}" = --mlp-only ]; then mlponly=1; shift; fi # state MLP reward model + its PPO runs + report;
                                                                   # optional 2nd arg: a job the report also waits for
common=(--parsable --account="${ACCOUNT:-robinjia_875}" --partition="${PARTITION:-nlp_hiprio}" --chdir="$EXP_ROOT"
        --output="$WORK/slurm_logs/%x-%j.out")
gpu=(--gres=gpu:rtxa6000:1)
job="$EXP_ROOT/slurm/p2_univ.sbatch"
declare -A START
while read -r _ t id; do START[$t]=$id; done < <(grep "^start " "$UNIV_RAW/logs/submissions.txt")
run() {   # run <var> <sbatch args...>
  local var=$1; shift
  if [ "$dry" = 1 ]; then echo "sbatch ${*: -4}"; printf -v "$var" 12345
  else local _jid; _jid=$(sbatch "$@"); printf -v "$var" "%s" "$_jid"; echo "$var $_jid ${*: -3}" >> "$UNIV_RAW/logs/submissions.txt"; fi
}
dep() { local s; s=$(IFS=:; echo "$*"); echo "--dependency=afterok:$s"; }
photos=()
if [ -n "$new" ]; then
  X=(--variant new)
  if [ "$new" = start ]; then   # start policy, then held-out (test) photos only, per task
    for t in $UNIV_NEW_TASKS; do
      run st "${common[@]}" "${gpu[@]}" --time=8:00:00 --job-name="p2_new_start_${t%-v1}" "$job" "${X[@]}" start "$t"
      run p "${common[@]}" "${gpu[@]}" --time=4:00:00 --job-name="p2_new_photos_${t%-v1}" "$(dep "$st")" "$job" "${X[@]}" photos "$t"
    done
    echo "submitted: start + photos for $UNIV_NEW_TASKS"; exit 0
  fi
  # NEW_AFTER=<jobid>: start only after that job succeeds (e.g. the task's photos job); NEW_REPORT_AFTER: report also waits
  nd=(); [ -n "${NEW_AFTER:-}" ] && nd=("--dependency=afterok:$NEW_AFTER")
  run ev "${common[@]}" "${gpu[@]}" --time=8:00:00 --job-name=p2_new_eval ${nd[@]+"${nd[@]}"} "$job" "${X[@]}" eval; all=("$ev")
  for t in $UNIV_NEW_TASKS; do for r in $UNIV_NEW_REWARDS; do
    run j "${common[@]}" "${gpu[@]}" --time=12:00:00 --job-name="p2_new_${t%-v1}_$r" ${nd[@]+"${nd[@]}"} "$job" "${X[@]}" ppo "$t" "$r"; all+=("$j")
  done; done
  [ -n "${NEW_REPORT_AFTER:-}" ] && all+=("$NEW_REPORT_AFTER")
  run rep "${common[@]}" --time=0:15:00 --mem=4G --job-name=p2_new_report "--dependency=afterany:$(IFS=:; echo "${all[*]}")" "$job" "${X[@]}" report
  echo "submitted: eval, $(( ${#all[@]} - 1 )) PPO runs, report"; exit 0
fi
if [ "$xfer" = 1 ]; then
  X=(--variant xfer)
  run pool "${common[@]}" --time=0:30:00 --mem=8G --job-name=p2_xfer_pool "$job" "${X[@]}" pool
  run rm "${common[@]}" "${gpu[@]}" --time=4:00:00 --job-name=p2_xfer_qwen_rm "$(dep "$pool")" "$job" "${X[@]}" train_rm
  declare -A FT
  for m in elephant joey; do for k in yes outcome; do
    run f "${common[@]}" "${gpu[@]}" --time=4:00:00 --job-name="p2_xfer_ft_${m}_$k" "$(dep "$pool")" "$job" "${X[@]}" ft "$m" "$k"
    FT[${m}_$k]=$f
  done; done
  run ev "${common[@]}" "${gpu[@]}" --time=8:00:00 --job-name=p2_xfer_eval "$(dep "$rm" "${FT[@]}")" "$job" "${X[@]}" eval
  all=("$ev")
  for t in $UNIV_HOLDOUT; do for r in $UNIV_XFER_REWARDS; do
    case "$r" in rm_qwen) d=("$rm") ;; ft_*) IFS=_ read -r _ m q <<< "$r"; d=("${FT[${m}_$([ "$q" = yes ] && echo yes || echo outcome)]}") ;; esac
    run j "${common[@]}" "${gpu[@]}" --time=12:00:00 --job-name="p2_xfer_${t%-v1}_$r" "$(dep "${d[@]}")" "$job" "${X[@]}" ppo "$t" "$r"
    all+=("$j")
  done; done
  run rep "${common[@]}" --time=0:15:00 --mem=4G --job-name=p2_xfer_report "--dependency=afterany:$(IFS=:; echo "${all[*]}")" "$job" "${X[@]}" report
  echo "submitted: pool, Qwen reward model, 4 fine-tunes, eval, $(( ${#all[@]} - 1 )) PPO runs, report"; exit 0
fi
if [ "$mlponly" = 1 ]; then
  run ml "${common[@]}" "${gpu[@]}" --time=1:00:00 --mem=16G --job-name=p2_univ_mlp_rm "$job" train_mlp; all=("$ml")
  for t in $UNIV_TASKS; do
    run j "${common[@]}" "${gpu[@]}" --time=12:00:00 --job-name="p2_univ_${t%-v1}_mlp" "$(dep "$ml")" "$job" ppo "$t" mlp; all+=("$j")
  done
  [ -n "${1:-}" ] && all+=("$1")
  run rep "${common[@]}" --time=0:15:00 --mem=4G --job-name=p2_univ_report "--dependency=afterany:$(IFS=:; echo "${all[*]}")" "$job" report
  echo "submitted: MLP reward model, $(echo $UNIV_TASKS | wc -w) PPO runs, report"; exit 0
fi
if [ "$ftonly" = 1 ]; then
  [ -s "$UNIV_RAW/models/qwen_rm/head.pt" ] && [ -s "$UNIV_RAW/pooled/rows_yes.jsonl" ] || { echo "pool / train_rm not done" >&2; exit 1; }
  declare -A FT; all=()
  for m in elephant joey; do for k in yes outcome; do
    run f "${common[@]}" "${gpu[@]}" --time=4:00:00 --job-name="p2_univ_ft_${m}_$k" "$job" ft "$m" "$k"; FT[${m}_$k]=$f
  done; done
  run ev "${common[@]}" "${gpu[@]}" --time=8:00:00 --job-name=p2_univ_eval "$(dep "${FT[@]}")" "$job" eval; all+=("$ev")
  for t in $UNIV_TASKS; do for r in $UNIV_REWARDS; do
    case "$r" in ft_*) IFS=_ read -r _ m q <<< "$r"
      run j "${common[@]}" "${gpu[@]}" --time=12:00:00 --job-name="p2_univ_${t%-v1}_$r" \
        "$(dep "${FT[${m}_$([ "$q" = yes ] && echo yes || echo outcome)]}")" "$job" ppo "$t" "$r"; all+=("$j") ;;
    esac
  done; done
  run rep "${common[@]}" --time=0:15:00 --mem=4G --job-name=p2_univ_report "--dependency=afterany:$(IFS=:; echo "${all[*]}")" "$job" report
  echo "submitted: 4 fine-tunes, eval, $(( ${#all[@]} - 1 )) PPO runs, report"; exit 0
fi
for t in $UNIV_TASKS; do
  run p "${common[@]}" "${gpu[@]}" --time=4:00:00 --job-name="p2_univ_photos_${t%-v1}" "$(dep "${START[$t]}")" "$job" photos "$t"
  photos+=("$p")
done
run pool "${common[@]}" --time=0:30:00 --mem=8G --job-name=p2_univ_pool "$(dep "${photos[@]}")" "$job" pool
run rm "${common[@]}" "${gpu[@]}" --time=4:00:00 --job-name=p2_univ_qwen_rm "$(dep "$pool")" "$job" train_rm
declare -A FT
for m in elephant joey; do for k in yes outcome; do
  run f "${common[@]}" "${gpu[@]}" --time=4:00:00 --job-name="p2_univ_ft_${m}_$k" "$(dep "$pool")" "$job" ft "$m" "$k"
  FT[${m}_$k]=$f
done; done
run ev "${common[@]}" "${gpu[@]}" --time=8:00:00 --job-name=p2_univ_eval "$(dep "$rm" "${FT[@]}")" "$job" eval
all=("$ev")
for t in $UNIV_TASKS; do for r in $UNIV_REWARDS; do
  d=("${START[$t]}")
  case "$r" in
    rm_qwen) d+=("$rm") ;;
    ft_*) IFS=_ read -r _ m q <<< "$r"; d+=("${FT[${m}_$([ "$q" = yes ] && echo yes || echo outcome)]}") ;;
  esac
  run j "${common[@]}" "${gpu[@]}" --time=12:00:00 --job-name="p2_univ_${t%-v1}_$r" "$(dep "${d[@]}")" "$job" ppo "$t" "$r"
  all+=("$j")
done; done
run rep "${common[@]}" --time=0:15:00 --mem=4G --job-name=p2_univ_report "--dependency=afterany:$(IFS=:; echo "${all[*]}")" "$job" report
echo "submitted: ${#photos[@]} photo jobs, pool, Qwen reward model, ${#FT[@]} fine-tunes, eval, $(( ${#all[@]} - 1 )) PPO runs, report"
