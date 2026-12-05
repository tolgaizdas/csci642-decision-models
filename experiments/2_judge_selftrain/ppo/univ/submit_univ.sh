#!/usr/bin/env bash
# Submit the universal judge experiment after the start-policy jobs (submitted separately; their ids are read from
# $UNIV_RAW/logs/submissions.txt):
#   photos per task -> pool -> Qwen reward model + 4 decision-model fine-tunes -> held-out eval;
#   PPO per task x reward (one seed) as soon as its start policy and judge exist; then the report.
#
# Options (in this order; at most one of the modes):
#   --dry-run        print the commands only
#   --ft-only        resubmit the fine-tunes, eval, ft_* PPO and report only
#   --new start|rest brand-new tasks, judges as they are
#   --xfer           transfer test: judges retrained without UNIV_HOLDOUT
#   --baselines      off-the-shelf judges (UNIV_BASE_REWARDS): smoke test, then eval + PPO on the 6 tasks and
#                    UNIV_BASE_NEW_TASKS
#   --qwen-ft        Qwen3.5-4B fine-tuned as a judge: 2 fine-tunes -> evals + PPO -> reports
#   --rm9            Qwen3.5-9B reward model: train -> evals + PPO -> reports
#   --mlp-only [ID]  state MLP reward model + its PPO runs + report; the report also waits for job ID if given
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/univ_config.sh"

dry=0; if [ "${1:-}" = --dry-run ]; then dry=1; shift; fi
ftonly=0; if [ "${1:-}" = --ft-only ]; then ftonly=1; shift; fi
new=""; if [ "${1:-}" = --new ]; then new="${2:?--new start|rest}"; shift 2; fi
xfer=0; if [ "${1:-}" = --xfer ]; then xfer=1; shift; fi
base=0; if [ "${1:-}" = --baselines ]; then base=1; shift; fi
qft=0; if [ "${1:-}" = --qwen-ft ]; then qft=1; shift; fi
rm9=0; if [ "${1:-}" = --rm9 ]; then rm9=1; shift; fi
mlponly=0; if [ "${1:-}" = --mlp-only ]; then mlponly=1; shift; fi

common=(--parsable --account="${ACCOUNT:-robinjia_875}" --partition="${PARTITION:-nlp_hiprio}" --chdir="$EXP_ROOT"
        --output="$WORK/slurm_logs/%x-%j.out")
gpu=(--gres=gpu:rtxa6000:1)
job="$EXP_ROOT/slurm/p2_univ.sbatch"

declare -A START   # task -> start-policy job id
while read -r _ t id; do
  START[$t]=$id
done < <(grep "^start " "$UNIV_RAW/logs/submissions.txt")

# run <var> <sbatch args...>: submit and store the job id in <var> (logged to submissions.txt)
run() {
  local var=$1; shift
  if [ "$dry" = 1 ]; then
    echo "sbatch ${*: -4}"
    printf -v "$var" 12345
  else
    local _jid
    _jid=$(sbatch "$@")
    printf -v "$var" "%s" "$_jid"
    echo "$var $_jid ${*: -3}" >> "$UNIV_RAW/logs/submissions.txt"
  fi
}

dep() { local s; s=$(IFS=:; echo "$*"); echo "--dependency=afterok:$s"; }     # start after all succeed
after_all() { local s; s=$(IFS=:; echo "$*"); echo "--dependency=afterany:$s"; }  # start after all end
ft_kind() { [ "$1" = yes ] && echo yes || echo outcome; }   # reward question -> fine-tune kind

photos=()

# --- Brand-new tasks ---
if [ -n "$new" ]; then
  X=(--variant new)
  if [ "$new" = start ]; then   # start policy, then held-out (test) photos only, per task
    for t in $UNIV_NEW_TASKS; do
      run st "${common[@]}" "${gpu[@]}" --time=8:00:00 --job-name="p2_new_start_${t%-v1}" "$job" "${X[@]}" start "$t"
      run p "${common[@]}" "${gpu[@]}" --time=4:00:00 --job-name="p2_new_photos_${t%-v1}" "$(dep "$st")" \
        "$job" "${X[@]}" photos "$t"
    done
    echo "submitted: start + photos for $UNIV_NEW_TASKS"; exit 0
  fi

  # NEW_AFTER=<jobid>: start only after that job succeeds (e.g. the task's photos job); NEW_REPORT_AFTER: report also waits
  nd=(); [ -n "${NEW_AFTER:-}" ] && nd=("--dependency=afterok:$NEW_AFTER")
  run ev "${common[@]}" "${gpu[@]}" --time=8:00:00 --job-name=p2_new_eval ${nd[@]+"${nd[@]}"} "$job" "${X[@]}" eval
  all=("$ev")
  for t in $UNIV_NEW_TASKS; do
    for r in $UNIV_NEW_REWARDS; do
      run j "${common[@]}" "${gpu[@]}" --time=12:00:00 --job-name="p2_new_${t%-v1}_$r" ${nd[@]+"${nd[@]}"} \
        "$job" "${X[@]}" ppo "$t" "$r"
      all+=("$j")
    done
  done
  [ -n "${NEW_REPORT_AFTER:-}" ] && all+=("$NEW_REPORT_AFTER")
  run rep "${common[@]}" --time=0:15:00 --mem=4G --job-name=p2_new_report "$(after_all "${all[@]}")" \
    "$job" "${X[@]}" report
  echo "submitted: eval, $(( ${#all[@]} - 1 )) PPO runs, report"; exit 0
fi

# --- Transfer test ---
if [ "$xfer" = 1 ]; then
  X=(--variant xfer)
  run pool "${common[@]}" --time=0:30:00 --mem=8G --job-name=p2_xfer_pool "$job" "${X[@]}" pool
  run rm "${common[@]}" "${gpu[@]}" --time=4:00:00 --job-name=p2_xfer_qwen_rm "$(dep "$pool")" "$job" "${X[@]}" train_rm
  declare -A FT
  for m in elephant joey; do
    for k in yes outcome; do
      run f "${common[@]}" "${gpu[@]}" --time=4:00:00 --job-name="p2_xfer_ft_${m}_$k" "$(dep "$pool")" \
        "$job" "${X[@]}" ft "$m" "$k"
      FT[${m}_$k]=$f
    done
  done
  run ev "${common[@]}" "${gpu[@]}" --time=8:00:00 --job-name=p2_xfer_eval "$(dep "$rm" "${FT[@]}")" \
    "$job" "${X[@]}" eval
  all=("$ev")
  for t in $UNIV_HOLDOUT; do
    for r in $UNIV_XFER_REWARDS; do
      case "$r" in
        rm_qwen) d=("$rm") ;;
        ft_*) IFS=_ read -r _ m q <<< "$r"; d=("${FT[${m}_$(ft_kind "$q")]}") ;;
      esac
      run j "${common[@]}" "${gpu[@]}" --time=12:00:00 --job-name="p2_xfer_${t%-v1}_$r" "$(dep "${d[@]}")" \
        "$job" "${X[@]}" ppo "$t" "$r"
      all+=("$j")
    done
  done
  run rep "${common[@]}" --time=0:15:00 --mem=4G --job-name=p2_xfer_report "$(after_all "${all[@]}")" \
    "$job" "${X[@]}" report
  echo "submitted: pool, Qwen reward model, 4 fine-tunes, eval, $(( ${#all[@]} - 1 )) PPO runs, report"; exit 0
fi

# --- Off-the-shelf baselines ---
if [ "$base" = 1 ]; then
  run sm "${common[@]}" "${gpu[@]}" --time=1:00:00 --job-name=p2_base_smoke "$job" smoke_base
  for v in main new; do
    X=()
    tasks="$UNIV_TASKS"
    if [ "$v" = new ]; then
      X=(--variant new)
      tasks="$UNIV_BASE_NEW_TASKS"
    fi
    run ev "${common[@]}" "${gpu[@]}" --time=8:00:00 --job-name="p2_base_eval_$v" "$(dep "$sm")" \
      "$job" ${X[@]+"${X[@]}"} eval
    all=("$ev")
    for t in $tasks; do
      for r in $UNIV_BASE_REWARDS; do
        run j "${common[@]}" "${gpu[@]}" --time=12:00:00 --job-name="p2_base_${t%-v1}_$r" "$(dep "$sm")" \
          "$job" ${X[@]+"${X[@]}"} ppo "$t" "$r"
        all+=("$j")
      done
    done
    run rep "${common[@]}" --time=0:15:00 --mem=4G --job-name="p2_base_report_$v" "$(after_all "${all[@]}")" \
      "$job" ${X[@]+"${X[@]}"} report
  done
  n_ppo=$(( ($(echo $UNIV_TASKS $UNIV_BASE_NEW_TASKS | wc -w)) * $(echo $UNIV_BASE_REWARDS | wc -w) ))
  echo "submitted: smoke test, then 2 evals, $n_ppo PPO runs, 2 reports"; exit 0
fi

# --- Qwen3.5-4B fine-tuned as a judge ---
if [ "$qft" = 1 ]; then
  run fy "${common[@]}" "${gpu[@]}" --time=4:00:00 --job-name=p2_qft_yes "$job" ft_qwen yes
  run fo "${common[@]}" "${gpu[@]}" --time=4:00:00 --job-name=p2_qft_outcome "$job" ft_qwen outcome
  for v in main new; do
    X=()
    tasks="$UNIV_RM9_TASKS"
    if [ "$v" = new ]; then
      X=(--variant new)
      tasks="$UNIV_BASE_NEW_TASKS"
    fi
    run ev "${common[@]}" "${gpu[@]}" --time=4:00:00 --job-name="p2_qft_eval_$v" "$(dep "$fy" "$fo")" \
      "$job" ${X[@]+"${X[@]}"} eval
    all=("$ev")
    for t in $tasks; do
      for r in ft_qwen_yes ft_qwen_margin; do
        d="$fy"; [ "$r" = ft_qwen_margin ] && d="$fo"
        run j "${common[@]}" "${gpu[@]}" --time=12:00:00 --job-name="p2_qft_${t%-v1}_${r#ft_qwen_}" "$(dep "$d")" \
          "$job" ${X[@]+"${X[@]}"} ppo "$t" "$r"
        all+=("$j")
      done
    done
    run rep "${common[@]}" --time=0:15:00 --mem=4G --job-name="p2_qft_report_$v" "$(after_all "${all[@]}")" \
      "$job" ${X[@]+"${X[@]}"} report
  done
  n_ppo=$(( 2 * $(echo $UNIV_RM9_TASKS $UNIV_BASE_NEW_TASKS | wc -w) ))
  echo "submitted: 2 Qwen fine-tunes, 2 evals, $n_ppo PPO runs, 2 reports"; exit 0
fi

# --- Qwen3.5-9B reward model ---
if [ "$rm9" = 1 ]; then
  run tr "${common[@]}" "${gpu[@]}" --time=6:00:00 --job-name=p2_rm9_train "$job" train_rm9
  for v in main new; do
    X=()
    tasks="$UNIV_RM9_TASKS"
    if [ "$v" = new ]; then
      X=(--variant new)
      tasks="$UNIV_BASE_NEW_TASKS"
    fi
    run ev "${common[@]}" "${gpu[@]}" --time=4:00:00 --job-name="p2_rm9_eval_$v" "$(dep "$tr")" \
      "$job" ${X[@]+"${X[@]}"} eval
    all=("$ev")
    for t in $tasks; do
      run j "${common[@]}" "${gpu[@]}" --time=12:00:00 --job-name="p2_rm9_${t%-v1}" "$(dep "$tr")" \
        "$job" ${X[@]+"${X[@]}"} ppo "$t" rm_qwen9b
      all+=("$j")
    done
    run rep "${common[@]}" --time=0:15:00 --mem=4G --job-name="p2_rm9_report_$v" "$(after_all "${all[@]}")" \
      "$job" ${X[@]+"${X[@]}"} report
  done
  n_ppo=$(echo $UNIV_RM9_TASKS $UNIV_BASE_NEW_TASKS | wc -w)
  echo "submitted: 9B reward model training, 2 evals, $n_ppo PPO runs, 2 reports"; exit 0
fi

# --- State MLP reward model ---
if [ "$mlponly" = 1 ]; then
  run ml "${common[@]}" "${gpu[@]}" --time=1:00:00 --mem=16G --job-name=p2_univ_mlp_rm "$job" train_mlp
  all=("$ml")
  for t in $UNIV_TASKS; do
    run j "${common[@]}" "${gpu[@]}" --time=12:00:00 --job-name="p2_univ_${t%-v1}_mlp" "$(dep "$ml")" "$job" ppo "$t" mlp
    all+=("$j")
  done
  [ -n "${1:-}" ] && all+=("$1")
  run rep "${common[@]}" --time=0:15:00 --mem=4G --job-name=p2_univ_report "$(after_all "${all[@]}")" "$job" report
  echo "submitted: MLP reward model, $(echo $UNIV_TASKS | wc -w) PPO runs, report"; exit 0
fi

# --- Fine-tunes only (pool and reward model already done) ---
if [ "$ftonly" = 1 ]; then
  [ -s "$UNIV_RAW/models/qwen_rm/head.pt" ] && [ -s "$UNIV_RAW/pooled/rows_yes.jsonl" ] \
    || { echo "pool / train_rm not done" >&2; exit 1; }
  declare -A FT
  all=()
  for m in elephant joey; do
    for k in yes outcome; do
      run f "${common[@]}" "${gpu[@]}" --time=4:00:00 --job-name="p2_univ_ft_${m}_$k" "$job" ft "$m" "$k"
      FT[${m}_$k]=$f
    done
  done
  run ev "${common[@]}" "${gpu[@]}" --time=8:00:00 --job-name=p2_univ_eval "$(dep "${FT[@]}")" "$job" eval
  all+=("$ev")
  for t in $UNIV_TASKS; do
    for r in $UNIV_REWARDS; do
      case "$r" in
        ft_*)
          IFS=_ read -r _ m q <<< "$r"
          run j "${common[@]}" "${gpu[@]}" --time=12:00:00 --job-name="p2_univ_${t%-v1}_$r" \
            "$(dep "${FT[${m}_$(ft_kind "$q")]}")" "$job" ppo "$t" "$r"
          all+=("$j") ;;
      esac
    done
  done
  run rep "${common[@]}" --time=0:15:00 --mem=4G --job-name=p2_univ_report "$(after_all "${all[@]}")" "$job" report
  echo "submitted: 4 fine-tunes, eval, $(( ${#all[@]} - 1 )) PPO runs, report"; exit 0
fi

# --- The full experiment ---
for t in $UNIV_TASKS; do
  run p "${common[@]}" "${gpu[@]}" --time=4:00:00 --job-name="p2_univ_photos_${t%-v1}" "$(dep "${START[$t]}")" \
    "$job" photos "$t"
  photos+=("$p")
done
run pool "${common[@]}" --time=0:30:00 --mem=8G --job-name=p2_univ_pool "$(dep "${photos[@]}")" "$job" pool
run rm "${common[@]}" "${gpu[@]}" --time=4:00:00 --job-name=p2_univ_qwen_rm "$(dep "$pool")" "$job" train_rm

declare -A FT
for m in elephant joey; do
  for k in yes outcome; do
    run f "${common[@]}" "${gpu[@]}" --time=4:00:00 --job-name="p2_univ_ft_${m}_$k" "$(dep "$pool")" "$job" ft "$m" "$k"
    FT[${m}_$k]=$f
  done
done
run ev "${common[@]}" "${gpu[@]}" --time=8:00:00 --job-name=p2_univ_eval "$(dep "$rm" "${FT[@]}")" "$job" eval

all=("$ev")
for t in $UNIV_TASKS; do
  for r in $UNIV_REWARDS; do
    d=("${START[$t]}")   # every PPO run waits for its start policy, and for its judge
    case "$r" in
      rm_qwen) d+=("$rm") ;;
      ft_*) IFS=_ read -r _ m q <<< "$r"; d+=("${FT[${m}_$(ft_kind "$q")]}") ;;
    esac
    run j "${common[@]}" "${gpu[@]}" --time=12:00:00 --job-name="p2_univ_${t%-v1}_$r" "$(dep "${d[@]}")" \
      "$job" ppo "$t" "$r"
    all+=("$j")
  done
done
run rep "${common[@]}" --time=0:15:00 --mem=4G --job-name=p2_univ_report "$(after_all "${all[@]}")" "$job" report
echo "submitted: ${#photos[@]} photo jobs, pool, Qwen reward model, ${#FT[@]} fine-tunes, eval," \
  "$(( ${#all[@]} - 1 )) PPO runs, report"
