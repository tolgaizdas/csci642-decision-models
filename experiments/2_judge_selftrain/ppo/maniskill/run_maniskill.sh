#!/usr/bin/env bash
# One ManiSkill PPO run, or one of the preparation steps.
#
#   run_maniskill.sh <reward> <seed>
#       reward: priv | dense | judge_yes | judge_margin | judge | judge01 | rm (1,500-label reward model) | rm_n<N>
#               | {yes,margin}_{elephant,joey}_n<N> (fine-tuned decision-model judge) | {yes,margin}_joey_zs
#               | mlp_n<N> (state-based MLP reward model)
#   run_maniskill.sh init
#   run_maniskill.sh rm_prep [N]       N labelled photos (default 1500) -> train the Qwen3.5-4B reward model -> score
#                                      the shared 500 held-out photos (reward model and zero-shot Elephant)
#   run_maniskill.sh ft_prep <elephant|joey> [N]
#                                      fine-tune the decision model on N labelled photos (yes/no and outcome question,
#                                      one model each) and score the 500 held-out photos
#   run_maniskill.sh mlp_prep [N]      N labelled final states (default 1500) -> train the MLP reward model -> score
#                                      500 held-out states
#   run_maniskill.sh report
#
# MPPO_TAG=long (env) keeps runs, logs and results separate: runs_long/, ppo_maniskill_long/
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/maniskill_config.sh"

ms() { "$PY_MS" "$MPPO_DIR/ms_ppo.py" "$@"; }
TAG="${MPPO_TAG:-}"
RUNS="$MPPO_RAW/runs${TAG:+_$TAG}"
RESULTS="$MPPO_RESULTS${TAG:+_$TAG}"
TEST="$MPPO_RAW/rm_data/test"   # one held-out photo set for every reward model

# rm_names N: set RM_DATA, RM_DIR and RM_TAG for an N-label reward model
rm_names() {
  if [ "$1" = 1500 ]; then
    RM_DATA="$MPPO_RM_DATA" RM_DIR="$MPPO_RM" RM_TAG=""
  else
    RM_DATA="$MPPO_RAW/rm_data_n$1" RM_DIR="$MPPO_RAW/models/qwen4b_rm_n$1" RM_TAG="_n$1"
  fi
}
ft_dir() { echo "$MPPO_RAW/models/${1}_${2}_n$3"; }   # ft_dir <elephant|joey> <yes|outcome> N
ft_base() { if [ "$1" = joey ]; then echo "$JOEY"; else echo "$ELEPHANT"; fi; }

case "${1:-}" in
  mlp_prep)
    n="${2:-1500}"
    d="$MPPO_RAW/mlp_data"; [ "$n" = 1500 ] || d="$MPPO_RAW/mlp_data_n$n"
    [ -s "$MPPO_INIT/policy.pt" ] || { echo "Missing $MPPO_INIT/policy.pt (run_maniskill.sh init)" >&2; exit 1; }
    if [ ! -s "$d/train/items.jsonl" ]; then
      test_n=500; [ "$n" = 1500 ] || test_n=0   # one held-out set of final states for every MLP reward model
      [ "$test_n" = 500 ] || [ -s "$MPPO_RAW/mlp_data/test/items.jsonl" ] \
        || { echo "Run mlp_prep 1500 first" >&2; exit 1; }
      run_logged "$MPPO_RAW/logs/mlp_states_n$n.log" ms photos --state_only --task "$MPPO_TASK" --init "$MPPO_INIT" \
        --horizon "$MPPO_HORIZON" --train_n "$n" --test_n "$test_n" --out "$d"
    fi
    m="$MPPO_RAW/models/mlp_rm_n$n"
    run_logged "$MPPO_RAW/logs/mlp_rm_n$n.log" ms mlp_rm --task "$MPPO_TASK" --data "$d/train" \
      --test "$MPPO_RAW/mlp_data/test" --out "$m"
    mkdir -p "$MPPO_RESULTS"
    cp "$m/heldout.json" "$MPPO_RESULTS/mlp_rm_heldout_n$n.json"
    cat "$m/heldout.json"; exit ;;

  ft_prep)
    model="${2:?elephant|joey}"
    n="${3:-1500}"
    rm_names "$n"
    [ -s "$RM_DATA/train/items.jsonl" ] || { echo "Missing $RM_DATA (run_maniskill.sh rm_prep $n)" >&2; exit 1; }
    epochs=$(( (MPPO_FT_STEPS * 16 + n - 1) / n ))   # enough passes for the full step budget
    dec=()
    for kind in yes outcome; do
      d=$(ft_dir "$model" "$kind" "$n")
      mkdir -p "$d"
      [ -s "$d/train_rows.jsonl" ] || "$PY_MS" "$MPPO_DIR/ms_sft_rows.py" "$RM_DATA/train" --kind "$kind" \
        --task "$MPPO_TASK" --out "$d/train_rows.jsonl"
      PYTHONPATH="$ONEJEV_DIR" run_logged "$MPPO_RAW/logs/ft_${model}_${kind}_n$n.log" "$PY_DM" \
        "$MPPO_DIR/../shared/finetune_joey.py" \
        --base "$(ft_base "$model")" --train "$d/train_rows.jsonl" --media-root "$RM_DATA/train" --out "$d" \
        --onejev "$ONEJEV_DIR" --steps "$MPPO_FT_STEPS" --epochs "$epochs" --seed 0
      grep -E "done:" "$MPPO_RAW/logs/ft_${model}_${kind}_n$n.log" || true
      dec+=(--decision "cfg:${model}_${kind}ft_n$n=$d/merged")   # fine-tuned: served as trained (configured engine)
    done
    # Zero-shot reference, once: Joey (configured, as always served) and Elephant on the configured engine
    # (its PPO runs used the plain one).
    if [ "$n" = 1500 ]; then
      dec+=(--decision "cfg:${model}_zs_cfg=$(ft_base "$model")")
    fi
    PYTHONPATH="$ONEJEV_DIR" run_logged "$MPPO_RAW/logs/ft_eval_${model}_n$n.log" "$PY_DM" "$MPPO_DIR/ms_rm_eval.py" \
      --data "$TEST" "${dec[@]}" --task "$MPPO_TASK" --out "$MPPO_RESULTS/judge_heldout_${model}_n$n.json"
    grep -E "^(elephant|joey)" "$MPPO_RAW/logs/ft_eval_${model}_n$n.log"; exit ;;

  report)
    "$PY_MS" "$MPPO_DIR/../shared/ppo_report.py" --runs "$RUNS" --out "$RESULTS" --maniskill; exit ;;

  rm_prep)
    n="${2:-1500}"
    rm_names "$n"
    [ -s "$MPPO_INIT/policy.pt" ] || { echo "Missing $MPPO_INIT/policy.pt (run_maniskill.sh init)" >&2; exit 1; }
    if [ ! -s "$RM_DATA/train/items.jsonl" ]; then
      test_n=500; [ "$n" = 1500 ] || test_n=0   # smaller sets reuse the 1,500-label set's held-out photos
      [ "$test_n" = 500 ] || [ -s "$TEST/items.jsonl" ] || { echo "Missing $TEST (run rm_prep 1500 first)" >&2; exit 1; }
      run_logged "$MPPO_RAW/logs/rm_photos$RM_TAG.log" ms photos --task "$MPPO_TASK" --init "$MPPO_INIT" \
        --horizon "$MPPO_HORIZON" --train_n "$n" --test_n "$test_n" --out "$RM_DATA"
    fi
    state=$(cd "$MPPO_DIR" && "$PY_MS" -c "from ms_ppo import TASKS; print(TASKS['$MPPO_TASK']['state'])" 2>/dev/null)
    if [ ! -s "$RM_DIR/head.pt" ]; then
      (cd "$EXP_ROOT/../dmrobot3d" && run_logged "$MPPO_RAW/logs/rm_train$RM_TAG.log" "$PY_DM" reward_model.py train \
         --base "$MPPO_RM_BASE" --data "$RM_DATA/train" --out "$RM_DIR" --state "$state")
    fi
    el=(--elephant "$ELEPHANT"); [ "$n" = 1500 ] || el=()   # Elephant's held-out scores do not depend on N
    PYTHONPATH="$ONEJEV_DIR" run_logged "$MPPO_RAW/logs/rm_eval$RM_TAG.log" "$PY_DM" "$MPPO_DIR/ms_rm_eval.py" \
      --data "$TEST" --rm "$RM_DIR" ${el[@]+"${el[@]}"} --task "$MPPO_TASK" --out "$MPPO_RESULTS/rm_heldout$RM_TAG.json"
    cat "$MPPO_RESULTS/rm_heldout$RM_TAG.json"; exit ;;

  init)
    if [ -s "$MPPO_INIT/policy.pt" ]; then
      echo "exists: $MPPO_INIT"
      exit 0
    fi
    run_logged "$MPPO_RAW/logs/init.log" ms import --task "$MPPO_TASK" --ckpt "$MPPO_CKPT" --horizon "$MPPO_HORIZON" \
      --out "$MPPO_INIT"
    cat "$MPPO_INIT/eval.json"; exit ;;
esac

# --- One PPO run ---
reward="${1:?usage: run_maniskill.sh <reward> <seed> | init | rm_prep [N] | report}"
seed="${2:?seed}"
[ -s "$MPPO_INIT/policy.pt" ] || { echo "Missing $MPPO_INIT/policy.pt (run_maniskill.sh init)" >&2; exit 1; }
out="$RUNS/$reward/s$seed"
if [ -s "$out/policy.pt" ]; then
  echo "exists: $out"
  exit 0
fi
rm -rf "$out"   # an interrupted run restarts from the initial policy

# The reward's algorithm name in ms_ppo.py and the judge it needs.
judge=()
algo_reward="$reward"
case "$reward" in
  judge*)
    judge=(--judge "$ELEPHANT" --judge_py "$PY_DM" --onejev "$ONEJEV_DIR") ;;
  yes_*|margin_*)   # decision-model judge: <yes|margin>_<elephant|joey>_<n<N>|zs>
    IFS=_ read -r q model lab <<< "$reward"
    algo_reward="judge_$q"
    cfg=(--judge_configured)   # fine-tuned models (and Joey) are served as trained
    if [ "$lab" = zs ]; then
      jm=$(ft_base "$model")
    else
      jm="$(ft_dir "$model" "$([ "$q" = yes ] && echo yes || echo outcome)" "${lab#n}")/merged"
      [ -s "$jm/config.json" ] || { echo "Missing $jm (run_maniskill.sh ft_prep $model ${lab#n})" >&2; exit 1; }
    fi
    judge=(--judge "$jm" ${cfg[@]+"${cfg[@]}"} --judge_py "$PY_DM" --onejev "$ONEJEV_DIR") ;;
  mlp_n*)
    m="$MPPO_RAW/models/mlp_rm_${reward#mlp_}/mlp_rm.pt"
    [ -s "$m" ] || { echo "Missing $m (run_maniskill.sh mlp_prep ${reward#mlp_n})" >&2; exit 1; }
    judge=(--mlp_rm "$m"); algo_reward=mlp_rm ;;
  rm|rm_n*)
    n=1500; [ "$reward" = rm ] || n="${reward#rm_n}"
    rm_names "$n"
    [ -s "$RM_DIR/head.pt" ] || { echo "Missing $RM_DIR (run_maniskill.sh rm_prep $n)" >&2; exit 1; }
    judge=(--rm "$RM_DIR" --judge_py "$PY_DM" --onejev "$ONEJEV_DIR"); algo_reward=rm ;;
esac

log="$MPPO_RAW/logs/${reward}_s$seed${TAG:+_$TAG}.log"
run_logged "$log" ms ppo --task "$MPPO_TASK" --init "$MPPO_INIT" --reward "$algo_reward" \
  ${judge[@]+"${judge[@]}"} --seed "$seed" --horizon "$MPPO_HORIZON" --iters "$MPPO_ITERS" --eps "$MPPO_EPS" \
  --eval_every "$MPPO_EVAL_EVERY" --init_std "$MPPO_INIT_STD" --lr "$MPPO_LR" --target_kl "$MPPO_TARGET_KL" --out "$out"
grep -E "^eval" "$log" | tail -2
