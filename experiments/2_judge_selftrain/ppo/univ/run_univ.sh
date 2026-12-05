#!/usr/bin/env bash
# Universal judge experiment (one PPO seed).
#
#   run_univ.sh start <task>        start policy: the released checkpoint if it finishes >= UNIV_MIN_START of episodes
#                                   in success, else dense-reward PPO from it, keeping the first checkpoint
#                                   >= UNIV_TARGET_START (or the best one, reported as such).
#                                   Writes $UNIV_RAW/<task>/start.json and init/.
#   run_univ.sh photos <task>       labelled photos (train/test) from the start policy and the dense-reward checkpoints
#   run_univ.sh pool                pool every task's train photos; OneJev rows for the yes/no and outcome questions
#   run_univ.sh train_rm            one Qwen3.5-4B reward model on the pooled photos
#   run_univ.sh train_rm9           the same with Qwen3.5-9B (UNIV_RM9_BASE) -> models/qwen9b_rm; PPO reward rm_qwen9b
#   run_univ.sh train_mlp           one state MLP reward model on the pooled final states (padded + task one-hot)
#   run_univ.sh ft <elephant|joey> <yes|outcome>
#                                   fine-tune a decision model on the pooled rows
#   run_univ.sh ft_qwen <yes|outcome>
#                                   fine-tune Qwen3.5-4B (UNIV_VLM) as a judge on the same rows as the decision models
#                                   -> models/qwen_<kind>/merged; PPO rewards ft_qwen_yes, ft_qwen_margin
#   run_univ.sh eval                held-out accuracy of every judge on every task
#   run_univ.sh ppo <task> <reward> reward: priv | dense | {zs,ft}_{elephant,joey}_{yes,margin} | rm_qwen | mlp
#                                   | vlm_{yes,margin} (UNIV_VLM zero-shot) | roboreward (UNIV_RR)
#   run_univ.sh probe <task>        final photos of every PPO run scored by every judge (univ_figures.py)
#   run_univ.sh report
#   run_univ.sh smoke_base          off-the-shelf baselines on PickCube: 16 held-out photos + 2 PPO iterations each
#
# Variants (put first):
#   --variant new <cmd> ...         brand-new tasks (UNIV_NEW_TASKS): start / photos (test only) / eval / ppo / report,
#                                   with every judge exactly as trained on the six tasks (logs/new, results/.../new)
#   --variant xfer <cmd> ...        transfer test: pool / train_rm / ft / eval / ppo / report without the UNIV_HOLDOUT
#                                   tasks in the training data (separate pooled_xfer, models_xfer, runs_xfer, logs/xfer,
#                                   results/maniskill_univ/xfer); PPO and the report cover the held-out tasks
set -euo pipefail

V=""
if [ "${1:-}" = --variant ]; then
  V="${2:?variant name}"
  shift 2
fi
source "$(dirname "${BASH_SOURCE[0]}")/univ_config.sh"

TRAIN_TASKS="$UNIV_TASKS"
RUNS=runs
LOGS="$UNIV_RAW/logs"
MSFX=""
case "$V" in
  "") ;;
  xfer)   # judges retrained without the UNIV_HOLDOUT tasks
    TRAIN_TASKS=$(for t in $UNIV_TASKS; do [[ " $UNIV_HOLDOUT " == *" $t "* ]] || printf "%s " "$t"; done)
    RUNS="runs_$V"
    LOGS="$LOGS/$V"
    UNIV_RESULTS="$UNIV_RESULTS/$V"
    MSFX="_$V" ;;
  new)    # brand-new tasks, the judges exactly as trained on UNIV_TASKS (no retraining)
    UNIV_TASKS="$UNIV_NEW_TASKS"
    LOGS="$LOGS/$V"
    UNIV_RESULTS="$UNIV_RESULTS/$V" ;;
  *) echo "unknown variant $V" >&2; exit 1 ;;
esac

ms() { "$PY_MS" "$MPPO_DIR/ms_ppo.py" "$@"; }
ft_dir() { echo "$M/${1}_${2}"; }   # ft_dir <elephant|joey> <yes|outcome>
base_of() { if [ "$1" = joey ]; then echo "$JOEY"; else echo "$ELEPHANT"; fi; }

cmd="${1:?usage: see the header}"
task="${2:-}"
T="$UNIV_RAW/$task"
P="$UNIV_RAW/pooled$MSFX"
M="$UNIV_RAW/models$MSFX"
mkdir -p "$LOGS" "$UNIV_RESULTS"

# The task's control mode; only these commands take a task.
control=""
case "$cmd" in
  start|photos|ppo)
    control=$(cd "$MPPO_DIR" && "$PY_MS" -c "from ms_ppo import TASKS; print(TASKS['$task']['control'])" 2>/dev/null) ;;
esac

case "$cmd" in
  photos)
    [ -s "$T/start.json" ] || { echo "Missing $T/start.json (run_univ.sh start $task)" >&2; exit 1; }
    if [ ! -s "$T/data/meta.json" ]; then
      inits="$T/init"
      for f in $(ls "$T"/pretrain/policy_it*.pt 2>/dev/null | sort -V); do
        inits+=",$f"
      done
      train_n="$([ "$V" = new ] && echo 0 || echo "$UNIV_TRAIN_N")"   # new tasks: test photos only
      run_logged "$LOGS/${task}_photos.log" ms photos --task "$task" --init "$inits" --train_n "$train_n" \
        --test_n "$UNIV_TEST_N" --balanced_test --max_batches "${UNIV_MAX_BATCHES:-120}" --out "$T/data"
    fi
    cat "$T/data/meta.json"; exit ;;

  pool)
    mkdir -p "$P"
    : > "$P/items.jsonl"
    for k in yes outcome; do
      : > "$P/rows_$k.jsonl"
    done
    for t in $TRAIN_TASKS; do
      # Image paths relative to the pooled dir; the state vector is dropped.
      "$PY_MS" - "$UNIV_RAW/$t/data/train/items.jsonl" "../$t/data/train/" >> "$P/items.jsonl" <<'PY'
import json, sys
for l in open(sys.argv[1]):
    r = json.loads(l)
    r["image"] = sys.argv[2] + r["image"]
    r.pop("obs", None)
    print(json.dumps(r))
PY
      for k in yes outcome; do
        "$PY_MS" "$MPPO_DIR/ms_sft_rows.py" "$UNIV_RAW/$t/data/train" --kind "$k" --task "$t" \
          --prefix "../$t/data/train/" --append --out "$P/rows_$k.jsonl" 2>/dev/null
      done
    done
    wc -l "$P"/*.jsonl; exit ;;

  train_rm)
    [ -s "$M/qwen_rm/head.pt" ] || (cd "$EXP_ROOT/../dmrobot3d" && run_logged "$LOGS/qwen_rm.log" "$PY_DM" \
      reward_model.py train --base "$MPPO_RM_BASE" --data "$P" --out "$M/qwen_rm" --steps "$UNIV_FT_STEPS")
    exit ;;

  train_rm9)
    # Same data, steps and LoRA as train_rm; 4 photos per forward pass (x4 accumulation = the same 16 rows a step).
    export HF_HUB_OFFLINE=1
    [ -s "$M/qwen9b_rm/head.pt" ] || (cd "$EXP_ROOT/../dmrobot3d" && run_logged "$LOGS/qwen9b_rm.log" "$PY_DM" \
      reward_model.py train --base "$UNIV_RM9_BASE" --data "$P" --out "$M/qwen9b_rm" --steps "$UNIV_FT_STEPS" \
      --micro_batch 4)
    exit ;;

  ft_qwen)
    # An ordinary VLM fine-tuned on exactly the rows and budget of the decision-model fine-tunes (ft).
    kind="${2:?yes|outcome}"
    d="$M/qwen_$kind"
    export HF_HUB_OFFLINE=1
    [ -s "$d/merged/config.json" ] || (cd "$MPPO_DIR" && run_logged "$LOGS/ft_qwen_$kind.log" "$PY_DM" \
      finetune_qwen_judge.py --base "$UNIV_VLM" --rows "$P/rows_$kind.jsonl" --media-root "$P" --out "$d" \
      --steps "$UNIV_FT_STEPS")
    grep -E "done:" "$LOGS/ft_qwen_$kind.log" || true; exit ;;

  train_mlp)
    # Held-out accuracy per task -> $UNIV_RESULTS/parts/<task>_mlp_rm.json (univ_report.py merges the parts).
    tl=$(echo $UNIV_TASKS | tr ' ' ,)
    dirs() {
      for t in $UNIV_TASKS; do printf "%s," "$UNIV_RAW/$t/data/$1"; done | sed 's/,$//'
    }
    [ -s "$M/mlp_rm/mlp_rm.pt" ] || run_logged "$LOGS/mlp_rm.log" ms mlp_rm --tasks "$tl" --data "$(dirs train)" \
      --test "$(dirs test)" --out "$M/mlp_rm"
    mkdir -p "$UNIV_RESULTS/parts"
    "$PY_MS" - "$M/mlp_rm/heldout.json" "$UNIV_RESULTS/parts" <<'PY'
import json, sys
h = json.load(open(sys.argv[1]))
for t, v in h.items():
    json.dump({"mlp_rm": v}, open(f"{sys.argv[2]}/{t}_mlp_rm.json", "w"), indent=1)
    print(t, round(v["acc"], 3))
PY
    exit ;;

  ft)
    model="${2:?elephant|joey}"
    kind="${3:?yes|outcome}"
    d=$(ft_dir "$model" "$kind")
    n=$(wc -l < "$P/rows_$kind.jsonl")
    epochs=$(( (UNIV_FT_STEPS * 16 + n - 1) / n ))
    PYTHONPATH="$ONEJEV_DIR" run_logged "$LOGS/ft_${model}_${kind}.log" "$PY_DM" "$UNIV_DIR/../shared/finetune_joey.py" \
      --base "$(base_of "$model")" --train "$P/rows_$kind.jsonl" --media-root "$P" --out "$d" --onejev "$ONEJEV_DIR" \
      --steps "$UNIV_FT_STEPS" --epochs "$epochs" --seed 0
    grep -E "done:" "$LOGS/ft_${model}_${kind}.log" || true; exit ;;

  probe)
    # Cross-check: 64 final photos each from the start policy and every finished PPO run of <task>, scored by every
    # judge with the raw scores kept -> $UNIV_RAW/probe/<task>/ (univ_figures.py).
    # UNIV_PROBE_BASELINES=1 adds the zero-shot Qwen and RoboReward judges.
    export HF_HUB_OFFLINE=1
    D="$UNIV_RAW/probe/$task"
    mkdir -p "$D"
    if [ ! -s "$D/items.jsonl" ]; then
      pols="start=$T/init"
      for r in "$T/$RUNS"/*/s0; do
        [ -s "$r/policy.pt" ] && pols+=",$(basename "$(dirname "$r")")=$r/policy.pt"
      done
      run_logged "$LOGS/probe_${task}.log" ms probe --task "$task" --policies "$pols" --n "${UNIV_PROBE_N:-64}" --out "$D"
    fi

    specs=("rm" "elephant_zs=$ELEPHANT" "cfg:joey_zs=$JOEY")
    for m in elephant joey; do
      for k in yes outcome; do
        specs+=("cfg:${m}_${k}ft=$(ft_dir "$m" "$k")/merged")
      done
    done
    [ "${UNIV_PROBE_BASELINES:-0}" = 1 ] && specs+=("vlm:qwen_zs=$UNIV_VLM" "rr:roboreward=$UNIV_RR")

    for sp in "${specs[@]}"; do
      name="${sp#*:}"
      name="${name%%=*}"
      part="$D/scores_$name.json"
      [ -s "$part" ] && continue
      case "$sp" in
        rm)    a=(--rm "$M/qwen_rm") ;;
        vlm:*) a=(--vlm "${sp#vlm:}") ;;
        rr:*)  a=(--roboreward "${sp#rr:}") ;;
        *)     a=(--decision "$sp") ;;
      esac
      PYTHONPATH="$ONEJEV_DIR" run_logged "$LOGS/probe_${task}_$name.log" "$PY_DM" "$MPPO_DIR/ms_rm_eval.py" \
        --data "$D" --task "$task" "${a[@]}" --save_scores --out "$part"
    done
    echo "probe $task done"; exit ;;

  smoke_base)
    export HF_HUB_OFFLINE=1
    S="$UNIV_RAW/smoke_base"
    rm -rf "$S"
    mkdir -p "$S"
    t=PickCube-v1
    PYTHONPATH="$ONEJEV_DIR" "$PY_DM" "$MPPO_DIR/ms_rm_eval.py" --data "$UNIV_RAW/$t/data/test" --task "$t" --limit 16 \
      --vlm "qwen_zs=$UNIV_VLM" --roboreward "roboreward=$UNIV_RR" --out "$S/heldout.json"
    for k in vlm:judge_yes vlm:judge_margin roboreward:judge_progress; do
      jm="$([ "${k%%:*}" = vlm ] && echo "$UNIV_VLM" || echo "$UNIV_RR")"
      ms ppo --task "$t" --init "$UNIV_RAW/$t/init" --reward "${k#*:}" --judge "$jm" \
        --judge_kind "${k%%:*}" --judge_py "$PY_DM" --onejev "$ONEJEV_DIR" --seed 0 --iters 2 --eps 32 --eval_n 64 \
        --eval_every 1 --init_std 0.05 --lr 3e-5 --target_kl 0.05 --out "$S/${k//:/_}"
    done
    echo "smoke_base ok"; exit ;;

  eval)
    # One process per judge (GPU memory is not fully released between models), merged per task.
    export HF_HUB_OFFLINE=1   # every model is cached; a node without outbound network otherwise hangs in hub retries
    mkdir -p "$UNIV_RESULTS/parts"
    for t in $UNIV_TASKS; do
      out="$UNIV_RESULTS/heldout_$t.json"   # re-merged every time; finished judges are skipped per part below
      [ -s "$UNIV_RAW/$t/data/test/items.jsonl" ] || { echo "skip $t: no test photos yet"; continue; }

      # The judges to evaluate. Zero-shot judges and baselines do not depend on the variant: xfer skips them.
      specs=("rm")
      [ "$V" = xfer ] || specs+=("elephant_zs=$ELEPHANT" "cfg:joey_zs=$JOEY")
      for m in elephant joey; do
        for k in yes outcome; do
          specs+=("cfg:${m}_${k}ft=$(ft_dir "$m" "$k")/merged")
        done
      done
      [ "$V" = xfer ] || specs+=("vlm:qwen_zs=$UNIV_VLM" "rr:roboreward=$UNIV_RR")   # off-the-shelf baselines
      [ -s "$M/qwen9b_rm/head.pt" ] && specs+=("rm9")
      for k in yes outcome; do
        [ -s "$M/qwen_$k/merged/config.json" ] && specs+=("vlm:qwen_${k}ft=$M/qwen_$k/merged")
      done

      parts=()
      for sp in "${specs[@]}"; do
        name="${sp#*:}"
        name="${name%%=*}"
        part="$UNIV_RESULTS/parts/${t}_$name.json"
        parts+=("$part")
        [ -s "$part" ] && continue   # per judge: adding a judge leaves the finished ones alone
        case "$sp" in
          rm)    a=(--rm "$M/qwen_rm") ;;
          rm9)   a=(--rm "$M/qwen9b_rm" --rm_name qwen9b_rm) ;;
          vlm:*) a=(--vlm "${sp#vlm:}") ;;
          rr:*)  a=(--roboreward "${sp#rr:}") ;;
          *)     a=(--decision "$sp") ;;
        esac
        PYTHONPATH="$ONEJEV_DIR" run_logged "$LOGS/eval_${t}_$name.log" "$PY_DM" "$MPPO_DIR/ms_rm_eval.py" \
          --data "$UNIV_RAW/$t/data/test" --task "$t" "${a[@]}" --out "$part"
      done

      "$PY_MS" - "$out" "${parts[@]}" <<'PY'
import json, sys
d = {}
for p in sys.argv[2:]:
    d.update(json.load(open(p)))
json.dump(d, open(sys.argv[1], "w"), indent=1)
PY
    done; exit ;;

  ppo)
    reward="${3:?reward}"
    out="$T/$RUNS/$reward/s0"
    [ -s "$T/init/policy.pt" ] || { echo "Missing $T/init (run_univ.sh start $task)" >&2; exit 1; }
    if [ -s "$out/policy.pt" ]; then
      echo "exists: $out"
      exit 0
    fi
    rm -rf "$out"

    # The reward's algorithm name in ms_ppo.py and the judge it needs.
    judge=()
    algo="$reward"
    export HF_HUB_OFFLINE=1
    judge_env=(--judge_py "$PY_DM" --onejev "$ONEJEV_DIR")   # the judge runs in the decision-model environment
    case "$reward" in
      priv|dense) ;;
      mlp)
        judge=(--mlp_rm "$M/mlp_rm/mlp_rm.pt"); algo=mlp_rm ;;
      rm_qwen)
        judge=(--rm "$M/qwen_rm" "${judge_env[@]}"); algo=rm ;;
      rm_qwen9b)
        judge=(--rm "$M/qwen9b_rm" "${judge_env[@]}"); algo=rm ;;
      vlm_yes|vlm_margin)
        judge=(--judge "$UNIV_VLM" --judge_kind vlm "${judge_env[@]}"); algo="judge_${reward#vlm_}" ;;
      roboreward)
        judge=(--judge "$UNIV_RR" --judge_kind roboreward "${judge_env[@]}"); algo=judge_progress ;;
      ft_qwen_yes|ft_qwen_margin)
        q="${reward#ft_qwen_}"
        algo="judge_$q"
        kind="$([ "$q" = yes ] && echo yes || echo outcome)"   # the margin reward uses the outcome fine-tune
        judge=(--judge "$M/qwen_$kind/merged" --judge_kind vlm "${judge_env[@]}") ;;
      zs_*|ft_*)
        IFS=_ read -r src model q <<< "$reward"
        algo="judge_$q"
        if [ "$src" = zs ]; then
          jm=$(base_of "$model")
          cfg=()
          [ "$model" = joey ] && cfg=(--judge_configured)
        else
          jm="$(ft_dir "$model" "$([ "$q" = yes ] && echo yes || echo outcome)")/merged"
          cfg=(--judge_configured)
        fi
        judge=(--judge "$jm" ${cfg[@]+"${cfg[@]}"} "${judge_env[@]}") ;;
      *) echo "unknown reward $reward" >&2; exit 1 ;;
    esac

    run_logged "$LOGS/${task}_${reward}.log" ms ppo --task "$task" --init "$T/init" --reward "$algo" \
      ${judge[@]+"${judge[@]}"} --seed 0 --iters "$UNIV_ITERS" --eps 256 --eval_every 20 --init_std 0.05 --lr 3e-5 \
      --target_kl 0.05 --out "$out"
    grep -E "^eval" "$LOGS/${task}_${reward}.log" | tail -2; exit ;;

  report)
    if [ "$V" = xfer ]; then
      "$PY_MS" "$UNIV_DIR/univ_transfer_report.py" --raw "$UNIV_RAW" --main "${UNIV_RESULTS%/$V}" \
        --results "$UNIV_RESULTS" --runs "$RUNS" --holdout $UNIV_HOLDOUT --train $TRAIN_TASKS
      exit
    fi
    "$PY_MS" "$UNIV_DIR/univ_report.py" --raw "$UNIV_RAW" --results "$UNIV_RESULTS" --tasks $UNIV_TASKS; exit ;;

  start)
    if [ -s "$T/start.json" ]; then
      cat "$T/start.json"
      exit 0
    fi

    # 1. A checkpoint to start from: the released one, else ManiSkill's own PPO baseline (v3.0.1) from scratch.
    ck="$UNIV_DEMOS/$task/rl/ppo_${control}_ckpt.pt"
    if [ ! -s "$ck" ]; then
      ck="$T/scratch/runs/scratch/final_ckpt.pt"
      mkdir -p "$T/scratch"
      [ -s "$ck" ] || (cd "$T/scratch" && run_logged "$LOGS/${task}_scratch.log" "$PY_MS" \
        "$UNIV_DIR/../../third_party/maniskill_ppo/ppo.py" \
        --env_id "$task" --control_mode "$control" --exp_name scratch --num_envs 1024 --num_eval_envs 64 \
        --total_timesteps "$UNIV_SCRATCH_STEPS" --update_epochs 8 --no-capture_video --seed 1)
    fi

    # From scratch: evaluate every saved checkpoint with our episode ending and pick the one closest to
    # UNIV_SCRATCH_PICK success (>= UNIV_MIN_START), so PPO has room to improve; the final checkpoint is usually
    # near the ceiling.
    if [[ "$ck" == "$T/scratch/"* ]] && [ ! -s "$T/shipped/policy.pt" ]; then
      for c in $(ls "$T"/scratch/runs/scratch/ckpt_*.pt | sort -V); do
        n=$(basename "$c" .pt)
        [ -s "$T/scratch_eval/$n/eval.json" ] || run_logged "$LOGS/${task}_import_$n.log" ms import --task "$task" \
          --ckpt "$c" --out "$T/scratch_eval/$n"
      done
      pick=$("$PY_MS" - "$T" "$UNIV_MIN_START" "$UNIV_SCRATCH_PICK" <<'PY'
import glob, json, os, sys
T, lo, want = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
evals = glob.glob(f"{T}/scratch_eval/*/eval.json")
ev = {os.path.basename(os.path.dirname(p)): json.load(open(p))["success"] for p in evals}
by_step = dict(sorted(ev.items(), key=lambda kv: int(kv[0].split("_")[1])))
json.dump(by_step, open(f"{T}/scratch_eval/summary.json", "w"), indent=1)
ok = {k: v for k, v in ev.items() if v >= lo}
print(min(ok, key=lambda k: abs(ok[k] - want)) if ok else max(ev, key=ev.get))
PY
)
      echo "from-scratch checkpoint picked: $pick"
      cp -r "$T/scratch_eval/$pick" "$T/shipped"
    fi

    # 2. Use it as is if it already succeeds often enough.
    [ -s "$T/shipped/policy.pt" ] || run_logged "$LOGS/${task}_import.log" ms import --task "$task" --ckpt "$ck" \
      --out "$T/shipped"
    "$PY_MS" - "$T" "$UNIV_MIN_START" <<'PY' && exit 0 || true
import json, os, shutil, sys
T, lo = sys.argv[1], float(sys.argv[2])
ev = json.load(open(f"{T}/shipped/eval.json"))
if ev["success"] < lo:
    sys.exit(1)
shutil.copytree(f"{T}/shipped", f"{T}/init", dirs_exist_ok=True)
if "/scratch/" in ev.get("source", ""):
    src = "from-scratch ManiSkill PPO, " + os.path.basename(ev["source"])
else:
    src = "released checkpoint"
json.dump(dict(source=src, success=ev["success"], usable=True), open(f"{T}/start.json", "w"), indent=1)
print("start:", src, ev["success"])
PY

    # 3. Otherwise dense-reward PPO from it; keep the first checkpoint that reaches UNIV_TARGET_START.
    [ -s "$T/pretrain/log.json" ] && [ -s "$T/pretrain/policy.pt" ] || run_logged "$LOGS/${task}_pretrain.log" ms ppo \
      --task "$task" --init "$T/shipped" --reward dense --iters "$UNIV_PRE_ITERS" --eps "$UNIV_PRE_EPS" --eval_every 10 \
      --init_std 0.05 --lr 3e-5 --target_kl 0.05 --out "$T/pretrain"
    "$PY_MS" - "$T" "$UNIV_TARGET_START" "$UNIV_MIN_START" <<'PY'
import json, shutil, sys
T, target, lo = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
curve = json.load(open(f"{T}/pretrain/log.json"))["curve"]
hit = [c for c in curve if c["success"] >= target]
pick = hit[0] if hit else max(curve, key=lambda c: c["success"])
shutil.copytree(f"{T}/shipped", f"{T}/init", dirs_exist_ok=True)
shutil.copy(f"{T}/pretrain/policy_it{pick['it']}.pt", f"{T}/init/policy.pt")
origin = "from-scratch" if "/scratch/" in json.load(open(f"{T}/shipped/eval.json")).get("source", "") else "released"
out = dict(
    source=f"dense-reward PPO from the {origin} checkpoint, iteration {pick['it']}",
    success=pick["success"],
    usable=pick["success"] >= lo,
    reached_target=bool(hit),
    curve=[(c["it"], c["success"]) for c in curve],
)
json.dump(out, open(f"{T}/start.json", "w"), indent=1)
print("start:", out["source"], pick["success"], "usable" if out["usable"] else "NOT USABLE (reported, kept)")
PY
    ;;

  *) echo "unknown command $cmd" >&2; exit 1 ;;
esac
