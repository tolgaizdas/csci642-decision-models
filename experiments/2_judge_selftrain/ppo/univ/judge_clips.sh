#!/usr/bin/env bash
# Judge clips (judge_clips.py): seeded probe-style rollouts -> every judge scores the final photos (as run_univ.sh
# probe, plus the zero-shot Qwen and RoboReward baselines) -> rule-picked episodes replayed and rendered as clips.
# Run from experiments/ on a GPU node (or as a job). Finished rollouts and score files are skipped on a rerun.
#   bash 2_judge_selftrain/ppo/univ/judge_clips.sh [task ...]     (default: every task in judge_clips.py CLIPS)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/univ_config.sh"   # PY_MS, PY_DM, ELEPHANT, JOEY, ONEJEV_DIR, MPPO_DIR, UNIV_*
export HF_HUB_OFFLINE=1 MS_ASSET_DIR="${MS_ASSET_DIR:-$WORK/maniskill/data}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
C="$UNIV_RAW/clips"
M="$UNIV_RAW/models"
OUT="$UNIV_RESULTS/videos/judge_clips"
tasks=("$@")
[ ${#tasks[@]} -gt 0 ] || tasks=(PullCube-v1 StackCube-v1 PickCube-v1 TwoRobotStackCube-v1 PlaceSphere-v1)
mkdir -p "$C/logs"

for t in "${tasks[@]}"; do
  D="$C/probe/$t"
  [ -s "$D/items.jsonl" ] || "$PY_MS" "$HERE/judge_clips.py" rollout --raw "$UNIV_RAW" --task "$t" --out "$D" \
    > "$C/logs/rollout_$t.log" 2>&1

  specs=("rm" "elephant_zs=$ELEPHANT" "cfg:joey_zs=$JOEY")
  for m in elephant joey; do
    for k in yes outcome; do
      specs+=("cfg:${m}_${k}ft=$M/${m}_${k}/merged")
    done
  done
  specs+=("vlm:qwen_zs=$UNIV_VLM" "rr:roboreward=$UNIV_RR")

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
    echo "[$(date +%T)] $t $name"
    PYTHONPATH="$ONEJEV_DIR" "$PY_DM" "$MPPO_DIR/ms_rm_eval.py" --data "$D" --task "$t" "${a[@]}" --save_scores \
      --out "$part" > "$C/logs/score_${t}_$name.log" 2>&1
  done
done

"$PY_MS" "$HERE/judge_clips.py" render --raw "$C" --out_dir "$OUT"
