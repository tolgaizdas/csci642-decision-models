#!/usr/bin/env bash
# Step 4 (GPU): closed-loop episodes in the static and the dynamic world for every policy.
#   oracle / random            reference bounds
#   elephant_zs                Elephant-1, no fine-tuning
#   elephant_ft_s<seed>        Elephant-1 fine-tuned (decision model)
#   ${QWEN_FT_TAG}_zs          $QWEN_FT_BASE, no fine-tuning, answers with one letter
#   ${QWEN_FT_TAG}_ft_s<seed>  $QWEN_FT_BASE fine-tuned on the same data (ordinary model), answers with one letter
#   qwen4b_think               Qwen3.5-4B with thinking, $N_THINK episodes (default 48, same scenes as everyone else)
# vLLM policies are charged their own batch-size-1 latency, from the models fitted in step 3.
# Finished runs are skipped, so the script can be re-run after an interruption.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"

OUT="$RESULTS/closed"
mkdir -p "$OUT"
export VLLM_ENABLE_V1_MULTIPROCESSING=0

# The fitted latency model of an offline run, as JSON.
lat() { "$PY_DM" -c "import json; print(json.dumps(json.load(open('$OFFLINE/latency_models.json'))['$1']))"; }

run() {  # name world python policy [extra args]
  local name=$1 world=$2 py=$3 policy=$4; shift 4
  local out="$OUT/${name}_${world}.jsonl"
  [ -s "$out" ] && { echo "exists: ${name}_${world}"; return; }
  local vid=()
  [ -n "$VIDEO_EPS" ] && vid=(--video_eps "$VIDEO_EPS")
  run_logged "$LOGS/closed_${name}_${world}.log" "$py" "$SRC/closed_loop.py" --policy "$policy" --world "$world" \
    --n "$N_EPISODES" ${vid[@]+"${vid[@]}"} "$@" --out "$out"
}

for world in static dynamic; do
  run oracle      $world "$PY_DM" oracle
  run random      $world "$PY_DM" random
  run elephant_zs $world "$PY_DM" "dm:$ELEPHANT"
  for s in $FT_SEEDS; do
    run "elephant_ft_s$s" $world "$PY_DM" "dm:$RUNS/elephant_ft_s$s/merged"
  done

  run "${QWEN_FT_TAG}_zs" $world "$PY_VLLM" "vllm:letter:$QWEN_FT_BASE" --lat "$(lat "${QWEN_FT_TAG}_zs")"
  for s in $FT_SEEDS; do
    run "${QWEN_FT_TAG}_ft_s$s" $world "$PY_VLLM" "vllm:letter:$RUNS/${QWEN_FT_TAG}_ft_s$s/merged" \
      --lat "$(lat "${QWEN_FT_TAG}_ft_s$s")"
  done

  run qwen4b_think $world "$PY_VLLM" "vllm:think:$QWEN" --lat "$(lat qwen4b_think)" --n "$N_THINK"
done
