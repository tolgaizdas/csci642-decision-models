#!/usr/bin/env bash
# Step 3 (GPU): single-decision accuracy and batch-size-1 latency on the evaluation set (923 decisions).
# The vLLM runs also produce the latency models that charge their thinking time in the closed loop (step 4).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"

mkdir -p "$OFFLINE"
EVAL="$DATA/eval.jsonl"

run_dm() {  # name model
  [ -s "$OFFLINE/$1.jsonl" ] && { echo "exists: $1"; return; }
  run_logged "$LOGS/offline_$1.log" "$PY_DM" "$SRC/offline_eval.py" \
    --policy "dm:$2" --data "$EVAL" --out "$OFFLINE/$1.jsonl"
}

run_vllm() {  # name policy [extra args]
  local name=$1 policy=$2; shift 2
  [ -s "$OFFLINE/$name.jsonl" ] && { echo "exists: $name"; return; }
  VLLM_ENABLE_V1_MULTIPROCESSING=0 run_logged "$LOGS/offline_$name.log" "$PY_VLLM" "$SRC/offline_eval.py" \
    --policy "$policy" --data "$EVAL" "$@" --out "$OFFLINE/$name.jsonl"
}

# Decision models
run_dm elephant_zs "$ELEPHANT"
for s in $FT_SEEDS; do
  run_dm "elephant_ft_s$s" "$RUNS/elephant_ft_s$s/merged"
done

# Ordinary VLM answering with one letter, zero-shot and fine-tuned (all 923 decisions, 40 timed one at a time)
run_vllm "${QWEN_FT_TAG}_zs" "vllm:letter:$QWEN_FT_BASE"
for s in $FT_SEEDS; do
  run_vllm "${QWEN_FT_TAG}_ft_s$s" "vllm:letter:$RUNS/${QWEN_FT_TAG}_ft_s$s/merged"
done

# Reasoning baseline: slow, so 300 decisions for accuracy and 8 timed one at a time (as in the original run)
run_vllm qwen4b_think "vllm:think:$QWEN" --n 300 --n_lat 8

"$PY_DM" "$SRC/summarize_offline.py" "$OFFLINE" --out "$RESULTS/offline_summary.json" \
  | tee "$RESULTS/offline_summary.txt"
