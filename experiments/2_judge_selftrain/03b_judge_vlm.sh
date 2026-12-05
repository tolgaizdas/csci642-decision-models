#!/usr/bin/env bash
# Step 3b (GPU, minutes), baseline: a general VLM (VLM_JUDGE, default Qwen3.5-9B, the model Elephant-1 is built on)
# grades the same practice photos zero-shot with the same two questions -> $RAW/p<P>/judge_<VLM_TAG>/.
# 04_filters.sh then builds <VLM_TAG>_top{k} etc. from these scores.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"

export HF_HUB_OFFLINE=1

for P in $PRACTICE_SEEDS; do
  out="$RAW/p$P/judge_$VLM_TAG"
  [ -s "$out/scores.jsonl" ] && { echo "exists: $out"; continue; }
  run_logged "$LOGS/judge_${VLM_TAG}_p$P.log" "$PY_DM" "$SRC/judge.py" \
    --rollouts "$RAW/p$P/practice" --model "$VLM_JUDGE" --kind vlm --out "$out"
  cat "$out/metrics.json"
done
