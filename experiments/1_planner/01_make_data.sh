#!/usr/bin/env bash
# Step 1 (CPU, ~30 min with 8 cores): generate the auto-labelled decision dataset and the fine-tuning rows.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"

if [ -s "$DATA/train_onejev.jsonl" ]; then
  echo "dataset exists: $DATA"
  exit 0
fi

run_logged "$LOGS/make_dataset.log" "$PY_DM" "$SRC/make_dataset.py" --out "$DATA" \
  --eval_eps "$N_EVAL_EPS" --train_eps "$N_TRAIN_EPS" --workers "$NPROC"
"$PY_DM" "$SRC/to_onejev.py" "$DATA/train.jsonl" "$DATA/train_onejev.jsonl"
wc -l "$DATA/train.jsonl" "$DATA/eval.jsonl"
