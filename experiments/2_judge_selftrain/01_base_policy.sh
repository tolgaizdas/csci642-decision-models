#!/usr/bin/env bash
# Step 1 (CPU): human demos -> starting policy (5 demos per task) -> its success on the 500 official episodes.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"

mkdir -p "$RAW"

if [ ! -s "$RAW/demos.npz" ]; then
  run_logged "$LOGS/extract.log" lb "$SRC/libero_bc.py" extract \
    --hdf5_dir "$LIBERO_DATA" --out "$RAW/demos.npz" --procs "$NPROC"
fi

if [ ! -s "$RAW/base/policy.pt" ]; then
  run_logged "$LOGS/base_train.log" lb "$SRC/libero_bc.py" train \
    --demos "$RAW/demos.npz" --k "$K_DEMOS" --seed 0 --out "$RAW/base"
fi

if [ ! -s "$RAW/base/eval/summary.json" ]; then
  run_logged "$LOGS/base_eval.log" lb "$SRC/libero_bc.py" rollout \
    --policy "$RAW/base" --mode eval --procs "$NPROC" --out "$RAW/base/eval"
fi

cat "$RAW/base/eval/summary.json"
