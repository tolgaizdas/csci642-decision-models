#!/usr/bin/env bash
# Steps 3-4 (2 GPUs): one GRPO run.   bash 03_grpo.sh <sim|judge|shuffled> <seed>
# Starts from the step-2 warm start SFT_K / SFT_EPOCH. An unfinished run restarts from the warm start.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"
reward="${1:?usage: 03_grpo.sh <sim|judge|shuffled> <seed>}"; seed="${2:?seed}"
ck=$(ls "$SFT_RUNS/k$SFT_K"/checkpoints/*epoch-$(printf %02d "$SFT_EPOCH")-*.pt | head -1)
out="$GRPO_RUNS/k$SFT_K/$reward/s$seed"
if [ -s "$out/iters.jsonl" ] && [ "$(wc -l < "$out/iters.jsonl")" -ge "$GRPO_ITERS" ]; then echo "exists: $out"; exit 0; fi
rm -rf "$out"
run_logged "$LOGS/grpo_k${SFT_K}_${reward}_s$seed.log" mv_py "$SRC/grpo_minivla.py" --repo "$MINIVLA_REPO" --ckpt "$ck" \
  --reward "$reward" --judge-py "$PY_DM" --judge-server "$JUDGE_SERVER" --onejev "$ONEJEV_DIR" --judge-model "$ELEPHANT" \
  --iters "$GRPO_ITERS" --groups "$GRPO_GROUPS" --seed "$seed" --out "$out" $GRPO_EXTRA
