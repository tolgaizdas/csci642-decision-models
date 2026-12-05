#!/usr/bin/env bash
# Step 5 (CPU, ~15 min per run on 8 cores): for every practice seed, rule and training seed: retrain the policy from
# scratch on the 5 demos per task + the kept attempts, then evaluate on the 500 official episodes.
# Finished runs are skipped, so this can be re-run (or split across machines by setting RULES / TRAIN_SEEDS).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"

for P in $PRACTICE_SEEDS; do
  for rule in $RULES; do
    for S in $TRAIN_SEEDS; do
      d="$RAW/p$P/$rule/s$S"
      [ -s "$d/eval/summary.json" ] && { echo "exists: p$P/$rule/s$S"; continue; }

      # Random rules have one draw per training seed; the others one keep-list for all seeds.
      keep="$RAW/p$P/filters/${rule}_s$S.json"
      [ -f "$keep" ] || keep="$RAW/p$P/filters/$rule.json"
      [ -f "$keep" ] || { echo "SKIP p$P/$rule: no keep-list $keep (judge rules need 03_judge.sh)"; continue; }

      run_logged "$LOGS/retrain_p${P}_${rule}_s$S.log" lb "$SRC/libero_bc.py" retrain \
        --demos "$RAW/demos.npz" --k "$K_DEMOS" --add "$RAW/p$P/practice" --keep "$keep" --seed "$S" --out "$d/pol"
      run_logged "$LOGS/eval_p${P}_${rule}_s$S.log" lb "$SRC/libero_bc.py" rollout --policy "$d/pol" --mode eval \
        --procs "$NPROC" --out "$d/eval"
      echo "  p$P/$rule/s$S: $(tr -d '\n ' < "$d/eval/summary.json" | cut -c1-80)"
    done
  done
done
