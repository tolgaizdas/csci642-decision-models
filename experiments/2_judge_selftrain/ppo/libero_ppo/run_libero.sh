#!/usr/bin/env bash
# One LIBERO PPO run:  run_libero.sh <reward> <seed>   |   run_libero.sh report
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/libero_config.sh"
if [ "${1:-}" = report ]; then
  "$PY_LIBERO" "$LPPO_DIR/../shared/ppo_report.py" --runs "$LPPO_RAW/runs" --out "$LPPO_RESULTS" --libero; exit
fi

reward="${1:?usage: run_libero.sh <reward> <seed> | report}"
seed="${2:?seed}"
for f in "$LPPO_INIT/policy.pt" "$LPPO_DEMOS"; do
  [ -s "$f" ] || { echo "Missing $f (run 01_base_policy.sh)" >&2; exit 1; }
done
out="$LPPO_RAW/runs/$reward/s$seed"
if [ -s "$out/policy.pt" ]; then
  echo "exists: $out"
  exit 0
fi
rm -rf "$out"   # an interrupted run restarts from the BC policy

judge=()
case "$reward" in
  judge*) judge=(--judge "$ELEPHANT" --judge_py "$PY_DM" --onejev "$ONEJEV_DIR") ;;
esac
run_logged "$LPPO_RAW/logs/${reward}_s$seed.log" lb "$LPPO_DIR/libero_ppo.py" --init "$LPPO_INIT" --demos "$LPPO_DEMOS" \
  --reward "$reward" ${judge[@]+"${judge[@]}"} --seed "$seed" --iters "$LPPO_ITERS" --eps "$LPPO_EPS" \
  --eval_every "$LPPO_EVAL_EVERY" --target_kl "$LPPO_TARGET_KL" --init_std "$LPPO_INIT_STD" --lr "$LPPO_LR" \
  --procs "$NPROC" --out "$out"
grep -E "^eval" "$LPPO_RAW/logs/${reward}_s$seed.log" | tail -2
