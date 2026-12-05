#!/usr/bin/env bash
# Each model uses the identical BC init, PPO budget, and seeds. The Qwen judge is trained like the 4B baseline.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/small_config.sh"
model="${1:?usage: run_small.sh joey|joey_ft|qwen|report}"
if [ "$model" = report ]; then bash "$PPO_DIR/03_report.sh"; exit; fi
for f in "$PPO_INIT/policy.pt" "$PPO_INIT/demos.npz" "$JUDGE_TEST/items.jsonl"; do
  [ -s "$f" ] || { echo "Missing prerequisite: $f" >&2; exit 1; }
done
mkdir -p "$PPO_RAW/judge_eval"
case "$model" in
  joey)
    export PPO_JUDGE="qev_cfg:$JOEY" PPO_JUDGE_TAG=joey_zs
    ;;
  joey_ft)
    [ -s "$JUDGE_TRAIN/items.jsonl" ] || { echo "Missing $JUDGE_TRAIN/items.jsonl" >&2; exit 1; }
    mkdir -p "$JOEY_FT_DIR"
    run_logged "$PPO_LOGS/joey_ft_rows.log" ppo_python "$PPO_CODE/judge3d.py" rows \
      "$JUDGE_TRAIN" "$JOEY_FT_DIR/train_onejev.jsonl"
    run_logged "$PPO_LOGS/joey_ft_train.log" ppo_python "$PPO_DIR/../shared/finetune_joey.py" \
      --base "$JOEY" --train "$JOEY_FT_DIR/train_onejev.jsonl" --media-root "$JUDGE_TRAIN" \
      --out "$JOEY_FT_DIR" --onejev "$ONEJEV_DIR" --steps "$JOEY_FT_STEPS" --seed "$JOEY_FT_SEED"
    export PPO_JUDGE="qev_cfg:$JOEY_FT_DIR/merged" PPO_JUDGE_TAG=joey_ft
    ;;
  qwen)
    if [ ! -s "$QWEN_SMALL_DIR/rm_config.json" ]; then
      [ -s "$JUDGE_TRAIN/items.jsonl" ] || { echo "Missing $JUDGE_TRAIN/items.jsonl" >&2; exit 1; }
      run_logged "$PPO_LOGS/${QWEN_SMALL_TAG}_train.log" ppo_python "$PPO_CODE/reward_model.py" train \
        --base "$QWEN_SMALL" --data "$JUDGE_TRAIN" --out "$QWEN_SMALL_DIR" --steps "$RM_STEPS" \
        --seed 0 --rows_per_step 16 --micro_batch 8 --lr 1e-4 --head_lr 1e-3 --warmup 4 --lora_r 32 --lora_alpha 64
    fi
    # Prevent a changed model/budget silently reusing an earlier reward model.
    "$PY_DM" - "$QWEN_SMALL_DIR/rm_config.json" "$QWEN_SMALL" "$RM_STEPS" "$JUDGE_TRAIN" <<'PY'
import json, sys
from pathlib import Path
cfg = json.loads(Path(sys.argv[1]).read_text())
if (
    cfg['base'] != sys.argv[2]
    or cfg['steps'] != int(sys.argv[3])
    or Path(cfg['data']).resolve() != Path(sys.argv[4]).resolve()
):
    raise SystemExit('Reward model settings changed: use a fresh QWEN_SMALL_DIR')
PY
    export PPO_JUDGE="rm:$QWEN_SMALL_DIR" PPO_JUDGE_TAG="$QWEN_SMALL_TAG"
    ;;
  *) echo "Unknown smaller model: $model" >&2; exit 1 ;;
esac

run_logged "$PPO_LOGS/${PPO_JUDGE_TAG}_judge_eval.log" ppo_python "$PPO_CODE/judge3d.py" eval \
  "$JUDGE_TEST" --judge "$PPO_JUDGE" --out "$PPO_RAW/judge_eval/$PPO_JUDGE_TAG.json"
export PPO_REWARDS=judge
bash "$PPO_DIR/02_train.sh"
