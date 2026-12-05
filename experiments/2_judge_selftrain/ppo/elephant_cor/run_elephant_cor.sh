#!/usr/bin/env bash
# Elephant-1 + cor_margin reward. zs: Elephant-1 as released. ft: Elephant-1 LoRA-fine-tuned on outcome rows built
# from the same judge images, with the original judge recipe (colab/p3b_judge.sh; only the rows differ).
# Both use the historical qev: backend, like every earlier Elephant-1 judge run.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/elephant_cor_config.sh"
mode="${1:?usage: run_elephant_cor.sh zs|ft|report}"
if [ "$mode" = report ]; then bash "$PPO_DIR/03_report.sh"; exit; fi
for f in "$PPO_INIT/policy.pt" "$PPO_INIT/demos.npz" "$JUDGE_TRAIN/items.jsonl" "$JUDGE_TEST/items.jsonl"; do
  [ -s "$f" ] || { echo "Missing prerequisite: $f" >&2; exit 1; }
done
mkdir -p "$PPO_RAW/judge_eval" "$PPO_LOGS"

case "$mode" in
  zs) export PPO_JUDGE="qev:$ELEPHANT" PPO_JUDGE_TAG=elephant_zs ;;
  ft)
    if [ ! -f "$EL_FT_DIR/merged/config.json" ]; then
      mkdir -p "$EL_FT_DIR"
      run_logged "$PPO_LOGS/elephant_ft_rows.log" ppo_python "$PPO_CODE/judge3d.py" rows "$JUDGE_TRAIN" \
        "$EL_FT_DIR/train_outcome.jsonl" --kind outcome
      ( cd "$ONEJEV_DIR" && run_logged "$PPO_LOGS/elephant_ft_train.log" ppo_python -m train.sft --model "$ELEPHANT" \
          --train "$EL_FT_DIR/train_outcome.jsonl" --multimodal --media-root "$JUDGE_TRAIN" \
          --name sft --runs-dir "$EL_FT_DIR" \
          --lr 1e-4 --epochs 1 --max-len 4096 --batch-tokens 16384 --max-rows 16 --accum-rows 16 \
          --lora-r 32 --lora-alpha 64 \
          --max-steps "$EL_FT_STEPS" --seed "$EL_FT_SEED" --log-every 10 --save-every 10000 --merge \
          --merged-dir "$EL_FT_DIR/merged" --lora-autocast )
      snap=$(ppo_python -c "from huggingface_hub import snapshot_download; print(snapshot_download('$ELEPHANT'))")
      # The released model's readout files go next to the merged weights.
      for f in readout.json calibration.json engine.py; do
        [ -f "$snap/$f" ] && cp "$snap/$f" "$EL_FT_DIR/merged/"
      done
      grep -E "done:|steps per epoch" "$PPO_LOGS/elephant_ft_train.log" || true
    fi
    export PPO_JUDGE="qev:$EL_FT_DIR/merged" PPO_JUDGE_TAG=elephant_outcome_ft ;;
  *) echo "Unknown mode: $mode" >&2; exit 1 ;;
esac

# Judge accuracy on the 800 held-out questions: outcome form (what cor_margin uses) and yes/no form.
for m in mc choice; do
  out="$PPO_RAW/judge_eval/${PPO_JUDGE_TAG}_$m.json"
  [ -s "$out" ] || run_logged "$PPO_LOGS/${PPO_JUDGE_TAG}_judge_eval_$m.log" ppo_python "$PPO_CODE/judge3d.py" eval \
    "$JUDGE_TEST" --judge "$PPO_JUDGE" --mode "$m" --out "$out"
done

bash "$PPO_DIR/02_train.sh"
