#!/usr/bin/env bash
# Step 2 (GPU, one A100 80 GB): LoRA fine-tune, once per seed in $FT_SEEDS,
#   a) Elephant-1 with OneJev's trainer (~12 min per seed; settings of the original run, seed 0 reproduces it)
#   b) $QWEN_FT_BASE (default Qwen3.5-9B, Elephant-1's base model) with src/finetune_vlm.py, same data and budget
# Finished runs are skipped. Measured times go to results/finetune_seconds.txt.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"
mkdir -p "$RUNS" "$RESULTS"

SNAP=$("$PY_DM" -c "from huggingface_hub import snapshot_download; print(snapshot_download('$ELEPHANT'))")

# a) Elephant-1
for s in $FT_SEEDS; do
  name="elephant_ft_s$s"
  merged="$RUNS/$name/merged"
  if [ -f "$merged/config.json" ]; then
    echo "exists: $merged"
    continue
  fi

  t0=$(date +%s)
  ( cd "$ONEJEV_DIR" && run_logged "$LOGS/finetune_$name.log" "$PY_DM" -m train.sft \
      --model "$ELEPHANT" --train "$DATA/train_onejev.jsonl" --multimodal --media-root "$DATA" \
      --name "$name" --runs-dir "$RUNS" --lr 1e-4 --epochs 1 --max-len 4096 --batch-tokens 16384 --max-rows 16 \
      --accum-rows 16 --lora-r 32 --lora-alpha 64 --max-steps "$FT_STEPS" --seed "$s" --log-every 10 --save-every 1000 \
      --merge --merged-dir "$merged" --lora-autocast )

  # The engine needs Elephant-1's readout / calibration files next to the merged weights.
  for f in readout.json calibration.json engine.py; do
    [ -f "$SNAP/$f" ] && cp "$SNAP/$f" "$merged/"
  done
  echo "$name $(( $(date +%s) - t0 )) s" | tee -a "$RESULTS/finetune_seconds.txt"
done

# b) The ordinary VLM
for s in $FT_SEEDS; do
  name="${QWEN_FT_TAG}_ft_s$s"
  merged="$RUNS/$name/merged"
  if [ -f "$merged/config.json" ]; then
    echo "exists: $merged"
    continue
  fi

  t0=$(date +%s)
  run_logged "$LOGS/finetune_$name.log" "$PY_DM" "$SRC/finetune_vlm.py" --base "$QWEN_FT_BASE" \
    --data "$DATA/train.jsonl" --steps "$FT_STEPS" --seed "$s" --out "$RUNS/$name"
  echo "$name $(( $(date +%s) - t0 )) s" | tee -a "$RESULTS/finetune_seconds.txt"
done
