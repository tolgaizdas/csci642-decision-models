#!/usr/bin/env bash
# Step 2 (1 GPU): fine-tune MiniVLA on K demos per task, then a quick success check of every saved checkpoint.
#   bash 02_sft.sh K        (one K; the SLURM array runs one K per job)
# Each part skips work already done. SFT_EPOCHS / SFT_SAVE_EPOCHS / SFT_EVAL_LAYOUTS override the defaults.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"
K="${1:?usage: 02_sft.sh K}"
run="$SFT_RUNS/k$K"
if ! ls "$run"/checkpoints/*epoch-$(printf %02d "${SFT_EPOCHS%.*}")-*.pt > /dev/null 2>&1; then
  run_logged "$LOGS/sft_k$K.log" mv_py "$SRC/sft_minivla.py" --repo "$MINIVLA_REPO" --ckpt "$BASE_CKPT" \
    --data "$SFT_DATA/k$K.npz" --stats "$SFT_DATA/dataset_statistics.json" --tasks "$SFT_DATA/episodes.json" \
    --out "$run" --epochs "$SFT_EPOCHS" --save-epochs $SFT_SAVE_EPOCHS
fi
for ck in "$run"/checkpoints/*.pt; do
  ep=$(basename "$ck" | sed -E 's/.*epoch-([0-9]+).*/\1/')
  out="$run/eval/epoch$ep-L$SFT_EVAL_LAYOUTS"
  [ -s "$out/summary.json" ] && { echo "exists: $out"; continue; }
  run_logged "$LOGS/sft_k${K}_eval_epoch$ep.log" mv_py "$SRC/eval_libero.py" --repo "$MINIVLA_REPO" --ckpt "$ck" \
    --suite libero_object --unnorm-key libero_object_no_noops --layouts "$SFT_EVAL_LAYOUTS" --workers "$EVAL_WORKERS" \
    --out "$out"
  python3 -c "import json;s=json.load(open('$out/summary.json'));print('K=$K epoch $ep: success',round(s['success_rate'],3),'per task',s['per_task'])"
done
