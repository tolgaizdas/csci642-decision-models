#!/bin/bash
# Fine-tune elephant-1 (9B, LoRA) on the same auto-labelled SkillTable-3D decisions, with its own pinned trainer
# (OneJev @81ce62f + serve.patch), then evaluate it offline and in the closed loop.
cd /content/OneJev_e
export HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONPATH=/content/OneJev_e MUJOCO_GL=egl
KV=/content/kv/bin/python
STEPS=${STEPS:-250}
$KV -m train.sft --model baselabs/elephant-1 --train /content/dmrobot3d/data3d/train_onejev.jsonl --multimodal \
   --media-root /content/dmrobot3d/data3d --name elephant-robot3d --runs-dir /content/runs --lr 1e-4 --epochs 1 \
   --max-len 4096 --batch-tokens 16384 --max-rows 16 --accum-rows 16 --lora-r 32 --lora-alpha 64 --max-steps $STEPS \
   --log-every 10 --save-every 1000 --merge --merged-dir /content/runs/elephant-robot3d/merged --lora-autocast \
   > /content/dmrobot3d/logs/ft_elephant.log 2>&1 && echo "[$(date +%T)] elephant finetune done" || { echo ELEPHANT_FT_FAILED; tail -20 /content/dmrobot3d/logs/ft_elephant.log | cut -c1-300; }
for f in readout.json calibration.json engine.py; do cp /root/.cache/huggingface/hub/models--baselabs--elephant-1/snapshots/*/$f /content/runs/elephant-robot3d/merged/ 2>/dev/null; done
cd /content/dmrobot3d
M=/content/runs/elephant-robot3d/merged
$KV models3d.py --backend qev:$M --obs image --data data3d/eval.jsonl --out results3d/e1/elephantft_img.jsonl > logs/e1_elephantft_img.log 2>&1
head -c 400 results3d/e1/elephantft_img.jsonl; echo
$KV analyze3d.py results3d/e1 > results3d/e1/summary.txt 2>&1
for c in static dynamic; do
  if [ "$c" = static ]; then C="--realtime 0 --disturb 0"; else C="--realtime 1 --disturb 0.05"; fi
  $KV closed_loop3d.py --backend qev:$M --caption "elephant-1 fine-tuned (decision model)" --n 48 $C --out results3d/e2/elephantft_$c.jsonl > logs/e2_elephantft_$c.log 2>&1
  head -c 420 results3d/e2/elephantft_$c.jsonl; echo
done
echo ELEPHANT_DONE
