#!/bin/bash
# Fine-tune OneJev1.6-4B (LoRA, vision tower frozen) on auto-labelled SkillTable-3D decisions (image observations),
# then evaluate the merged model on the eval set.
# (re)run the 4B thinking baseline first (budget forcing fixed); its latency model feeds the closed loop
cd /content/dmrobot3d
export MUJOCO_GL=egl VLLM_ENABLE_V1_MULTIPROCESSING=0 PATH=/content/vv/bin:$PATH
[ -s results3d/e1/q4_think_img.jsonl ] || /content/vv/bin/python models3d.py --backend vllm:think:Qwen/Qwen3.5-4B --obs image --data data3d/eval.jsonl --n 300 --n_lat 8 --out results3d/e1/q4_think_img.jsonl > logs/e1_q4_think_img.log 2>&1
head -c 300 results3d/e1/q4_think_img.jsonl; echo
cd /content/OneJev
export HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
KV=/content/kv/bin/python
STEPS=${STEPS:-250}
$KV -m train.sft --model OmniJev/OneJev1.6-4B --train /content/dmrobot3d/data3d/train_onejev.jsonl --multimodal \
   --media-root /content/dmrobot3d/data3d --name onejev4b-robot3d --runs-dir /content/runs --lr 1e-4 --epochs 1 \
   --max-len 4096 --batch-tokens 16384 --max-rows 16 --accum-rows 16 --lora-r 32 --lora-alpha 64 --max-steps $STEPS \
   --log-every 10 --save-every 1000 --merge --merged-dir /content/runs/onejev4b-robot3d/merged --lora-autocast \
   > /content/dmrobot3d/logs/ft_onejev4b.log 2>&1 && echo "[$(date +%T)] finetune done" || { echo FINETUNE_FAILED; tail -20 /content/dmrobot3d/logs/ft_onejev4b.log; }
ls /content/runs/onejev4b-robot3d/merged | head
cp /root/.cache/huggingface/hub/models--OmniJev--OneJev1.6-4B/snapshots/*/calibration.json /content/runs/onejev4b-robot3d/merged/ 2>/dev/null
cd /content/dmrobot3d
$KV models3d.py --backend qev:/content/runs/onejev4b-robot3d/merged --obs image --data data3d/eval.jsonl --out results3d/e1/onejev4bft_img.jsonl > logs/e1_onejev4bft_img.log 2>&1
head -c 600 results3d/e1/onejev4bft_img.jsonl; echo
$KV analyze3d.py results3d/e1 > results3d/e1/summary.txt 2>&1; cat results3d/e1/summary.txt
echo FT_DONE
