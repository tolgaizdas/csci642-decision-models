#!/bin/bash
# Phase 3 B': decision models as success judges on learned-controller rollouts (held-out judge3d/test).
cd /content/dmrobot3d
export HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 MUJOCO_GL=egl
KV=/content/kv/bin/python
J=results_p3/judge; mkdir -p $J
PYTHONPATH=/content/OneJev_e $KV judge3d.py eval judge3d/test --judge qev:baselabs/elephant-1 --out $J/elephant_choice.json > logs/judge_el.log 2>&1; grep -E '"(acc|bal_acc|auc|fp_rate)"' $J/../../logs/judge_el.log | tr -d '\n'; echo
PYTHONPATH=/content/OneJev_e $KV judge3d.py eval judge3d/test --judge qev:baselabs/elephant-1 --mode noul --out $J/elephant_noul.json > logs/judge_el_noul.log 2>&1; grep -E '"(acc|bal_acc|auc)"' logs/judge_el_noul.log | tr -d '\n'; echo
$KV judge3d.py eval judge3d/test --judge qev:OmniJev/OneJev1.6-4B --out $J/onejev4b_choice.json > logs/judge_oj4.log 2>&1; grep -E '"(acc|bal_acc|auc)"' logs/judge_oj4.log | tr -d '\n'; echo
[ -d /content/runs/el_base/merged ] && { PYTHONPATH=/content/OneJev_e $KV judge3d.py eval judge3d/test --judge qev:/content/runs/el_base/merged --out $J/elephantft_choice.json > logs/judge_elft.log 2>&1; grep -E '"(acc|bal_acc|auc)"' logs/judge_elft.log | tr -d '\n'; echo; }
# judge fine-tuned on simulator-labelled yes/no images (reward model)
(cd /content/OneJev_e && PYTHONPATH=/content/OneJev_e $KV -m train.sft --model baselabs/elephant-1 --train /content/dmrobot3d/judge3d/train_onejev.jsonl --multimodal \
   --media-root /content/dmrobot3d/judge3d/train --name el_judge --runs-dir /content/runs --lr 1e-4 --epochs 1 \
   --max-len 4096 --batch-tokens 16384 --max-rows 16 --accum-rows 16 --lora-r 32 --lora-alpha 64 --max-steps 150 \
   --log-every 10 --save-every 10000 --merge --merged-dir /content/runs/el_judge/merged --lora-autocast > /content/dmrobot3d/logs/ft_el_judge.log 2>&1) \
   && echo "[$(date +%T)] judge ft done" || { echo JUDGE_FT_FAILED; tail -20 logs/ft_el_judge.log | cut -c1-300; }
for f in readout.json calibration.json engine.py; do cp /root/.cache/huggingface/hub/models--baselabs--elephant-1/snapshots/*/$f /content/runs/el_judge/merged/ 2>/dev/null; done
PYTHONPATH=/content/OneJev_e $KV judge3d.py eval judge3d/test --judge qev:/content/runs/el_judge/merged --out $J/eljudge_choice.json > logs/judge_eljudge.log 2>&1; grep -E '"(acc|bal_acc|auc|fp_rate)"' logs/judge_eljudge.log | tr -d '\n'; echo
echo JUDGE_DONE
