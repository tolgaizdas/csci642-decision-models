#!/bin/bash
# Phase 3 B' (rerun on a fresh runtime) + phase 4 E4.1: yes/no vs multiple-choice outcome judging on the same 800 test Qs.
cd /content/dmrobot3d
export HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 MUJOCO_GL=egl PYTHONPATH=/content/OneJev_e
KV=/content/kv/bin/python; J=results_p4/judge; mkdir -p $J
if [ ! -f /content/runs/el_judge/merged/config.json ]; then
(cd /content/OneJev_e && flock /content/gpu.lock $KV -m train.sft --model baselabs/elephant-1 --train /content/dmrobot3d/judge3d/train_onejev.jsonl --multimodal \
   --media-root /content/dmrobot3d/judge3d/train --name el_judge --runs-dir /content/runs --lr 1e-4 --epochs 1 \
   --max-len 4096 --batch-tokens 16384 --max-rows 16 --accum-rows 16 --lora-r 32 --lora-alpha 64 --max-steps 150 \
   --log-every 10 --save-every 10000 --merge --merged-dir /content/runs/el_judge/merged --lora-autocast > /content/dmrobot3d/logs/ft_el_judge.log 2>&1) \
   && echo "[$(date +%T)] judge ft done" || { echo JUDGE_FT_FAILED; tail -20 logs/ft_el_judge.log | cut -c1-300; }
for f in readout.json calibration.json engine.py; do cp /root/.cache/huggingface/hub/models--baselabs--elephant-1/snapshots/*/$f /content/runs/el_judge/merged/ 2>/dev/null; done
fi
show () { python3 -c "import json;d=json.load(open('$J/$1.json'));print('$1', {k:round(d[k],4) for k in ('acc','bal_acc','auc','fp_rate','fn_rate')}, {k:(round(v['acc'],3),round(v['auc'],3)) for k,v in d['by_kind'].items()})"; }
for spec in el_yesno:qev:baselabs/elephant-1:choice: el_mc:qev:baselabs/elephant-1:mc: el_mcrev:qev:baselabs/elephant-1:mc:--perm \
            eljudge_yesno:qev:/content/runs/el_judge/merged:choice: eljudge_mc:qev:/content/runs/el_judge/merged:mc: \
            oj4_yesno:qev:OmniJev/OneJev1.6-4B:choice: oj4_mc:qev:OmniJev/OneJev1.6-4B:mc:; do
  n=$(echo $spec | cut -d: -f1); jd=$(echo $spec | cut -d: -f2-3); md=$(echo $spec | cut -d: -f4); ex=$(echo $spec | cut -d: -f5)
  flock /content/gpu.lock $KV judge3d.py eval judge3d/test --judge $jd --mode $md $ex --out $J/$n.json > logs/judge_$n.log 2>&1 && show $n || { echo FAIL $n; tail -5 logs/judge_$n.log; }
done
echo JUDGE4_DONE
