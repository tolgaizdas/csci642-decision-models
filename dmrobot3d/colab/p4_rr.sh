#!/bin/bash
# Phase 4 E4.4: RoboRewardBench with decision models vs RoboReward-4B/8B and Qwen3-VL-8B (GPU jobs serialized by lock).
cd /content/dmrobot3d
export HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
KV=/content/kv/bin/python; O=results_p4/rr; FR=/content/rr_frames; mkdir -p $O
[ -f $FR/meta.json ] || $KV roboreward_eval.py frames --root /content/data/roboreward/test --out $FR --procs 10 > logs/rr_frames.log 2>&1; tail -1 logs/rr_frames.log
G="flock /content/gpu.lock env PYTHONPATH=/content/OneJev_e"
$G $KV roboreward_eval.py dm --frames $FR --model baselabs/elephant-1 --out $O/elephant.jsonl > logs/rr_elephant.log 2>&1 || tail -5 logs/rr_elephant.log
$G $KV roboreward_eval.py score $O/elephant.jsonl | head -12
$G $KV roboreward_eval.py contrast --frames $FR --model baselabs/elephant-1 --out $O/elephant_contrast.jsonl > logs/rr_elephant_c.log 2>&1 || tail -5 logs/rr_elephant_c.log
$G $KV roboreward_eval.py dm --frames $FR --model OmniJev/OneJev1.6-4B --out $O/onejev4b.jsonl > logs/rr_oj4.log 2>&1 || tail -5 logs/rr_oj4.log
$G $KV roboreward_eval.py contrast --frames $FR --model OmniJev/OneJev1.6-4B --out $O/onejev4b_contrast.jsonl > logs/rr_oj4_c.log 2>&1 || tail -5 logs/rr_oj4_c.log
for m in teetone/RoboReward-8B teetone/RoboReward-4B Qwen/Qwen3-VL-8B-Instruct; do
  n=$(basename $m | tr 'A-Z' 'a-z')
  flock /content/gpu.lock $KV roboreward_eval.py vlm --frames $FR --model $m --out $O/$n.jsonl > logs/rr_$n.log 2>&1 || tail -5 logs/rr_$n.log
done
$KV roboreward_eval.py score $O/*.jsonl --out $O/summary.json > logs/rr_score.log 2>&1
python3 -c "import json;d=json.load(open('$O/summary.json'));[print(k, {kk:(round(v,3) if isinstance(v,float) else v) for kk,v in d[k].items() if kk in ('n','mae','mae_ev','auc_success','pair_acc','pair_acc_same_video')}) for k in d]"
echo RR_DONE
