#!/bin/bash
# Clean sequential queue: closed-loop generative baselines, then the 27B reference models.
cd /content/dmrobot
export HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false VLLM_ENABLE_V1_MULTIPROCESSING=0 PYTHONUNBUFFERED=1
VV=/content/vv/bin/python
python analyze_e1.py > results/e1/summary.md 2>&1
LM=results/e1/latency_models.json
lat() { python -c "import json;m=json.load(open('$LM'));print(json.dumps({'s1':m.get('$1',{'a':0.0}),'s2':m.get('$2',{'a':0.0})}))"; }
COND_static="--realtime 0 --disturb 0"
COND_dynamic="--realtime 1 --disturb 0.05"
run() { name=$1; shift; echo "[$(date +%T)] start $name"; "$@" > logs/f_$name.log 2>&1 && echo "[$(date +%T)] done $name" || echo "[$(date +%T)] FAILED $name"; }
for c in dynamic static; do
  eval C=\$COND_$c
  run q4_gen_$c $VV closed_loop.py --backend vllm:gen --model Qwen/Qwen3.5-4B --gpu_util 0.85 --lat "$(lat q4_gen x)" --n 90 $C --out results/e2/q4_gen_$c.jsonl
done
for c in dynamic static; do
  eval C=\$COND_$c
  run q4_think_$c $VV closed_loop.py --backend vllm:think --model Qwen/Qwen3.5-4B --gpu_util 0.85 --lat "$(lat q4_think x)" --n 45 $C --out results/e2/q4_think_$c.jsonl
done
run q27_letter $VV run_vllm.py --model Qwen/Qwen3.6-27B-FP8 --mode letter --gpu_util 0.92 --max_num_seqs 32 --n 600 --out results/e1/q27_letter.jsonl
run q27_think  $VV run_vllm.py --model Qwen/Qwen3.6-27B-FP8 --mode think --n 300 --n_lat 5 --gpu_util 0.92 --max_num_seqs 32 --out results/e1/q27_think.jsonl
python analyze_e1.py > results/e1/summary.md 2>&1
python /content/status.py
echo FINALDONE
