#!/bin/bash
# 27B thinking (System-2 reference) and 27B letter readout, with capped concurrency (GDN state memory)
cd /content/dmrobot
while pgrep -f "dmrobot/e1.sh" > /dev/null; do sleep 20; done
export HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false VLLM_ENABLE_V1_MULTIPROCESSING=0 PYTHONUNBUFFERED=1
VV=/content/vv/bin/python
run() { name=$1; shift; echo "[$(date +%T)] start $name"; "$@" > logs/$name.log 2>&1 && echo "[$(date +%T)] done $name" || echo "[$(date +%T)] FAILED $name"; }
run q27_letter $VV run_vllm.py --model Qwen/Qwen3.6-27B-FP8 --mode letter --gpu_util 0.92 --max_num_seqs 32 --n 600 --out results/e1/q27_letter.jsonl
run q27_think  $VV run_vllm.py --model Qwen/Qwen3.6-27B-FP8 --mode think --n 300 --n_lat 5 --gpu_util 0.92 --max_num_seqs 32 --out results/e1/q27_think.jsonl
python /content/status.py
cp /content/e2.sh /content/dmrobot/e2.sh
bash /content/dmrobot/e2.sh
