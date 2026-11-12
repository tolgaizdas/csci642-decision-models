#!/bin/bash
# E1: offline decision accuracy + batch-1 latency on the robot decision set. Runs sequentially (one model on the GPU at a time).
cd /content/dmrobot
mkdir -p results/e1 logs
export HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false VLLM_ENABLE_V1_MULTIPROCESSING=0 PYTHONUNBUFFERED=1
KV=/content/kv/bin/python; VV=/content/vv/bin/python
run() { name=$1; shift; echo "[$(date +%T)] start $name"; "$@" > logs/$name.log 2>&1 && echo "[$(date +%T)] done $name" || echo "[$(date +%T)] FAILED $name"; }
[ -f results/e1/kev4b.jsonl ] || run kev4b      env PYTHONPATH=/content/kev:. $KV run_kev.py --run jaredpalmer/kev-4b --out results/e1/kev4b.jsonl
[ -f results/e1/q4_letter.jsonl ] || run q4_letter  $VV run_vllm.py --model Qwen/Qwen3.5-4B --mode letter --out results/e1/q4_letter.jsonl
[ -f results/e1/q4_gen.jsonl ] || run q4_gen     $VV run_vllm.py --model Qwen/Qwen3.5-4B --mode gen --n_lat 30 --out results/e1/q4_gen.jsonl
[ -f results/e1/q4_think.jsonl ] || run q4_think   $VV run_vllm.py --model Qwen/Qwen3.5-4B --mode think --n 600 --n_lat 12 --out results/e1/q4_think.jsonl
[ -f data/train_kev.jsonl ] || python to_kev.py data/train.jsonl data/train_kev.jsonl 4000
run kev4b_ft_train bash -c "cd /content/kev && PYTHONUNBUFFERED=1 $KV -m kev.train --data /content/dmrobot/data/train_kev.jsonl --base Qwen/Qwen3.5-4B-Base --init_from jaredpalmer/kev-4b --epochs 1 --lr 2e-5 --batch 1 --accum 8 --dtype bf16 --checkpointing 1 --device cuda --max_state 1024 --max_steps 200 --length_sort 1 --out /content/runs/kev4b-robot"
run kev4b_ft   env PYTHONPATH=/content/kev:. $KV run_kev.py --run /content/runs/kev4b-robot --out results/e1/kev4b_ft.jsonl
run q27_think  $VV run_vllm.py --model Qwen/Qwen3.6-27B-FP8 --mode think --n 600 --n_lat 8 --gpu_util 0.9 --out results/e1/q27_think.jsonl
run q27_letter $VV run_vllm.py --model Qwen/Qwen3.6-27B-FP8 --mode letter --gpu_util 0.9 --out results/e1/q27_letter.jsonl
run kev9b      env PYTHONPATH=/content/kev:. $KV run_kev.py --run jaredpalmer/kev-9b --out results/e1/kev9b.jsonl
run q9_letter  $VV run_vllm.py --model Qwen/Qwen3.5-9B --mode letter --out results/e1/q9_letter.jsonl
run q9_gen     $VV run_vllm.py --model Qwen/Qwen3.5-9B --mode gen --n_lat 30 --out results/e1/q9_gen.jsonl
run q9_think   $VV run_vllm.py --model Qwen/Qwen3.5-9B --mode think --n 600 --n_lat 12 --out results/e1/q9_think.jsonl
echo ALLDONE
