#!/bin/bash
# E2: closed-loop episodes in SkillTable.
#   static  = latency ignored, no disturbances (pure decision quality)
#   dynamic = the world keeps moving while the policy thinks (Poisson disturbances, 1 per 20 s), robot acts on stale obs
# Waits for the E1 queue to finish so nothing shares the GPU.
cd /content/dmrobot
while pgrep -f "dmrobot/e1.sh" > /dev/null; do sleep 20; done
mkdir -p results/e2 logs
export HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false VLLM_ENABLE_V1_MULTIPROCESSING=0 PYTHONUNBUFFERED=1
KV=/content/kv/bin/python; VV=/content/vv/bin/python
python analyze_e1.py > results/e1/summary.md 2>&1
LM=results/e1/latency_models.json
lat() { python -c "import json;m=json.load(open('$LM'));print(json.dumps({'s1':m.get('$1',{'a':0.0}),'s2':m.get('$2',{'a':0.0})}))"; }
COND_static="--realtime 0 --disturb 0"
COND_dynamic="--realtime 1 --disturb 0.05"
run() { name=$1; shift; echo "[$(date +%T)] start $name"; "$@" > logs/e2_$name.log 2>&1 && { echo "[$(date +%T)] done $name"; head -c 420 results/e2/$name.jsonl; echo; } || echo "[$(date +%T)] FAILED $name"; }

for c in static dynamic; do
  eval C=\$COND_$c
  run oracle_$c $KV closed_loop.py --backend oracle --n 90 $C --out results/e2/oracle_$c.jsonl
  run random_$c $KV closed_loop.py --backend random --n 90 $C --out results/e2/random_$c.jsonl
done

# ---- Kev (System 1) via its HTTP server
for K in /content/runs/kev4b-robot jaredpalmer/kev-4b; do
  key=$([ "$K" = "jaredpalmer/kev-4b" ] && echo kev4b || echo kev4b_ft)
  (cd /content/kev && PYTHONPATH=/content/kev $KV -m kev.serve --run $K --port 8009 > /content/dmrobot/logs/kevserve_$key.log 2>&1 &)
  until curl -s localhost:8009/v1/models > /dev/null; do sleep 5; done
  for c in static dynamic; do
    eval C=\$COND_$c
    run ${key}_$c $KV closed_loop.py --backend kev --lat "$(lat $key x)" --n 90 $C --out results/e2/${key}_$c.jsonl
  done
  pkill -f "kev.serve"; sleep 10
done

# ---- generative baselines of the same size (non-thinking and thinking)
for c in dynamic static; do
  eval C=\$COND_$c
  run q4_gen_$c $VV closed_loop.py --backend vllm:gen --model Qwen/Qwen3.5-4B --gpu_util 0.85 --lat "$(lat q4_gen x)" --n 90 $C --out results/e2/q4_gen_$c.jsonl
done
for c in dynamic static; do
  eval C=\$COND_$c
  run q4_think_$c $VV closed_loop.py --backend vllm:think --model Qwen/Qwen3.5-4B --gpu_util 0.85 --lat "$(lat q4_think x)" --n 45 $C --out results/e2/q4_think_$c.jsonl
done
python /content/status.py
echo E2DONE
