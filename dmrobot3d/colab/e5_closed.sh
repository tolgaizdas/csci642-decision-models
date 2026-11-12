#!/bin/bash
# E2-3D: closed-loop episodes with the physical arm. static = no disturbances, latency not charged;
# dynamic = people move objects (0.05/s) while the robot thinks, robot acts on the observation it decided from.
cd /content/dmrobot3d
export MUJOCO_GL=egl HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false VLLM_ENABLE_V1_MULTIPROCESSING=0 PYTHONUNBUFFERED=1 PATH=/content/vv/bin:$PATH
KV=/content/kv/bin/python; VV=/content/vv/bin/python
mkdir -p results3d/e2 logs
LM=results3d/e1/latency_models.json
lat() { $KV -c "import json;m=json.load(open('$LM'));print(json.dumps(m.get('$1',{'a':0.0,'b':0.0})))"; }
run() { name=$1; shift; echo "[$(date +%T)] start $name"; "$@" > logs/e2_$name.log 2>&1 && { echo "[$(date +%T)] done $name"; head -c 420 results3d/e2/$name.jsonl; echo; } || { echo "[$(date +%T)] FAILED $name"; tail -5 logs/e2_$name.log | cut -c1-300; }; }
COND_static="--realtime 0 --disturb 0"
COND_dynamic="--realtime 1 --disturb 0.05"
V="--video_eps 0,2,5,11"
FT=/content/runs/onejev4b-robot3d/merged
for c in static dynamic; do
  if [ "$c" = static ]; then C=$COND_static; else C=$COND_dynamic; fi
  run oracle_$c  $KV closed_loop3d.py --backend oracle --n 48 $C --out results3d/e2/oracle_$c.jsonl
  run random_$c  $KV closed_loop3d.py --backend random --n 48 $C --out results3d/e2/random_$c.jsonl
  if [ -d $FT ]; then run onejev4bft_$c $KV closed_loop3d.py --backend qev:$FT --caption "OneJev-4B fine-tuned (decision model)" --n 48 $C $V --out results3d/e2/onejev4bft_$c.jsonl; fi
  run onejev4b_$c $KV closed_loop3d.py --backend qev:OmniJev/OneJev1.6-4B --caption "OneJev-4B zero-shot" --n 48 $C --out results3d/e2/onejev4b_$c.jsonl
done
if [ -d $FT ]; then run onejev4bft_dc_dynamic $KV closed_loop3d.py --backend qev:$FT --done_check 0.5 --caption "OneJev-4B ft + done check" --n 48 $COND_dynamic --out results3d/e2/onejev4bft_dc_dynamic.jsonl; fi
for c in dynamic static; do
  if [ "$c" = static ]; then C=$COND_static; else C=$COND_dynamic; fi
  run q4_letter_$c $VV closed_loop3d.py --backend vllm:letter:Qwen/Qwen3.5-4B --lat "$(lat q4_letter_img)" --n 48 $C --out results3d/e2/q4_letter_$c.jsonl
  run q4_think_$c  $VV closed_loop3d.py --backend vllm:think:Qwen/Qwen3.5-4B --lat "$(lat q4_think_img)" --caption "Qwen3.5-4B thinking (generative VLM)" --n 16 $C $V --out results3d/e2/q4_think_$c.jsonl
done
echo E2_DONE
