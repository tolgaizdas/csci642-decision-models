#!/bin/bash
# E1-3D: single-decision accuracy + batch-1 latency on the SkillTable-3D eval set (image / text observations).
cd /content/dmrobot3d
export MUJOCO_GL=egl HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false VLLM_ENABLE_V1_MULTIPROCESSING=0 PYTHONUNBUFFERED=1 PATH=/content/vv/bin:$PATH
KV=/content/kv/bin/python; VV=/content/vv/bin/python
mkdir -p results3d/e1 logs
run() { name=$1; shift; echo "[$(date +%T)] start $name"; "$@" > logs/e1_$name.log 2>&1 && { echo "[$(date +%T)] done $name"; head -c 300 results3d/e1/$name.jsonl; echo; } || { echo "[$(date +%T)] FAILED $name"; tail -5 logs/e1_$name.log | cut -c1-300; }; }
waitdl() { until grep -q "$1" /content/downloads.log 2>/dev/null; do sleep 15; done; }
D=data3d/eval.jsonl
waitdl OneJev1.6-4B
run onejev4b_img   $KV models3d.py --backend qev:OmniJev/OneJev1.6-4B --obs image --data $D --out results3d/e1/onejev4b_img.jsonl
run onejev4b_txt   $KV models3d.py --backend qev:OmniJev/OneJev1.6-4B --obs text  --data $D --out results3d/e1/onejev4b_txt.jsonl
run onejev4b_both  $KV models3d.py --backend qev:OmniJev/OneJev1.6-4B --obs both  --data $D --out results3d/e1/onejev4b_both.jsonl
[ -d /content/runs/kev4b-robot ] && run kev4bft_txt $KV models3d.py --backend kev:/content/runs/kev4b-robot --obs text --data $D --out results3d/e1/kev4bft_txt.jsonl
run kev4b_txt      $KV models3d.py --backend kev:jaredpalmer/kev-4b --obs text --data $D --out results3d/e1/kev4b_txt.jsonl
waitdl Qwen3.5-4B
run q4_letter_img  $VV models3d.py --backend vllm:letter:Qwen/Qwen3.5-4B --obs image --data $D --out results3d/e1/q4_letter_img.jsonl
run q4_gen_img     $VV models3d.py --backend vllm:gen:Qwen/Qwen3.5-4B --obs image --data $D --out results3d/e1/q4_gen_img.jsonl
run q4_think_img   $VV models3d.py --backend vllm:think:Qwen/Qwen3.5-4B --obs image --data $D --n 300 --n_lat 8 --out results3d/e1/q4_think_img.jsonl
waitdl OneJev1.6-0.8B
run onejev08b_img  $KV models3d.py --backend qev:OmniJev/OneJev1.6-0.8B --obs image --data $D --out results3d/e1/onejev08b_img.jsonl
waitdl OneJev1.6-9B
run onejev9b_img   $KV models3d.py --backend qev:OmniJev/OneJev1.6-9B --obs image --data $D --out results3d/e1/onejev9b_img.jsonl
waitdl elephant-1
PYTHONPATH=/content/OneJev_e run elephant_img $KV models3d.py --backend qev:baselabs/elephant-1 --obs image --data $D --out results3d/e1/elephant_img.jsonl
PYTHONPATH=/content/OneJev_e run elephant_txt $KV models3d.py --backend qev:baselabs/elephant-1 --obs text --data $D --out results3d/e1/elephant_txt.jsonl
waitdl Qwen3.5-9B
run q9_letter_img  $VV models3d.py --backend vllm:letter:Qwen/Qwen3.5-9B --obs image --data $D --out results3d/e1/q9_letter_img.jsonl
run q9_think_img   $VV models3d.py --backend vllm:think:Qwen/Qwen3.5-9B --obs image --data $D --n 300 --n_lat 6 --out results3d/e1/q9_think_img.jsonl
$KV analyze3d.py results3d/e1 > results3d/e1/summary.txt 2>&1; cat results3d/e1/summary.txt
echo E1_DONE
