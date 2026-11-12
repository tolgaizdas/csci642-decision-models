#!/bin/bash
# E4-3D: choose among generated candidate placements (PIVOT-style refinement), 1 vs 3 rounds
cd /content/dmrobot3d
export MUJOCO_GL=egl HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false VLLM_ENABLE_V1_MULTIPROCESSING=0 PYTHONUNBUFFERED=1 PATH=/content/vv/bin:$PATH
KV=/content/kv/bin/python; VV=/content/vv/bin/python
mkdir -p results3d/pivot logs
run() { name=$1; shift; echo "[$(date +%T)] start $name"; "$@" > logs/pv_$name.log 2>&1 && { echo "[$(date +%T)] done $name"; head -c 300 results3d/pivot/$name.jsonl; echo; } || { echo "[$(date +%T)] FAILED $name"; tail -5 logs/pv_$name.log | cut -c1-300; }; }
FT=/content/runs/onejev4b-robot3d/merged
# rerun of the dynamic thinking closed loop (the first attempt was killed: idle-video rendering was too slow)
LAT=$($KV -c "import json;print(json.dumps(json.load(open('results3d/e1/latency_models.json'))['q4_think_img']))")
$VV closed_loop3d.py --backend vllm:think:Qwen/Qwen3.5-4B --lat "$LAT" --caption "Qwen3.5-4B thinking (generative VLM)" --n 16 --realtime 1 --disturb 0.05 --video_eps 0,2,5,11 --out results3d/e2/q4_think_dynamic.jsonl > logs/e2_q4_think_dynamic.log 2>&1
head -c 420 results3d/e2/q4_think_dynamic.jsonl; echo
for R in 1 3; do
  run random_r$R   $KV pivot3d.py --backend random --rounds $R --n 200 --out results3d/pivot/random_r$R.jsonl
  run oracle_r$R   $KV pivot3d.py --backend oracle --rounds $R --n 200 --out results3d/pivot/oracle_r$R.jsonl
  run onejev4b_r$R $KV pivot3d.py --backend qev:OmniJev/OneJev1.6-4B --rounds $R --n 200 --out results3d/pivot/onejev4b_r$R.jsonl
  run onejev9b_r$R $KV pivot3d.py --backend qev:OmniJev/OneJev1.6-9B --rounds $R --n 200 --out results3d/pivot/onejev9b_r$R.jsonl
  if [ -d $FT ]; then run onejev4bft_r$R $KV pivot3d.py --backend qev:$FT --rounds $R --n 200 --out results3d/pivot/onejev4bft_r$R.jsonl; fi
  PYTHONPATH=/content/OneJev_e run elephant_r$R $KV pivot3d.py --backend qev:baselabs/elephant-1 --rounds $R --n 200 --out results3d/pivot/elephant_r$R.jsonl
  run q4_letter_r$R $VV pivot3d.py --backend vllm:letter:Qwen/Qwen3.5-4B --rounds $R --n 200 --out results3d/pivot/q4_letter_r$R.jsonl
  run q9_letter_r$R $VV pivot3d.py --backend vllm:letter:Qwen/Qwen3.5-9B --rounds $R --n 200 --out results3d/pivot/q9_letter_r$R.jsonl
done
run q4_think_r1 $VV pivot3d.py --backend vllm:think:Qwen/Qwen3.5-4B --rounds 1 --n 30 --out results3d/pivot/q4_think_r1.jsonl
for f in results3d/pivot/*.jsonl; do echo "$(basename $f) $(head -1 $f | cut -c1-200)"; done
echo PIVOT_DONE
