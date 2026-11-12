#!/bin/bash
# Phase 3 D: full learned stack = elephant-1 LoRA (skill choice) + learned closed-loop controller (motion).
# HL=<merged model dir> LL="name:path name:path ..." N=144 bash p3_stack.sh
cd /content/dmrobot3d
export HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 MUJOCO_GL=egl PYTHONPATH=/content/OneJev_e
KV=/content/kv/bin/python
N=${N:-144}; HLN=$(basename $(dirname $HL))
for spec in $LL; do
  nm=${spec%%:*}; pth=${spec#*:}
  for c in static dynamic; do
    if [ "$c" = static ]; then C="--realtime 0 --disturb 0"; else C="--realtime 1 --disturb 0.05"; fi
    flock /content/gpu.lock $KV closed_loop3d.py --backend qev:$HL --n $N $C --ll $pth --out results_p3/e2/stack_${HLN}_${nm}_$c.jsonl > logs/stack_${HLN}_${nm}_$c.log 2>&1
    echo "[$(date +%T)] stack $HLN + $nm $c: $(head -c 330 results_p3/e2/stack_${HLN}_${nm}_$c.jsonl | cut -d, -f8-12)"
  done
done
echo STACK_DONE
