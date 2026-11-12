#!/bin/bash
# Phase 4 E4.3: LIBERO-Object judge-filtered self-improvement. CPU work in the LIBERO venv; DM judging on the GPU
# (serialized with the other GPU jobs through /content/gpu.lock).
cd /content/dmrobot3d
export MPLBACKEND=Agg LIBERO_CONFIG_PATH=/content/libero_cfg PYTHONPATH=/content/LIBERO MUJOCO_GL=egl PYTHONUNBUFFERED=1 HF_HUB_DISABLE_PROGRESS_BARS=1
LB=/content/lb/bin/python; KV=/content/kv/bin/python
K=${K:-5}; ROUNDS=${ROUNDS:-3}; NEXP=${NEXP:-30}; JUDGE=${JUDGE:-baselabs/elephant-1}
L=results_p4/libero; mkdir -p $L logs
[ -f $L/demos.npz ] || $LB libero_bc.py extract --hdf5_dir /content/data/libero/libero_object --out $L/demos.npz --procs 10 > logs/lib_extract.log 2>&1
tail -1 logs/lib_extract.log
$LB libero_bc.py train --demos $L/demos.npz --k $K --out $L/bc_k$K > logs/lib_train.log 2>&1
$LB libero_bc.py rollout --policy $L/bc_k$K --mode eval --procs 10 --out $L/bc_k$K/eval > logs/lib_eval0.log 2>&1
echo "[$(date +%T)] init bc_k$K: $(cat $L/bc_k$K/eval/summary.json | tr -d '\n ' | cut -c1-200)"
# upper reference: all 50 demos per task
$LB libero_bc.py train --demos $L/demos.npz --k 50 --out $L/bc_k50 > logs/lib_train50.log 2>&1
$LB libero_bc.py rollout --policy $L/bc_k50 --mode eval --procs 10 --out $L/bc_k50/eval > logs/lib_eval50.log 2>&1
echo "[$(date +%T)] bc_k50: $(cat $L/bc_k50/eval/summary.json | tr -d '\n ' | cut -c1-120)"
for F in oracle all yesno cor cormargin; do
  prev=$L/bc_k$K; ADD=""; FIL=""
  for r in $(seq 1 $ROUNDS); do
    D=$L/$F/r$r; mkdir -p $D
    $LB libero_bc.py rollout --policy $prev --mode explore --n $NEXP --seed0 $((100000 * r)) --noise 0.1 --procs 10 --out $D/roll > logs/lib_${F}_r${r}_roll.log 2>&1
    if [ "$F" = oracle ] || [ "$F" = all ]; then f=$F; else
      [ -f $D/judge/metrics.json ] || flock /content/gpu.lock env PYTHONPATH=/content/OneJev_e $KV libero_judge.py --rollouts $D/roll --model $JUDGE --out $D/judge > logs/lib_${F}_r${r}_judge.log 2>&1
      f=$D/judge/filter_$F.json
    fi
    ADD=${ADD:+$ADD,}$D/roll; FIL=${FIL:+$FIL,}$f
    $LB libero_bc.py retrain --demos $L/demos.npz --k $K --add $ADD --filter $FIL --out $D/pol > logs/lib_${F}_r${r}_retrain.log 2>&1
    $LB libero_bc.py rollout --policy $D/pol --mode eval --procs 10 --out $D/eval > logs/lib_${F}_r${r}_eval.log 2>&1
    echo "[$(date +%T)] $F r$r: explore $(python3 -c "import json;print(json.load(open('$D/roll/summary.json'))['success'])") filter $(cat $D/pol/filter_info.json | tr -d '\n ') eval $(python3 -c "import json;print(json.load(open('$D/eval/summary.json'))['success'])")"
    prev=$D/pol
  done
done
echo LIBERO_DONE
