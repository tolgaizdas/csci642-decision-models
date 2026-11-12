#!/bin/bash
# LIBERO DM-filter lineages, rounds 2..3 (round 1 = shared rollouts oracle/r1/roll judged once, judge_r1/)
cd /content/dmrobot3d
export MPLBACKEND=Agg LIBERO_CONFIG_PATH=/content/libero_cfg PYTHONPATH=/content/LIBERO MUJOCO_GL=egl PYTHONUNBUFFERED=1 HF_HUB_DISABLE_PROGRESS_BARS=1
LB=/content/lb/bin/python; KV=/content/kv/bin/python; P=${PROCS:-$(( $(nproc) - 1 ))}
L=results_p4/libero; mkdir -p logs
for F in ${FILTERS:-cor yesno}; do
  prev=$L/$F/r1/pol; ADD=$L/oracle/r1/roll; FIL=$L/judge_r1/filter_$F.json
  for r in 2 3; do
    D=$L/$F/r$r; mkdir -p $D
    $LB libero_bc.py rollout --policy $prev --mode explore --n 30 --seed0 $((100000 * r)) --noise 0.1 --procs $P --out $D/roll > logs/lib_${F}_r${r}_roll.log 2>&1
    flock /content/gpu.lock env PYTHONPATH=/content/OneJev_e $KV libero_judge.py --rollouts $D/roll --model baselabs/elephant-1 --out $D/judge > logs/lib_${F}_r${r}_judge.log 2>&1
    ADD=$ADD,$D/roll; FIL=$FIL,$D/judge/filter_$F.json
    $LB libero_bc.py retrain --demos $L/demos.npz --k 5 --add $ADD --filter $FIL --out $D/pol > logs/lib_${F}_r${r}_retrain.log 2>&1
    $LB libero_bc.py rollout --policy $D/pol --mode eval --procs $P --out $D/eval > logs/lib_${F}_r${r}_eval.log 2>&1
    echo "[$(date +%T)] $F r$r: explore $(python3 -c "import json;print(json.load(open('$D/roll/summary.json'))['success'])") filter $(cat $D/pol/filter_info.json | tr -d '\n ') judge $(python3 -c "import json;d=json.load(open('$D/judge/metrics.json'));print({k:round(d[k]['auc'],3) for k in ('yesno','cor')})") eval $(python3 -c "import json;print(json.load(open('$D/eval/summary.json'))['success'])")"
    prev=$D/pol
  done
done
echo LIBCONT_DONE
