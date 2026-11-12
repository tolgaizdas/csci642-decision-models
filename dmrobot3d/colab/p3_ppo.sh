#!/bin/bash
# Phase 3 B: PPO fine-tuning of the learned controller from the BC-40 init with different reward sources.
cd /content/dmrobot3d
export HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 MUJOCO_GL=egl PYTHONPATH=/content/OneJev_e
KV=/content/kv/bin/python
P="--init runs_ll/bc40 --iters ${ITERS:-60} --eps 128 --eval_every 10 --procs ${PROCS:-10}"
RUNS=${RUNS:-"judge:qev:baselabs/elephant-1 judge:qev:/content/runs/el_judge/merged priv:none"}
for spec in $RUNS; do
  rw=${spec%%:*}; jd=${spec#*:}; name=ppo_${rw}_$(basename $jd)
  $KV ll_rl.py $P --reward $rw --judge $jd --out results_p3/ll/$name > logs/$name.log 2>&1
  echo "[$(date +%T)] $name: $(grep eval logs/$name.log | tail -7 | tr -d '\n' | cut -c1-600)"
done
echo PPO_DONE
