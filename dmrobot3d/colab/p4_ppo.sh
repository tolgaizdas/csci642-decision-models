#!/bin/bash
# Phase 4 E4.2: PPO from BC40 with privileged / yes-no / COR / COR-margin rewards, seeds 0-2.
# Judge runs hold the GPU lock for their whole run; privileged runs are CPU-only.
cd /content/dmrobot3d
export HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 MUJOCO_GL=egl PYTHONPATH=/content/OneJev_e
KV=/content/kv/bin/python
P="--init runs_ll/bc40 --iters ${ITERS:-60} --eps 128 --eval_every 10 --procs ${PROCS:-10}"
for s in ${SEEDS:-0 1 2}; do
  for rw in ${REWARDS:-judge cor cor_margin priv}; do
    name=ppo4_${rw}_s$s
    [ -f results_p4/ll/$name/policy.pt ] && continue
    if [ $rw = priv ]; then L=""; else L="flock /content/gpu.lock"; fi
    $L $KV ll_rl.py $P --reward $rw --judge qev:baselabs/elephant-1 --seed $s --out results_p4/ll/$name > logs/$name.log 2>&1
    echo "[$(date +%T)] $name: $(grep '^eval' logs/$name.log | sed -E "s/.'it': ([0-9]+), 'success': ([0-9.]+).*/\1:\2/" | tr '\n' ' ')"
  done
done
echo PPO4_DONE
