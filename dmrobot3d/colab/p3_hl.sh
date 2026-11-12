#!/bin/bash
# Phase 3 C: high-level DAgger for elephant-1. (1) LoRA on the phase-2 data (as before), (2) closed-loop baseline,
# (3) roll it out on TRAINING seeds/families and dump every visited state with oracle labels, (4) retrain from the base
# on original + DAgger rows vs a control on original rows only (same steps), (5) closed-loop eval of both.
cd /content/dmrobot3d
export HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 MUJOCO_GL=egl
KV=/content/kv/bin/python
N=${N:-144}
ft () {  # name train_file steps
  (cd /content/OneJev_e && PYTHONPATH=/content/OneJev_e flock /content/gpu.lock $KV -m train.sft --model baselabs/elephant-1 --train /content/dmrobot3d/$2 --multimodal \
   --media-root /content/dmrobot3d/data3d --name $1 --runs-dir /content/runs --lr 1e-4 --epochs 1 \
   --max-len 4096 --batch-tokens 16384 --max-rows 16 --accum-rows 16 --lora-r 32 --lora-alpha 64 --max-steps $3 \
   --log-every 10 --save-every 10000 --merge --merged-dir /content/runs/$1/merged --lora-autocast \
   > /content/dmrobot3d/logs/ft_$1.log 2>&1) && echo "[$(date +%T)] ft $1 done" || { echo FT_FAILED $1; tail -20 logs/ft_$1.log | cut -c1-300; }
  for f in readout.json calibration.json engine.py; do cp /root/.cache/huggingface/hub/models--baselabs--elephant-1/snapshots/*/$f /content/runs/$1/merged/ 2>/dev/null; done
}
cl () {  # model out extra-args...
  M=$1; O=$2; shift 2
  for c in static dynamic; do
    if [ "$c" = static ]; then C="--realtime 0 --disturb 0"; else C="--realtime 1 --disturb 0.05"; fi
    PYTHONPATH=/content/OneJev_e flock /content/gpu.lock $KV closed_loop3d.py --backend qev:$M --n $N $C "$@" --out results_p3/e2/${O}_$c.jsonl > logs/cl_${O}_$c.log 2>&1
    echo "[$(date +%T)] $O $c: $(head -c 330 results_p3/e2/${O}_$c.jsonl | cut -d, -f8-12)"
  done
}
ft el_base data3d/train_onejev.jsonl 250
cl /content/runs/el_base/merged el_base
# DAgger collection on training seeds (20000+) and training families only
for c in static dynamic; do
  if [ "$c" = static ]; then C="--realtime 0 --disturb 0"; else C="--realtime 1 --disturb 0.05"; fi
  PYTHONPATH=/content/OneJev_e flock /content/gpu.lock $KV closed_loop3d.py --backend qev:/content/runs/el_base/merged --n 192 --seed 20000 --fams train $C \
     --dump data3d/dagger --out results_p3/e2/dagger_collect_$c.jsonl > logs/dagger_collect_$c.log 2>&1
  tail -1 logs/dagger_collect_$c.log
done
$KV - <<'PY'
import json, random
rng = random.Random(0)
orig = [l for l in open("data3d/train_onejev.jsonl")]
dag = []
for c in ("static", "dynamic"):
    for l in open(f"data3d/dagger/dagger_collect_{c}.jsonl"):
        r = json.loads(l); opts = r["options_image"]; valid = [o["desc"] for o in opts if o["key"] in r["valid"]]
        if not valid: continue
        dag.append(json.dumps({"id": "dagger-" + r["id"], "task": "skilltable3d_" + r["family"], "source": "skilltable3d", "split": "train",
            "state": r["state_image"], "question": {"type": "choice", "instructions": r["instructions_image"], "criteria": {o["desc"]: None for o in opts}},
            "target": {d: 1.0 / len(valid) for d in valid}, "media": [{"type": "image", "path": "dagger/" + r["image"], "h": 384, "w": 512}]}) + "\n")
mix = orig + dag; rng.shuffle(mix)
ctl = orig[:]; rng.shuffle(ctl)
open("data3d/dagger_mix.jsonl", "w").writelines(mix); open("data3d/control.jsonl", "w").writelines(ctl)
print("orig", len(orig), "dagger", len(dag), "mix", len(mix))
PY
ft el_dagger data3d/dagger_mix.jsonl 350
cl /content/runs/el_dagger/merged el_dagger
ft el_control data3d/control.jsonl 350
cl /content/runs/el_control/merged el_control
echo HL_DONE
