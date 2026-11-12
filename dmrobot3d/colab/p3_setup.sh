#!/bin/bash
# Phase 3 setup: code bundle, kv runtime (OneJev + MuJoCo + torch), elephant-1's pinned OneJev, decision datasets,
# judge datasets (learned-controller rollouts), elephant-1 + OneJev-4B downloads. No vLLM this time.
set -x
cd /content
tar xzf /content/bundle_p3.tgz -C /content 2>/dev/null
pip install -q uv
if [ ! -d /content/dmrobot3d/assets/panda ]; then
  git clone -q --depth 1 --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie.git /content/menagerie
  git -C /content/menagerie sparse-checkout set franka_emika_panda
  mkdir -p /content/dmrobot3d/assets && cp -r /content/menagerie/franka_emika_panda /content/dmrobot3d/assets/panda
fi
[ -d /content/kev ] || git clone -q --depth 1 https://github.com/jaredpalmer/kev /content/kev
export UV_HTTP_TIMEOUT=60
for t in 1 2 3; do (cd /content/kev && UV_PROJECT_ENVIRONMENT=/content/kv timeout 900 uv sync -q --extra serve --python 3.13) && break; echo "uv sync retry $t"; done
uv pip install -q --python /content/kv/bin/python "flash-linear-attention==0.5.2" "triton==3.7.1"
uv pip install -q --python /content/kv/bin/python --no-deps "https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.7.0/causal_conv1d-1.7.0%2Bcu12torch2.8cxx11abiTRUE-cp313-cp313-linux_x86_64.whl"
[ -d /content/OneJev ] || git clone -q https://github.com/OmniJev/OneJev.git /content/OneJev
uv pip install -q --python /content/kv/bin/python --no-deps -e /content/OneJev
uv pip install -q --python /content/kv/bin/python "torchvision==0.23.*" peft pyyaml pyarrow jinja2 fastapi uvicorn mujoco imageio imageio-ffmpeg pillow
/content/kv/bin/python -c "import torch, transformers, qev, mujoco; print('kv ok', torch.__version__, transformers.__version__, mujoco.__version__)"
if [ ! -d /content/OneJev_e ]; then
  git clone -q https://github.com/OmniJev/OneJev.git /content/OneJev_e
  git -C /content/OneJev_e checkout -q -f 81ce62f1597c91e46767d4d02d6ac2e18534fe94
  curl -sL -o /content/serve.patch https://huggingface.co/baselabs/elephant-1/resolve/main/serve.patch
  git -C /content/OneJev_e apply /content/serve.patch && echo "elephant patch ok"
fi
export HF_HUB_DISABLE_PROGRESS_BARS=1
(for m in baselabs/elephant-1 OmniJev/OneJev1.6-4B; do
   /content/kv/bin/hf download -q $m > /dev/null 2>&1 && echo "downloaded $m" || echo "FAILED $m"; done > /content/downloads.log 2>&1; echo DL_DONE >> /content/downloads.log) &
cd /content/dmrobot3d; mkdir -p logs results_p3
export MUJOCO_GL=egl PYTHONUNBUFFERED=1
nproc
/content/kv/bin/python gen3d.py --out data3d --eval_eps 240 --train_eps 1200 --workers 10 > logs/gen3d.log 2>&1
/content/kv/bin/python to_onejev3d.py data3d/train.jsonl data3d/train_onejev.jsonl >> logs/gen3d.log 2>&1
tail -3 logs/gen3d.log
R=runs_ll
/content/kv/bin/python judge3d.py gen --policies $R/bc40,$R/dagger5,$R/bc20 --seed0 400000 --n 1500 --procs 10 --out judge3d/train > logs/judge_gen.log 2>&1
/content/kv/bin/python judge3d.py gen --policies $R/bc40,$R/dagger5,$R/bc20 --seed0 500000 --n 400 --procs 10 --out judge3d/test >> logs/judge_gen.log 2>&1
/content/kv/bin/python judge3d.py rows judge3d/train judge3d/train_onejev.jsonl
tail -2 logs/judge_gen.log; wc -l judge3d/*/items.jsonl
wait
cat /content/downloads.log
echo SETUP_DONE
