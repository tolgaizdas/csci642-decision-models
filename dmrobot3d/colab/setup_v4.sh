#!/bin/bash
# Robust Colab setup (phase 3 rest + phase 4). Lessons from phase 3: kev's uv sync no longer pulls torch, PyPI can stall
# on some VMs (per-package installs with timeouts), elephant-1 needs OneJev @81ce62f + serve.patch.
set -x
cd /content
tar xzf /content/bundle_p3.tgz -C /content 2>/dev/null
pip install -q uv
export UV_HTTP_TIMEOUT=60 HF_HUB_DISABLE_PROGRESS_BARS=1
KV=/content/kv/bin/python
# model downloads in the background with the system python (independent of the venv)
nohup python3 -c "from huggingface_hub import snapshot_download as s; [print(s(r), flush=True) for r in ['baselabs/elephant-1','OmniJev/OneJev1.6-4B']]" > /content/early_dl.log 2>&1 &
[ -d /content/kev ] || git clone -q --depth 1 https://github.com/jaredpalmer/kev /content/kev
for t in 1 2 3; do (cd /content/kev && UV_PROJECT_ENVIRONMENT=/content/kv timeout 900 uv sync -q --extra serve --python 3.13) && break; echo "uv sync retry $t"; done
for t in 1 2 3; do timeout 900 uv pip install -q --python $KV "torch==2.8.0" "torchvision==0.23.0" --index-url https://download.pytorch.org/whl/cu128 && break; echo "torch retry $t"; done
for p in "flash-linear-attention==0.5.2" "triton==3.7.1"; do
  for t in 1 2 3; do timeout 300 uv pip install -q --python $KV "$p" && break; echo "retry $p $t"; done
done
uv pip install -q --python $KV --no-deps "https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.7.0/causal_conv1d-1.7.0%2Bcu12torch2.8cxx11abiTRUE-cp313-cp313-linux_x86_64.whl"
[ -d /content/OneJev ] || git clone -q https://github.com/OmniJev/OneJev.git /content/OneJev
uv pip install -q --python $KV --no-deps -e /content/OneJev
for p in pillow numpy mujoco pyyaml jinja2 safetensors huggingface_hub accelerate peft pyarrow fastapi uvicorn imageio imageio-ffmpeg av opencv-python-headless h5py "transformers==5.17.0"; do
  n=$(echo $p | cut -d= -f1)
  $KV -c "import importlib,sys; importlib.import_module({'pillow':'PIL','pyyaml':'yaml','imageio-ffmpeg':'imageio_ffmpeg','opencv-python-headless':'cv2','huggingface_hub':'huggingface_hub'}.get('$n','$n'.replace('-','_')))" 2>/dev/null && [ "$n" != transformers ] && continue
  for t in 1 2 3; do timeout 180 uv pip install -q --python $KV "$p" && { echo "ok $n"; break; } || echo "retry $n $t"; done
done
$KV -c "import torch, transformers, qev, fla, mujoco, PIL, peft, cv2; print('kv ok', torch.__version__, torch.cuda.is_available(), transformers.__version__, mujoco.__version__)" || echo KV_BROKEN
if [ ! -d /content/OneJev_e ]; then
  git clone -q https://github.com/OmniJev/OneJev.git /content/OneJev_e
  git -C /content/OneJev_e checkout -q -f 81ce62f1597c91e46767d4d02d6ac2e18534fe94
  curl -sL -o /content/serve.patch https://huggingface.co/baselabs/elephant-1/resolve/main/serve.patch
  git -C /content/OneJev_e apply /content/serve.patch && echo "elephant patch ok"
fi
cd /content/dmrobot3d; mkdir -p logs results_p3 results_p4
export MUJOCO_GL=egl PYTHONUNBUFFERED=1
nproc; free -g | head -2
$KV gen3d.py --out data3d --eval_eps 240 --train_eps 1200 --workers 10 > logs/gen3d.log 2>&1
$KV to_onejev3d.py data3d/train.jsonl data3d/train_onejev.jsonl >> logs/gen3d.log 2>&1; tail -3 logs/gen3d.log
R=runs_ll
$KV judge3d.py gen --policies $R/bc40,$R/dagger5,$R/bc20 --seed0 400000 --n 1500 --procs 10 --out judge3d/train > logs/judge_gen.log 2>&1
$KV judge3d.py gen --policies $R/bc40,$R/dagger5,$R/bc20 --seed0 500000 --n 400 --procs 10 --out judge3d/test >> logs/judge_gen.log 2>&1
$KV judge3d.py rows judge3d/train judge3d/train_onejev.jsonl
tail -2 logs/judge_gen.log; wc -l judge3d/*/items.jsonl
until grep -q elephant /content/early_dl.log && grep -q OneJev1.6-4B /content/early_dl.log; do sleep 15; grep -q Traceback /content/early_dl.log && break; done
cat /content/early_dl.log | tail -3
echo SETUP_DONE
