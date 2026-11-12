#!/bin/bash
# Phase-4 runtime: OneJev venv (as setup_v4, without the SkillTable data generation), LIBERO venv, LIBERO-Object demos,
# RoboRewardBench test split, models.
set -x
cd /content
until gzip -t /content/bundle_p3.tgz 2>/dev/null; do sleep 5; done
tar xzf /content/bundle_p3.tgz -C /content 2>/dev/null
[ -f /content/code_upd.tgz ] && tar xzf /content/code_upd.tgz -C /content 2>/dev/null
pip install -q uv
export UV_HTTP_TIMEOUT=60 HF_HUB_DISABLE_PROGRESS_BARS=1
KV=/content/kv/bin/python; LB=/content/lb/bin/python
mkdir -p /content/data
# downloads in the background: models, LIBERO-Object demos, RoboRewardBench test split
nohup python3 -c "
from huggingface_hub import snapshot_download as s
for r in ['baselabs/elephant-1','OmniJev/OneJev1.6-4B','teetone/RoboReward-8B','teetone/RoboReward-4B','Qwen/Qwen3-VL-8B-Instruct']: print(s(r), flush=True)
print(s('yifengzhu-hf/LIBERO-datasets', repo_type='dataset', allow_patterns=['libero_object/*'], local_dir='/content/data/libero'), flush=True)
print(s('teetone/RoboReward', repo_type='dataset', allow_patterns=['test/*'], local_dir='/content/data/roboreward'), flush=True)
print('DL_ALL_DONE', flush=True)
" > /content/dl_p4.log 2>&1 &
# --- LIBERO venv (python 3.10, robosuite 1.4)
[ -d /content/LIBERO ] || git clone -q --depth 1 https://github.com/Lifelong-Robot-Learning/LIBERO.git /content/LIBERO
sed -i 's/init_states = torch.load(init_states_path)/init_states = torch.load(init_states_path, weights_only=False)/' /content/LIBERO/libero/libero/benchmark/__init__.py
uv venv -q /content/lb --python 3.10
for t in 1 2 3; do timeout 900 uv pip install -q --python $LB "robosuite==1.4.0" "mujoco==3.2.3" "bddl==1.0.1" "numpy<2" easydict "gym==0.25.2" "hydra-core==1.2.0" cloudpickle future opencv-python-headless h5py matplotlib imageio pillow termcolor numba scipy pyyaml tqdm && break; echo "lb retry $t"; done
for t in 1 2 3; do timeout 900 uv pip install -q --python $LB torch --index-url https://download.pytorch.org/whl/cpu && break; echo "lb torch retry $t"; done
mkdir -p /content/libero_cfg
export LIBERO_CONFIG_PATH=/content/libero_cfg PYTHONPATH=/content/LIBERO MUJOCO_GL=egl
echo n | $LB -c "import libero.libero" > /dev/null 2>&1
$LB -c "from libero.libero import benchmark; import robosuite, torch; print('lb ok', robosuite.__version__, torch.__version__)" || echo LB_BROKEN
# --- OneJev venv
[ -d /content/kev ] || git clone -q --depth 1 https://github.com/jaredpalmer/kev /content/kev
for t in 1 2 3; do (cd /content/kev && UV_PROJECT_ENVIRONMENT=/content/kv timeout 900 uv sync -q --extra serve --python 3.13) && break; echo "uv sync retry $t"; done
for t in 1 2 3; do timeout 900 uv pip install -q --python $KV "torch==2.8.0" "torchvision==0.23.0" --index-url https://download.pytorch.org/whl/cu128 && break; echo "torch retry $t"; done
for p in "flash-linear-attention==0.5.2" "triton==3.7.1"; do
  for t in 1 2 3; do timeout 300 uv pip install -q --python $KV "$p" && break; echo "retry $p $t"; done
done
uv pip install -q --python $KV --no-deps "https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.7.0/causal_conv1d-1.7.0%2Bcu12torch2.8cxx11abiTRUE-cp313-cp313-linux_x86_64.whl"
[ -d /content/OneJev ] || git clone -q https://github.com/OmniJev/OneJev.git /content/OneJev
uv pip install -q --python $KV --no-deps -e /content/OneJev
for p in pillow numpy mujoco pyyaml jinja2 safetensors huggingface_hub accelerate peft pyarrow fastapi uvicorn imageio imageio-ffmpeg av opencv-python-headless "transformers==5.17.0"; do
  n=$(echo $p | cut -d= -f1)
  for t in 1 2 3; do timeout 180 uv pip install -q --python $KV "$p" && { echo "ok $n"; break; } || echo "retry $n $t"; done
done
$KV -c "import torch, transformers, qev, fla, mujoco, PIL, peft, av; print('kv ok', torch.__version__, torch.cuda.is_available(), transformers.__version__)" || echo KV_BROKEN
if [ ! -d /content/OneJev_e ]; then
  git clone -q https://github.com/OmniJev/OneJev.git /content/OneJev_e
  git -C /content/OneJev_e checkout -q -f 81ce62f1597c91e46767d4d02d6ac2e18534fe94
  curl -sL -o /content/serve.patch https://huggingface.co/baselabs/elephant-1/resolve/main/serve.patch
  git -C /content/OneJev_e apply /content/serve.patch && echo "elephant patch ok"
fi
until grep -q -E "DL_ALL_DONE|Traceback" /content/dl_p4.log; do sleep 20; done
tail -4 /content/dl_p4.log
du -sh /content/data/*
echo SETUP_P4_DONE
