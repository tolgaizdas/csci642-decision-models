#!/bin/bash
# Light setup for the L4 continuation: OneJev venv (judge inference only), LIBERO venv, elephant-1. No data regeneration.
set -x
cd /content
until gzip -t /content/bundle_l4.tgz 2>/dev/null; do sleep 5; done
tar xzf /content/bundle_l4.tgz -C /content 2>/dev/null
pip install -q uv
export UV_HTTP_TIMEOUT=60 HF_HUB_DISABLE_PROGRESS_BARS=1
KV=/content/kv/bin/python; LB=/content/lb/bin/python
nohup python3 -c "from huggingface_hub import snapshot_download as s; print(s('baselabs/elephant-1'), flush=True); print('DL_DONE')" > /content/dl_l4.log 2>&1 &
[ -d /content/kev ] || git clone -q --depth 1 https://github.com/jaredpalmer/kev /content/kev
for t in 1 2 3; do (cd /content/kev && UV_PROJECT_ENVIRONMENT=/content/kv timeout 900 uv sync -q --extra serve --python 3.13) && break; echo "uv sync retry $t"; done
for t in 1 2 3; do timeout 900 uv pip install -q --python $KV "torch==2.8.0" "torchvision==0.23.0" --index-url https://download.pytorch.org/whl/cu128 && break; done
for p in "flash-linear-attention==0.5.2" "triton==3.7.1"; do for t in 1 2 3; do timeout 300 uv pip install -q --python $KV "$p" && break; done; done
uv pip install -q --python $KV --no-deps "https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.7.0/causal_conv1d-1.7.0%2Bcu12torch2.8cxx11abiTRUE-cp313-cp313-linux_x86_64.whl"
[ -d /content/OneJev ] || git clone -q https://github.com/OmniJev/OneJev.git /content/OneJev
uv pip install -q --python $KV --no-deps -e /content/OneJev
for p in pillow numpy mujoco pyyaml jinja2 safetensors huggingface_hub accelerate peft pyarrow fastapi uvicorn imageio "transformers==5.17.0"; do
  for t in 1 2 3; do timeout 180 uv pip install -q --python $KV "$p" && break; done
done
$KV -c "import torch, transformers, qev, fla, mujoco; print('kv ok', torch.cuda.get_device_name(0))" || echo KV_BROKEN
git clone -q https://github.com/OmniJev/OneJev.git /content/OneJev_e
git -C /content/OneJev_e checkout -q -f 81ce62f1597c91e46767d4d02d6ac2e18534fe94
curl -sL -o /content/serve.patch https://huggingface.co/baselabs/elephant-1/resolve/main/serve.patch
git -C /content/OneJev_e apply /content/serve.patch && echo "elephant patch ok"
git clone -q --depth 1 https://github.com/Lifelong-Robot-Learning/LIBERO.git /content/LIBERO
sed -i 's/init_states = torch.load(init_states_path)/init_states = torch.load(init_states_path, weights_only=False)/' /content/LIBERO/libero/libero/benchmark/__init__.py
uv venv -q /content/lb --python 3.10
for t in 1 2 3; do timeout 900 uv pip install -q --python $LB "robosuite==1.4.0" "mujoco==3.2.3" "bddl==1.0.1" "numpy<2" easydict "gym==0.25.2" "hydra-core==1.2.0" cloudpickle future opencv-python-headless h5py matplotlib imageio pillow termcolor numba scipy pyyaml tqdm && break; done
for t in 1 2 3; do timeout 900 uv pip install -q --python $LB torch --index-url https://download.pytorch.org/whl/cpu && break; done
mkdir -p /content/libero_cfg
export MPLBACKEND=Agg LIBERO_CONFIG_PATH=/content/libero_cfg PYTHONPATH=/content/LIBERO MUJOCO_GL=egl
echo n | $LB -c "import libero.libero" > /dev/null 2>&1
$LB -c "from libero.libero import benchmark; import robosuite; print('lb ok')" || echo LB_BROKEN
until grep -q -E "DL_DONE|Traceback" /content/dl_l4.log; do sleep 15; done
nproc; free -g | head -2; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo SETUP_L4_DONE
