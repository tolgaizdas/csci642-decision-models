#!/bin/bash
# extra setup on the phase-3 runtime: LIBERO venv + phase-4 downloads (the OneJev venv already exists)
set -x
export UV_HTTP_TIMEOUT=60 HF_HUB_DISABLE_PROGRESS_BARS=1
LB=/content/lb/bin/python
mkdir -p /content/data
nohup python3 -c "
from huggingface_hub import snapshot_download as s
print(s('yifengzhu-hf/LIBERO-datasets', repo_type='dataset', allow_patterns=['libero_object/*'], local_dir='/content/data/libero'), flush=True)
print(s('teetone/RoboReward', repo_type='dataset', allow_patterns=['test/*'], local_dir='/content/data/roboreward'), flush=True)
for r in ['teetone/RoboReward-8B','teetone/RoboReward-4B','Qwen/Qwen3-VL-8B-Instruct']: print(s(r), flush=True)
print('DL_ALL_DONE', flush=True)
" > /content/dl_p4.log 2>&1 &
[ -d /content/LIBERO ] || git clone -q --depth 1 https://github.com/Lifelong-Robot-Learning/LIBERO.git /content/LIBERO
sed -i 's/init_states = torch.load(init_states_path)/init_states = torch.load(init_states_path, weights_only=False)/' /content/LIBERO/libero/libero/benchmark/__init__.py
uv venv -q /content/lb --python 3.10
for t in 1 2 3; do timeout 900 uv pip install -q --python $LB "robosuite==1.4.0" "mujoco==3.2.3" "bddl==1.0.1" "numpy<2" easydict "gym==0.25.2" "hydra-core==1.2.0" cloudpickle future opencv-python-headless h5py matplotlib imageio pillow termcolor numba scipy pyyaml tqdm && break; echo "lb retry $t"; done
for t in 1 2 3; do timeout 900 uv pip install -q --python $LB torch --index-url https://download.pytorch.org/whl/cpu && break; echo "lb torch retry $t"; done
mkdir -p /content/libero_cfg
export MPLBACKEND=Agg LIBERO_CONFIG_PATH=/content/libero_cfg PYTHONPATH=/content/LIBERO MUJOCO_GL=egl
echo n | $LB -c "import libero.libero" > /dev/null 2>&1
$LB -c "from libero.libero import benchmark; import robosuite, torch; print('lb ok', robosuite.__version__, torch.__version__)" || echo LB_BROKEN
cd /content/dmrobot3d && $LB - <<'PY'
import os, numpy as np
os.environ.setdefault("MUJOCO_GL", "egl")
import libero_bc as L
env, t = L.make_env(0); env.reset()
img = L.render(env); print("render ok", img.shape, img.mean())
PY
until grep -q -E "DL_ALL_DONE|Traceback" /content/dl_p4.log; do sleep 20; done
tail -3 /content/dl_p4.log; du -sh /content/data/*
echo SETUP_P4B_DONE
