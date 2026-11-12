#!/bin/bash
# L4: replay the 300 judged LIBERO episodes to recover their final images, then score them with Qwen3-VL-8B-Instruct
cd /content
until gzip -t /content/topk_a.tgz 2>/dev/null && gzip -t /content/vlm_code.tgz 2>/dev/null; do sleep 5; done
mkdir -p /content/tk && tar xzf topk_a.tgz -C /content/tk 2>/dev/null && tar xzf vlm_code.tgz -C /content/tk 2>/dev/null
nproc; free -g | head -2; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
pip install -q -U "transformers>=4.57" accelerate > /content/pip_tf.log 2>&1 &
nohup python3 -c "from huggingface_hub import snapshot_download as s; print(s('Qwen/Qwen3-VL-8B-Instruct')); print('DL_DONE')" > /content/dl.log 2>&1 &
apt-get -qq update > /dev/null 2>&1; apt-get -qq install -y libosmesa6 libgl1 > /dev/null 2>&1; echo apt done
pip install -q uv; export UV_HTTP_TIMEOUT=60
[ -d /content/LIBERO ] || git clone -q --depth 1 https://github.com/Lifelong-Robot-Learning/LIBERO.git /content/LIBERO
sed -i 's/init_states = torch.load(init_states_path)/init_states = torch.load(init_states_path, weights_only=False)/' /content/LIBERO/libero/libero/benchmark/__init__.py
LB=/content/lb/bin/python
uv venv -q /content/lb --python 3.10
for t in 1 2 3; do timeout 900 uv pip install -q --python $LB "robosuite==1.4.0" "mujoco==3.2.3" "bddl==1.0.1" "numpy<2" easydict "gym==0.25.2" "hydra-core==1.2.0" cloudpickle future opencv-python-headless h5py matplotlib imageio pillow termcolor numba scipy pyyaml tqdm PyOpenGL && break; done
for t in 1 2 3; do timeout 900 uv pip install -q --python $LB torch --index-url https://download.pytorch.org/whl/cpu && break; done
mkdir -p /content/libero_cfg
cd /content/tk/dmrobot3d
( export MPLBACKEND=Agg LIBERO_CONFIG_PATH=/content/libero_cfg PYTHONPATH=/content/LIBERO MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
  echo n | $LB -c "import libero.libero" > /dev/null 2>&1
  $LB libero_bc.py replay --roll /content/tk/lib/roll --out /content/tk/rp --procs $(nproc) 2>&1 | tail -1 )
wait; tail -2 /content/pip_tf.log
until grep -q -E "DL_DONE|Traceback" /content/dl.log; do sleep 10; done
python3 -c "import transformers, torch; print('tf', transformers.__version__, torch.__version__)"
python3 libero_vlm_judge.py --images /content/tk/rp --items /content/tk/lib/roll/items.jsonl --model Qwen/Qwen3-VL-8B-Instruct --out /content/tk/qwen_judge 2>&1 | grep -v Warning | tail -12
cp /content/tk/rp/replay.jsonl /content/tk/qwen_judge/ 2>/dev/null
cd /content/tk && tar czf /content/qwen_judge.tgz qwen_judge && ls -la /content/qwen_judge.tgz
echo VLM_DONE
