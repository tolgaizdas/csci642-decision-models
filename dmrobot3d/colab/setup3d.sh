#!/bin/bash
# SkillTable-3D on Colab: code bundle -> /content, two runtimes (kv: Kev + OneJev + MuJoCo; vv: vLLM + MuJoCo),
# elephant-1's pinned OneJev build, the decision datasets, and model downloads in the background.
set -x
cd /content
tar xzf /content/bundle3d.tgz -C /content            # dmrobot3d/ + dmrobot/{env,common}.py
[ -f /content/kevft.tgz ] && mkdir -p /content/runs && tar xzf /content/kevft.tgz -C /content/runs
pip install -q uv
# --- Panda model (MuJoCo Menagerie)
if [ ! -d /content/dmrobot3d/assets/panda ]; then
  git clone -q --depth 1 --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie.git /content/menagerie
  git -C /content/menagerie sparse-checkout set franka_emika_panda
  mkdir -p /content/dmrobot3d/assets && cp -r /content/menagerie/franka_emika_panda /content/dmrobot3d/assets/panda
fi
# --- kv: Kev runtime (as in the 2D runs) + OneJev + MuJoCo
[ -d /content/kev ] || git clone -q --depth 1 https://github.com/jaredpalmer/kev /content/kev
(cd /content/kev && UV_PROJECT_ENVIRONMENT=/content/kv uv sync -q --extra serve --python 3.13)
uv pip install -q --python /content/kv/bin/python "flash-linear-attention==0.5.2" "triton==3.7.1"
uv pip install -q --python /content/kv/bin/python --no-deps "https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.7.0/causal_conv1d-1.7.0%2Bcu12torch2.8cxx11abiTRUE-cp313-cp313-linux_x86_64.whl"
[ -d /content/OneJev ] || git clone -q https://github.com/OmniJev/OneJev.git /content/OneJev
uv pip install -q --python /content/kv/bin/python --no-deps -e /content/OneJev
uv pip install -q --python /content/kv/bin/python "torchvision==0.23.*" peft pyyaml pyarrow jinja2 fastapi uvicorn mujoco imageio imageio-ffmpeg pillow
/content/kv/bin/python -c "import torch, transformers, kev, qev, fla, mujoco, torchvision; print('kv ok', torch.__version__, transformers.__version__, mujoco.__version__)"
# --- elephant-1 / mammoth-1 runtime: OneJev @81ce62f + serve.patch (used via PYTHONPATH in front of the editable OneJev)
if [ ! -d /content/OneJev_e ]; then
  git clone -q https://github.com/OmniJev/OneJev.git /content/OneJev_e
  git -C /content/OneJev_e checkout -q -f 81ce62f1597c91e46767d4d02d6ac2e18534fe94
  curl -sL -o /content/serve.patch https://huggingface.co/baselabs/elephant-1/resolve/main/serve.patch
  git -C /content/OneJev_e apply /content/serve.patch && echo "elephant patch ok"
fi
# --- datasets (CPU + EGL rendering) while the vLLM env installs
cd /content/dmrobot3d
export MUJOCO_GL=egl PYTHONUNBUFFERED=1
(/content/kv/bin/python gen3d.py --out data3d --eval_eps 240 --train_eps 1200 --workers 10 > /content/gen3d.log 2>&1;
 /content/kv/bin/python to_onejev3d.py data3d/train.jsonl data3d/train_onejev.jsonl >> /content/gen3d.log 2>&1; echo GEN_DONE >> /content/gen3d.log) &
# --- vv: vLLM + MuJoCo
[ -d /content/vv ] || uv venv -q /content/vv --python 3.12
uv pip install -q --python /content/vv/bin/python vllm numpy ninja mujoco imageio imageio-ffmpeg pillow
/content/vv/bin/python -c "import vllm, torch, mujoco; print('vv ok', vllm.__version__, torch.__version__)"
# --- model downloads (background, sequential)
export HF_HUB_DISABLE_PROGRESS_BARS=1
(for m in OmniJev/OneJev1.6-4B Qwen/Qwen3.5-4B OmniJev/OneJev1.6-0.8B OmniJev/OneJev1.6-9B baselabs/elephant-1 Qwen/Qwen3.5-9B; do
   /content/kv/bin/hf download -q $m > /dev/null 2>&1 && echo "downloaded $m" || echo "FAILED $m"; done > /content/downloads.log 2>&1; echo DL_DONE >> /content/downloads.log) &
wait
cat /content/gen3d.log | tail -5
echo SETUP_DONE
