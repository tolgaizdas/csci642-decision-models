#!/bin/bash
# CPU runtime: retrain + eval with per-task top-3 filters from each judge (3 seeds each)
cd /content
until gzip -t topk_a.tgz 2>/dev/null && gzip -t topk_b.tgz 2>/dev/null && gzip -t filt.tgz 2>/dev/null; do sleep 5; done
mkdir -p /content/tk && tar xzf topk_a.tgz -C /content/tk 2>/dev/null && tar xzf topk_b.tgz -C /content/tk 2>/dev/null && tar xzf filt.tgz -C /content/tk/lib/judge 2>/dev/null
ls /content/tk/lib/judge; nproc
apt-get -qq update > /dev/null 2>&1; apt-get -qq install -y libosmesa6 libgl1 > /dev/null 2>&1
pip install -q uv; export UV_HTTP_TIMEOUT=60
[ -d /content/LIBERO ] || git clone -q --depth 1 https://github.com/Lifelong-Robot-Learning/LIBERO.git /content/LIBERO
sed -i 's/init_states = torch.load(init_states_path)/init_states = torch.load(init_states_path, weights_only=False)/' /content/LIBERO/libero/libero/benchmark/__init__.py
LB=/content/lb/bin/python
uv venv -q /content/lb --python 3.10
for t in 1 2 3; do timeout 900 uv pip install -q --python $LB "robosuite==1.4.0" "mujoco==3.2.3" "bddl==1.0.1" "numpy<2" easydict "gym==0.25.2" "hydra-core==1.2.0" cloudpickle future opencv-python-headless h5py matplotlib imageio pillow termcolor numba scipy pyyaml tqdm PyOpenGL && break; done
for t in 1 2 3; do timeout 900 uv pip install -q --python $LB torch --index-url https://download.pytorch.org/whl/cpu && break; done
mkdir -p /content/libero_cfg
export MPLBACKEND=Agg LIBERO_CONFIG_PATH=/content/libero_cfg PYTHONPATH=/content/LIBERO MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa PYTHONUNBUFFERED=1
echo n | $LB -c "import libero.libero" > /dev/null 2>&1
cd /content/tk/dmrobot3d
P=$(nproc); T=/content/tk/lib; O=/content/tk/out; mkdir -p $O
for s in 0 1 2; do for F in $(ls $T/judge | grep -E '^filter_.*_top3\.json$' | sed 's/^filter_//; s/\.json$//'); do
  n=${F}_s$s
  $LB libero_bc.py retrain --demos /content/tk/demos.npz --k 5 --add $T/roll --filter $T/judge/filter_$F.json --thresh 0.5 --seed $s --out $O/$n/pol 2>&1 | grep accepted | sed "s/^/$n /"
  $LB libero_bc.py rollout --policy $O/$n/pol --mode eval --procs $P --out $O/$n/eval < /dev/null 2>&1 | grep '"n"' | cut -c1-60 | sed "s/^/[$(date +%T)] $n /"
done; done
cd /content/tk && tar czf /content/judge_results.tgz out && ls -la /content/judge_results.tgz
echo JUDGES_DONE
