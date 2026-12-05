#!/usr/bin/env bash
# One-time setup for the self-training experiment:
#   LIBERO environment (CPU is enough), LIBERO-Object human demos, and - on a GPU machine - the decision-model
#   environment for the judge. Set SKIP_DM=1 on a CPU-only machine; run 03_judge.sh on a GPU machine instead.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"

mkdir -p "$WORK" "$VENVS" "$LIBERO_CONFIG_PATH"
export UV_HTTP_TIMEOUT=120

# LIBERO source
if [ ! -d "$LIBERO_DIR/.git" ]; then
  git clone -q --depth 1 https://github.com/Lifelong-Robot-Learning/LIBERO.git "$LIBERO_DIR"
  # Newer torch defaults to weights_only=True, which cannot read LIBERO's start-layout files.
  sed -i 's/init_states = torch.load(init_states_path)/init_states = torch.load(init_states_path, weights_only=False)/' \
    "$LIBERO_DIR/libero/libero/benchmark/__init__.py"
fi

# LIBERO environment (Python 3.10, CPU torch)
[ -x "$PY_LIBERO" ] || uv venv -q --python 3.10 "$VENVS/libero"
uv pip install -q --python "$PY_LIBERO" "robosuite==1.4.0" "mujoco==3.2.3" "bddl==1.0.1" "numpy<2" easydict \
  "gym==0.25.2" "hydra-core==1.2.0" cloudpickle future opencv-python-headless h5py matplotlib imageio pillow \
  termcolor numba scipy pyyaml tqdm PyOpenGL huggingface_hub
uv pip install -q --python "$PY_LIBERO" torch --index-url https://download.pytorch.org/whl/cpu
echo n | lb -c "import libero.libero" > /dev/null 2>&1 || true  # the first import asks a question and writes its config
lb -c "from libero.libero import benchmark; import robosuite, torch; \
print('libero env ok: robosuite', robosuite.__version__, '| torch', torch.__version__)"

# LIBERO-Object human demos
if ! ls "$LIBERO_DATA"/*.hdf5 > /dev/null 2>&1; then
  "$PY_LIBERO" -c "
from huggingface_hub import snapshot_download
snapshot_download('yifengzhu-hf/LIBERO-datasets', repo_type='dataset', allow_patterns=['libero_object/*'],
                  local_dir='$(dirname "$LIBERO_DATA")')
"
fi
echo "demos: $(ls "$LIBERO_DATA"/*.hdf5 | wc -l) files in $LIBERO_DATA"

# Rendering check: one photo from the judge's camera
( cd "$SRC" && lb -c "
import libero_bc as L
env, t = L.make_env(0); env.reset(); img = L.render(env); env.close()
print('render ok', img.shape, 'mean pixel', round(float(img.mean()), 1))
" )

# Decision-model environment for the judge (GPU machines only)
if [ "${SKIP_DM:-0}" != 1 ]; then
  bash "$EXP_ROOT/common/setup_dm_env.sh"
  "$PY_DM" -c "from huggingface_hub import snapshot_download as s; print('downloaded', s('$ELEPHANT'))"
fi
echo "setup done"
