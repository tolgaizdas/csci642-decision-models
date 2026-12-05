#!/usr/bin/env bash
# One-time setup for the planner experiment: decision-model env (+ MuJoCo), vLLM env, Panda model, model weights.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"

bash "$EXP_ROOT/common/setup_dm_env.sh"
uv pip install -q --python "$PY_DM" mujoco imageio imageio-ffmpeg

# vLLM environment for the Qwen thinking baseline (separate: vLLM pins its own torch)
[ -x "$PY_VLLM" ] || uv venv -q --python 3.12 "$VENVS/vllm"
uv pip install -q --python "$PY_VLLM" "$VLLM_SPEC" numpy mujoco imageio imageio-ffmpeg pillow
"$PY_VLLM" -c "import vllm, mujoco; print('vllm env ok', vllm.__version__)"

# Franka Panda model from MuJoCo Menagerie
if [ ! -f "$PANDA_DIR/panda.xml" ]; then
  tmp="$WORK/menagerie"
  rm -rf "$tmp"
  git clone -q --depth 1 --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie.git "$tmp"
  git -C "$tmp" sparse-checkout set franka_emika_panda
  mkdir -p "$(dirname "$PANDA_DIR")" && cp -r "$tmp/franka_emika_panda" "$PANDA_DIR" && rm -rf "$tmp"
fi
echo "Panda model: $PANDA_DIR"

# Model weights into the Hugging Face cache
"$PY_DM" -c "
from huggingface_hub import snapshot_download as s
for m in ['$ELEPHANT', '$QWEN', '$QWEN_FT_BASE']: print('downloaded', s(m))
"
echo "setup done"
