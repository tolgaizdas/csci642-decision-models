#!/usr/bin/env bash
# OneJev + MuJoCo and the same Panda assets used by Experiment 1. No LIBERO or vLLM environment needed.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"
bash "$EXP_ROOT/common/setup_dm_env.sh"
uv pip install -q --python "$PY_DM" mujoco imageio imageio-ffmpeg
if [ ! -f "$PANDA_DIR/panda.xml" ]; then
  model_tmp=$(mktemp -d "$WORK/ppo-menagerie.XXXXXX")
  trap 'rm -rf "$model_tmp"' EXIT
  git clone -q --depth 1 --filter=blob:none --sparse \
    https://github.com/google-deepmind/mujoco_menagerie.git "$model_tmp"
  git -C "$model_tmp" sparse-checkout set franka_emika_panda
  mkdir -p "$PANDA_DIR"
  cp -r "$model_tmp/franka_emika_panda/." "$PANDA_DIR/"
fi
ppo_python -c 'import os; from huggingface_hub import snapshot_download; print(snapshot_download(os.environ["ELEPHANT"]))'
echo "PPO setup done: $PY_DM, Panda at $PANDA_DIR"
