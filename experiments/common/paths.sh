# Shared settings for all three experiments. Every script sources this file.
# Override any variable by exporting it before you run a script, e.g.  WORK=/data/dm bash 1_planner/setup.sh

EXP_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Large files (venvs, datasets, model runs, raw results) go here. It is git-ignored.
export WORK="${WORK:-$EXP_ROOT/work}"
export VENVS="${VENVS:-$WORK/venvs}"

# Decision-model environment: OneJev engine pinned for Elephant-1, plus transformers (also runs RoboReward-8B).
export PY_DM="${PY_DM:-$VENVS/dm/bin/python}"
export ONEJEV_DIR="${ONEJEV_DIR:-$WORK/OneJev}"
export ONEJEV_COMMIT=81ce62f1597c91e46767d4d02d6ac2e18534fe94
export ELEPHANT="${ELEPHANT:-baselabs/elephant-1}"

# MuJoCo rendering: egl on a GPU machine, osmesa on a CPU-only machine (needs: apt install libosmesa6).
if [ -z "${MUJOCO_GL:-}" ]; then
  if command -v nvidia-smi > /dev/null 2>&1; then MUJOCO_GL=egl; else MUJOCO_GL=osmesa; fi
fi
export MUJOCO_GL
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-$MUJOCO_GL}"

export NPROC="${NPROC:-$(nproc 2>/dev/null || echo 8)}"
export HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1

# Run a command, keep its full output in a log file, and print a one-line status.
run_logged() {
  local log="$1"; shift
  mkdir -p "$(dirname "$log")"
  echo "[$(date +%T)] start: $(basename "$log" .log)"
  if "$@" > "$log" 2>&1; then
    echo "[$(date +%T)] done:  $(basename "$log" .log)"
  else
    echo "[$(date +%T)] FAILED: $(basename "$log" .log) (last lines of $log):"; tail -n 15 "$log"; return 1
  fi
}
