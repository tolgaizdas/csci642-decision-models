# Settings for the self-training experiment. Sourced by every script in this folder; override by exporting first.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../common/paths.sh"
P2="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="$P2/src"

export PY_LIBERO="${PY_LIBERO:-$VENVS/libero/bin/python}"     # Python 3.10 + robosuite 1.4 + CPU torch
export LIBERO_DIR="${LIBERO_DIR:-$WORK/LIBERO}"
export LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-$WORK/libero_cfg}"
LIBERO_DATA="${LIBERO_DATA:-$WORK/data/libero/libero_object}"  # 50 human demos x 10 tasks (hdf5)

RAW="${RAW:-$WORK/selftrain}"          # demos, policies, practice photos, per-run evaluations (large)
LOGS="${LOGS:-$RAW/logs}"
RESULTS="${RESULTS:-$P2/results}"      # summary tables (small, kept in git)

K_DEMOS=5                              # human demos per task for the starting policy
N_PRACTICE="${N_PRACTICE:-30}"         # practice attempts per task (30 x 10 tasks = 300)
NOISE="${NOISE:-0.1}"                  # action noise during practice
PRACTICE_SEEDS="${PRACTICE_SEEDS:-1}"  # 1 = the original 300 attempts; "1 2 3" also measures practice-to-practice variation
TRAIN_SEEDS="${TRAIN_SEEDS:-0 1 2}"
TOPK="${TOPK:-1 3 5}"                  # attempts kept per task; fixed in advance, all reported

VLM_JUDGE="${VLM_JUDGE:-Qwen/Qwen3.5-9B}"  # baseline judge (03b_judge_vlm.sh): a general VLM, zero-shot
VLM_TAG="${VLM_TAG:-qwen9b}"              # its rules: qwen9b_top{k}, qwen9b_yesno_top{k}, qwen9b_t0.5

# Rules to retrain with (each costs ~15 min on 8 CPU cores per training seed and practice seed). See src/filters.py.
RULES="${RULES:-all oracle judge_top1 judge_top3 judge_top5 random_top1 random_top3 random_top5 oracle_top3 judge_t0.5}"

# Run the LIBERO environment's Python with LIBERO importable.
lb() { PYTHONPATH="$LIBERO_DIR" MPLBACKEND=Agg "$PY_LIBERO" "$@"; }
