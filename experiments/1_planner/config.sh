# Settings for the planner experiment. Sourced by every script in this folder; override by exporting before running.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../common/paths.sh"
P1="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="$P1/src"

export PANDA_DIR="${PANDA_DIR:-$WORK/assets/panda}"       # Franka Panda model (MuJoCo Menagerie)
export PY_VLLM="${PY_VLLM:-$VENVS/vllm/bin/python}"       # vLLM environment for the Qwen baseline
VLLM_SPEC="${VLLM_SPEC:-vllm}"                             # pip spec; the original runs used the latest vLLM (Nov 2026)

DATA="${DATA:-$WORK/planner/data}"            # generated decision dataset (images + jsonl)
RUNS="${RUNS:-$WORK/planner/runs}"            # fine-tuned models
OFFLINE="${OFFLINE:-$WORK/planner/offline}"   # per-decision offline results (large)
LOGS="${LOGS:-$WORK/planner/logs}"
RESULTS="${RESULTS:-$P1/results}"             # closed-loop episodes + summaries (small, kept in git)

N_TRAIN_EPS="${N_TRAIN_EPS:-1200}"  # dataset size (the original: 1200 training / 240 evaluation episodes)
N_EVAL_EPS="${N_EVAL_EPS:-240}"
QWEN="${QWEN:-Qwen/Qwen3.5-4B}"   # the reasoning baseline (zero-shot, thinking mode)
FT_SEEDS="${FT_SEEDS:-0 1 2}"     # fine-tuning seeds for Elephant-1 and for Qwen; seed 0 is the original Elephant-1 run
FT_STEPS="${FT_STEPS:-250}"
# Ordinary VLM fine-tuned with the same data and budget as Elephant-1. Default: Qwen3.5-9B, the model Elephant-1 is
# built on, so the only difference is "decision model vs ordinary model". Set QWEN_FT_BASE=Qwen/Qwen3.5-4B and
# QWEN_FT_TAG=qwen4b to fine-tune the 4B baseline model instead.
QWEN_FT_BASE="${QWEN_FT_BASE:-Qwen/Qwen3.5-9B}"
QWEN_FT_TAG="${QWEN_FT_TAG:-qwen9b}"   # names: ${QWEN_FT_TAG}_zs (zero-shot) and ${QWEN_FT_TAG}_ft_s<seed>, letter mode
N_EPISODES="${N_EPISODES:-48}"    # closed-loop episodes per policy and world (6 per task family)
N_THINK="${N_THINK:-48}"          # episodes for the slow thinking model (the original run used 16)
VIDEO_EPS="${VIDEO_EPS:-}"        # e.g. "0,2,5" to save mp4s of those closed-loop episodes
