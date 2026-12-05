# Settings for the judge-GRPO experiment. Sourced by every script in this folder; override by exporting first.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../common/paths.sh"
P4="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="$P4/src"
P2_SRC="$EXP_ROOT/2_judge_selftrain/src"   # Experiment 2's judge.py (the pointwise question) is reused, not copied

RAW="${RAW:-$WORK/judge_grpo}"         # large outputs (checkpoints, rollouts, frames)
LOGS="${LOGS:-$RAW/logs}"
RESULTS="${RESULTS:-$P4/results}"      # summary tables (small, kept in git)

# ---- Step 0: offline groupwise-judge check on Experiment 2's practice attempts (no robot, no training)
# 300 attempts, 30 per LIBERO-Object task, about 15% successes, already scored pointwise by Elephant-1 (p_cor).
PRACTICE="${PRACTICE:-$WORK/selftrain/p1/practice}"
PRACTICE_SCORES="${PRACTICE_SCORES:-$WORK/selftrain/p1/judge/scores.jsonl}"
G="${G:-8}"                            # rollouts per group (the GRPO group size)
GROUPS_PER_TASK="${GROUPS_PER_TASK:-20}"
ORDERINGS="${ORDERINGS:-2}"            # random orderings of the group shown to the judge, averaged (position bias)
POINT_THRESHOLD="${POINT_THRESHOLD:-0.5}"  # pointwise judge answers "none" when the best p_cor is below this
GROUP_SEED="${GROUP_SEED:-0}"

# ---- MiniVLA (steps 1-2): its own environment (torch 2.2, transformers 4.40, robosuite 1.4, LIBERO on PYTHONPATH)
export PY_MINIVLA="${PY_MINIVLA:-$VENVS/minivla/bin/python}"
MINIVLA_REPO="${MINIVLA_REPO:-$RAW/openvla-mini}"     # Stanford-ILIAD/openvla-mini @ 0822b36
BASE_CKPT="${BASE_CKPT:-$RAW/ckpt/minivla-libero90-prismatic/checkpoints/step-122500-epoch-55-loss=0.0743.pt}"
RLDS_ROOT="${RLDS_ROOT:-$RAW/data/modified_libero_rlds}"   # openvla/modified_libero_rlds, libero_object_no_noops only
SFT_DATA="${SFT_DATA:-$RAW/sft_data}"
SFT_RUNS="${SFT_RUNS:-$RAW/sft}"
K_DEMOS_LIST="${K_DEMOS_LIST:-2 5 10}" # demos per task for the warm start; keep the one at 30-60% success
SFT_EPOCHS="${SFT_EPOCHS:-10}"
SFT_SAVE_EPOCHS="${SFT_SAVE_EPOCHS:-5 10}"
SFT_EVAL_LAYOUTS="${SFT_EVAL_LAYOUTS:-10}"   # quick check: 10 tasks x 10 start layouts; the final evaluation uses all 50
EVAL_WORKERS="${EVAL_WORKERS:-6}"

# Run the MiniVLA environment's Python with LIBERO importable (EGL on a GPU machine).
mv_py() {
  PRISMATIC_DATA_ROOT="$RAW/data" PYTHONPATH="$WORK/LIBERO" LIBERO_CONFIG_PATH="$WORK/libero_cfg" \
    TF_CPP_MIN_LOG_LEVEL=2 MPLBACKEND=Agg "$PY_MINIVLA" "$@"
}

# ---- GRPO (steps 3-4): 2 GPUs per run (policy on GPU 0; Elephant-1 and the background evaluations on GPU 1)
GRPO_RUNS="${GRPO_RUNS:-$RAW/grpo}"
SFT_K="${SFT_K:-5}"                    # which warm start to use (set after step 2's success check)
SFT_EPOCH="${SFT_EPOCH:-10}"
JUDGE_SERVER="${JUDGE_SERVER:-$EXP_ROOT/2_judge_selftrain/ppo/libero_ppo/judge_server.py}"
GRPO_ITERS="${GRPO_ITERS:-40}"
GRPO_GROUPS="${GRPO_GROUPS:-16}"   # groups with a score spread per iteration (8 attempts each)
GRPO_EXTRA="${GRPO_EXTRA:-}"            # extra grpo_minivla.py flags, e.g. "--lr 1e-5 --max-samples 1024"
