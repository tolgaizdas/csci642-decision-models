#!/bin/bash -l
#SBATCH --job-name=p2_judge_bidir
#SBATCH --account=robinjia_875
#SBATCH --partition=nlp_hiprio
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --gres=gpu:rtxa6000:1
#SBATCH --export=NONE
#SBATCH --output=work/slurm_logs/%x-%j.out
# Self-training judge rerun with Elephant-1's block-bidirectional attention, on the same 300 practice photos.
#   1. bench_judges.py: batched scores vs decide(), and timing of Elephant-1 (causal and bidirectional) and Qwen3.5-9B
#   2. judge.py: the scores used for retraining (bidirectional, 16 per batch) with timing -> p1/judge_elephant_bidir
#      and a timed rerun of the Qwen judge at the same batch size -> bench_judges/qwen9b (the original is kept)
#   3. keep-lists (elephant_bidir_top{k}, elephant_bidir_t0.5)
set -euo pipefail
source slurm/_job_env.sh
source 2_judge_selftrain/config.sh
export HF_HUB_OFFLINE=1
SD=2_judge_selftrain
# one process per judge: a model is not fully freed within a process, which ran out of memory and skewed peak memory
for spec in "elephant=decision:$ELEPHANT" "elephant_bidir=decision_cfg:$ELEPHANT" "qwen9b=vlm:$VLM_JUDGE"; do
  "$PY_DM" $SD/src/bench_judges.py --rollouts "$RAW/p1/practice" --out "$RAW/bench_judges/${spec%%=*}" --judge "$spec"
done
# stop here if batching does not reproduce one-at-a-time scoring with bidirectional attention
"$PY_DM" - "$RAW/bench_judges/elephant_bidir/bench.json" <<'PY'
import json, sys
w = json.load(open(sys.argv[1]))["judges"]["elephant_bidir"]["ways"]
for k in ("batch1", "batch16"):
    print(k, "max diff from decide():", w[k]["max_diff_from_decide"], "verdicts changed:", w[k]["verdicts_changed_at_0_5"])
    if w[k]["max_diff_from_decide"] > 0.05: sys.exit("batched scores differ too much from decide(); not continuing")
PY
run_logged "$LOGS/judge_elephant_bidir_p1.log" "$PY_DM" $SD/src/judge.py --rollouts "$RAW/p1/practice" --model "$ELEPHANT" \
  --configured --batch 16 --out "$RAW/p1/judge_elephant_bidir"
run_logged "$LOGS/judge_qwen9b_timed_p1.log" "$PY_DM" $SD/src/judge.py --rollouts "$RAW/p1/practice" --model "$VLM_JUDGE" \
  --kind vlm --batch 16 --out "$RAW/bench_judges/qwen9b"
cat "$RAW/p1/judge_elephant_bidir/metrics.json"; echo; cat "$RAW/bench_judges/qwen9b/metrics.json"; echo
bash $SD/04_filters.sh
