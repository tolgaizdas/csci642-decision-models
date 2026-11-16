#!/usr/bin/env bash
# Submits all three experiments as dependent SLURM jobs (run each experiment's setup.sh first).
#   bash slurm/submit_all.sh            # all three
#   bash slurm/submit_all.sh 1 3        # only experiments 1 and 3
# Override the partition with PARTITION=nlp (more GPUs, but jobs there can be cancelled by nlp_hiprio jobs).
set -euo pipefail
EXP="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOGDIR="$EXP/work/slurm_logs"; mkdir -p "$LOGDIR"
ACCOUNT="${ACCOUNT:-robinjia_875}"
PARTITION="${PARTITION:-nlp_hiprio}"
WHICH="${*:-1 2 3}"

sub() {  # sub <script> [extra sbatch args...]  -> prints the job id
  local s="$1"; shift
  sbatch --parsable --account="$ACCOUNT" --partition="$PARTITION" --chdir="$EXP" \
    --output="$LOGDIR/%x-%j.out" "$@" "$EXP/slurm/$s.sbatch"
}

for e in $WHICH; do case $e in
  1)
    a=$(sub p1_data); b=$(sub p1_finetune --dependency=afterok:$a); c=$(sub p1_eval --dependency=afterok:$b)
    echo "exp 1 planner:    data $a -> finetune $b -> offline+closed loop+stats $c" ;;
  2)
    source "$EXP/2_judge_selftrain/config.sh"
    read -r -a R <<< "$RULES"
    a=$(sub p2_base); b=$(sub p2_judge --dependency=afterok:$a)
    c=$(sub p2_retrain --dependency=afterok:$b --array=0-$(( ${#R[@]} - 1 )) --output="$LOGDIR/%x-%A_%a.out")
    d=$(sub p2_report --dependency=afterok:$c)
    echo "exp 2 selftrain:  base+practice $a -> judge+filters $b -> retrain array $c (${#R[@]} rules: $RULES) -> report $d" ;;
  3)
    a=$(sub p3_frames); b=$(sub p3_elephant --dependency=afterok:$a); c=$(sub p3_roboreward --dependency=afterok:$a)
    d=$(sub p3_report --dependency=afterok:$b:$c)
    echo "exp 3 roboreward: frames $a -> elephant $b + roboreward-8b $c -> report $d" ;;
  *) echo "unknown experiment $e" >&2; exit 1 ;;
esac; done
echo "logs: $LOGDIR   (squeue -u $USER)"
