#!/bin/bash -l
#SBATCH --job-name=p2_videos
#SBATCH --account=robinjia_875
#SBATCH --partition=nlp_hiprio
#SBATCH --gres=gpu:rtxa6000:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=1:00:00
#SBATCH --export=NONE
#SBATCH --chdir=/project2/robinjia_875/lijc/csci642-decision-models/experiments
#SBATCH --output=work/maniskill_univ/logs/videos_%j.log
# Rollout videos: decision-model-judge PPO policies vs baselines (ms_video.py), one mp4 + png + json per task.
set -euo pipefail
source slurm/_job_env.sh
export MS_ASSET_DIR="$PWD/work/maniskill/data" HF_HUB_OFFLINE=1
PY="$PWD/work/venvs/maniskill/bin/python"
V="$PWD/2_judge_selftrain/ppo/maniskill/ms_video.py"
R="$PWD/work/maniskill_univ"
OUT="$PWD/2_judge_selftrain/results/maniskill_univ/videos"
mkdir -p "$OUT"

video() {   # video TASK TITLE RUN_KEY:LABEL ...   (start / priv / dense / rm_qwen baselines first)
  local t=$1 title=$2; shift 2
  local args=(--run "Start policy=$R/$t/init" --run "Ground truth (sim)=$R/$t/runs/priv/s0"
              --run "Dense (ManiSkill)=$R/$t/runs/dense/s0" --run "Qwen3.5-4B RM=$R/$t/runs/rm_qwen/s0")
  for k in "$@"; do args+=(--run "${k#*:}=$R/$t/runs/${k%%:*}/s0"); done
  "$PY" "$V" --task "$t" --rows 4 --title "$title" --out "$OUT/${t%-v1}.mp4" "${args[@]}"
}

video PokeCube-v1 "PokeCube (training task)" \
  "zs_elephant_yes:Elephant-1 zs yes/no" "ft_joey_margin:Joey-1 ft margin"
video StackCube-v1 "StackCube (training task)" \
  "zs_elephant_yes:Elephant-1 zs yes/no" "ft_joey_margin:Joey-1 ft margin"
video PickCube-v1 "PickCube (new task)" \
  "ft_elephant_yes:Elephant-1 ft yes/no" "ft_joey_margin:Joey-1 ft margin" "zs_joey_yes:Joey-1 zs yes/no"
video TwoRobotStackCube-v1 "TwoRobotStackCube (new task)" \
  "zs_elephant_yes:Elephant-1 zs yes/no" "zs_joey_yes:Joey-1 zs yes/no"
video PlaceSphere-v1 "PlaceSphere (new task)" \
  "ft_elephant_margin:Elephant-1 ft margin" "ft_joey_yes:Joey-1 ft yes/no"
echo "done $(date)"
