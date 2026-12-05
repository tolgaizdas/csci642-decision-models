# Sourced by the reward-model baseline jobs. Submit with slurm_rm/submit.sh (sets --chdir to dmrobot3d/).
set +u; module purge; module load gcc/13.3.0; set -u
cd "${SLURM_SUBMIT_DIR:?submit with slurm_rm/submit.sh}"
export PY="$PWD/../experiments/work/venvs/dm/bin/python"   # torch 2.8, transformers 5.17, peft, mujoco, OneJev
export PANDA_DIR="$PWD/../experiments/work/assets/panda"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_PROGRESS_BARS=1
export TMPDIR="/scratch1/$USER/tmp/$SLURM_JOB_ID"; mkdir -p "$TMPDIR"; trap 'rm -rf "$TMPDIR"' EXIT
export R="$PWD/data3d/rm_baseline"          # git-ignored: data, reward model, PPO runs
echo "job $SLURM_JOB_ID ($SLURM_JOB_NAME) on $(hostname), $(nproc) cpus, $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
