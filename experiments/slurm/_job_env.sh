# Sourced at the top of every job in this folder. Jobs are submitted by submit_all.sh with --chdir=experiments/.
# Resolve this before any module setup can change the working directory. SLURM_SUBMIT_DIR is the caller's
# directory and need not equal sbatch's --chdir (the PPO launchers can be called from the repository root).
job_exp_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
set +u                          # Lmod's shell functions are not nounset-safe
module purge
module load gcc/13.3.0          # C compiler for triton's JIT launchers; the Pythons themselves come from uv venvs
# No GPU in this job: render with OSMesa from CARC's mesa module (the system has no libOSMesa, and EGL needs a GPU).
# Not loaded in GPU jobs, where mesa's libEGL/libGL could shadow NVIDIA's.
if [ -z "${SLURM_JOB_GPUS:-}${CUDA_VISIBLE_DEVICES:-}" ]; then
  module load mesa/24.2.3
  export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
fi
set -u
cd "$job_exp_root" || return 1
export TMPDIR="/scratch1/$USER/tmp/$SLURM_JOB_ID"
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "job $SLURM_JOB_ID ($SLURM_JOB_NAME) on $(hostname), $(nproc) cpus, started $(date)"
command -v nvidia-smi > /dev/null && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true
