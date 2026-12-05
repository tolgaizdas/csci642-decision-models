#!/usr/bin/env bash
# Mammoth-1 judge PPO on the BC-40 start policy: check the GPU, then run the skilltable3d pipeline.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/mammoth_config.sh"
for f in "$PPO_INIT/policy.pt" "$PPO_INIT/demos.npz"; do
  [ -s "$f" ] || { echo "Missing BC-40 prerequisite: $f" >&2; exit 1; }
done
# BF16 27B weights do not fit the 48 GB GPUs used for the smaller-model experiments.
"$PY_DM" - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit('Mammoth PPO needs an allocated CUDA GPU; submit with ppo/mammoth/submit_mammoth.sh')
gpu = torch.cuda.get_device_properties(0)
if gpu.total_memory < 70 * 1024**3:
    raise SystemExit(
        f'Mammoth BF16 run requires an 80 GB GPU; allocated {gpu.name} has {gpu.total_memory / 1024**3:.1f} GiB'
    )
print(f'Mammoth GPU: {gpu.name}, {gpu.total_memory / 1024**3:.1f} GiB', flush=True)
PY
bash "$PPO_DIR/run_all.sh"
