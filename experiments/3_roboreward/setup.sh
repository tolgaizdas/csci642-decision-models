#!/usr/bin/env bash
# One-time setup for the RoboRewardBench experiment: decision-model env, benchmark test split, model weights.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"

bash "$EXP_ROOT/common/setup_dm_env.sh"
"$PY_DM" -c "
from huggingface_hub import snapshot_download as s
print('benchmark', s('teetone/RoboReward', repo_type='dataset', allow_patterns=['test/*'], local_dir='$(dirname "$RR_DATA")'))
for m in ['$ELEPHANT', '$RR_MODEL']: print('downloaded', s(m))
"
echo "videos: $(wc -l < "$RR_DATA/metadata.jsonl") in $RR_DATA"
