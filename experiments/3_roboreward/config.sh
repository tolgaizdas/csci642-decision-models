# Settings for the RoboRewardBench experiment. Sourced by every script in this folder; override by exporting first.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../common/paths.sh"
P3="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="$P3/src"

RR_DATA="${RR_DATA:-$WORK/data/roboreward/test}"   # RoboRewardBench test split (videos + metadata.jsonl), CC-BY-4.0
FRAMES="${FRAMES:-$WORK/roboreward/frames}"        # extracted frame grids (large)
LOGS="${LOGS:-$WORK/roboreward/logs}"
RESULTS="${RESULTS:-$P3/results}"                  # per-video scores + summary (small, kept in git)
RR_MODEL="${RR_MODEL:-teetone/RoboReward-8B}"
