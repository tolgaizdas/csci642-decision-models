#!/usr/bin/env bash
# Step 1 (CPU, ~1 min): the first K LIBERO-Object demos per task as MiniVLA training frames, for every K in K_DEMOS_LIST.
# Needs the MiniVLA environment, openvla-mini, and libero_object_no_noops (see README.md, "Setup").
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"
missing=""; for K in $K_DEMOS_LIST; do [ -s "$SFT_DATA/k$K.npz" ] || missing=1; done
[ -z "$missing" ] && { echo "exists: $SFT_DATA"; exit 0; }
run_logged "$LOGS/prepare_sft.log" mv_py "$SRC/prepare_sft.py" --repo "$MINIVLA_REPO" --data-root "$RLDS_ROOT" \
  --k $K_DEMOS_LIST --out "$SFT_DATA"
