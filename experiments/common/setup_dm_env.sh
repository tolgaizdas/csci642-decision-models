#!/usr/bin/env bash
# Builds the decision-model environment used by all three experiments ($PY_DM):
#   OneJev at the commit Elephant-1 was released for + Elephant-1's serve.patch, torch 2.8 (CUDA 12.8),
#   transformers 5.17, and the linear-attention kernels Elephant-1 (a Qwen3.5-9B base) needs.
# Needs: Linux x86_64, an NVIDIA GPU with a CUDA 12.x driver, git, curl, and uv (pip install uv).
# Safe to re-run: finished steps are skipped or are no-ops.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/paths.sh"
mkdir -p "$WORK" "$VENVS"

if [ ! -d "$ONEJEV_DIR/.git" ]; then
  git clone -q https://github.com/OmniJev/OneJev.git "$ONEJEV_DIR"
  git -C "$ONEJEV_DIR" checkout -q "$ONEJEV_COMMIT"
  curl -fsSL -o "$WORK/elephant_serve.patch" https://huggingface.co/baselabs/elephant-1/resolve/main/serve.patch
  git -C "$ONEJEV_DIR" apply "$WORK/elephant_serve.patch"
  echo "OneJev @ ${ONEJEV_COMMIT:0:7} + Elephant-1 serve.patch ready"
fi

[ -x "$PY_DM" ] || uv venv -q --python 3.13 "$VENVS/dm"
export UV_HTTP_TIMEOUT=120
# Same install order as the original runs: torch first, then the kernels pinned on top of it.
uv pip install -q --python "$PY_DM" "torch==2.8.0" "torchvision==0.23.0" --index-url https://download.pytorch.org/whl/cu128
uv pip install -q --python "$PY_DM" "flash-linear-attention==0.5.2"
uv pip install -q --python "$PY_DM" "triton==3.7.1"
uv pip install -q --python "$PY_DM" --no-deps \
  "https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.7.0/causal_conv1d-1.7.0%2Bcu12torch2.8cxx11abiTRUE-cp313-cp313-linux_x86_64.whl"
uv pip install -q --python "$PY_DM" --no-deps -e "$ONEJEV_DIR"
uv pip install -q --python "$PY_DM" "transformers==5.17.0" accelerate safetensors peft pyyaml pyarrow jinja2 \
  "pydantic>=2" fastapi uvicorn huggingface_hub numpy pillow av

"$PY_DM" -c "
import torch, transformers, qev
from qev.mm_engine import MMDecisionEngine
print('dm env ok: torch', torch.__version__, '| cuda', torch.cuda.is_available(), '| transformers', transformers.__version__)
"
