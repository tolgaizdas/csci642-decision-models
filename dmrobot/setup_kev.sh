#!/bin/bash
# Kev decision model runtime in its own venv (torch 2.8, transformers 5, fla kernels)
set -e
pip install -q uv
[ -d /content/kev ] || git clone -q --depth 1 https://github.com/jaredpalmer/kev /content/kev
cd /content/kev
UV_PROJECT_ENVIRONMENT=/content/kv uv sync -q --extra serve --python 3.13
VIRTUAL_ENV=/content/kv uv pip install -q "flash-linear-attention==0.5.2" "triton>=3.7.1"
VIRTUAL_ENV=/content/kv uv pip install -q --no-deps "https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.7.0/causal_conv1d-1.7.0%2Bcu12torch2.8cxx11abiTRUE-cp313-cp313-linux_x86_64.whl"
/content/kv/bin/python -c "import torch, transformers, kev, fla; print('kev env ok', torch.__version__, transformers.__version__, torch.cuda.is_available())"
