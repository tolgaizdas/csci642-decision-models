#!/bin/bash
# vLLM runtime in its own venv
set -e
pip install -q uv
[ -d /content/vv ] || uv venv -q /content/vv --python 3.12
VIRTUAL_ENV=/content/vv uv pip install -q vllm numpy
/content/vv/bin/python -c "import vllm, torch; print('vllm env ok', vllm.__version__, torch.__version__)"
