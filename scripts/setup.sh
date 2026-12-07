#!/usr/bin/env bash
set -euo pipefail
uv venv --python 3.13
source .venv/bin/activate
# Install CUDA torch matching host before project deps; verify with nvidia-smi.
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
uv pip install -e .
echo 'Run: nvidia-smi && python scripts/split_dataset.py && python scripts/annotate.py --model sam3.pt'
