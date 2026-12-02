#!/usr/bin/env bash
# Starts the multi-LoRA service on 127.0.0.1:8000 (Kaggle 2x T4). Dependency versions pinned; on the Kaggle image
# with soup-cli installed these are already present and pip only checks them.
set -e
cd "$(dirname "$0")"
pip install -q 'soup-cli[train]==0.78.0' 'torch==2.11.0' 'transformers==5.20.2' 'peft==0.21.2' 'accelerate==1.15.0' \
    'safetensors==0.8.0' 'tokenizers==0.23.3' 'numpy==2.1.3' 2>&1 | tail -1 || true
pip uninstall -y -q torchao 2>/dev/null || true
python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-0.6B')"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
exec python server.py --port 8000 --model Qwen/Qwen3-0.6B
