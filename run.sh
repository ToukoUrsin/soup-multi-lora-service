#!/usr/bin/env bash
# Starts the multi-LoRA service on 127.0.0.1:8000. Network is used only here, before readiness.
set -e
cd "$(dirname "$0")"
pip install -q 'soup-cli[train]==0.78.0' 2>&1 | tail -1 || true
pip uninstall -y -q torchao 2>/dev/null || true
python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-0.6B')"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
exec python server.py --port 8000 --model Qwen/Qwen3-0.6B
