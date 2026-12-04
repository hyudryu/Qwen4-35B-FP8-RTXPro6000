#!/usr/bin/env bash
set -euo pipefail

HF_HOME_HOST="${HF_HOME_HOST:-$HOME/.cache/huggingface}"
GPU_ID="${GPU_ID:-0}"
PORT="${PORT:-8000}"
CONTAINER_NAME="${CONTAINER_NAME:-qwen4-35b-a3b-fp8-vllm-baseline}"
MODEL="${MODEL:-Qwen/Qwen4-35B-A3B-FP8}"
REVISION="${REVISION:-7e689cc8aa1658cac9c3186dacd502852f312385}"

exec docker run --rm \
  --name "$CONTAINER_NAME" \
  --gpus "device=$GPU_ID" \
  --ipc=host \
  -p "${PORT}:8000" \
  -v "${HF_HOME_HOST}:/root/.cache/huggingface" \
  -e CUDA_DEVICE_ORDER=PCI_BUS_ID \
  -e HF_HOME=/root/.cache/huggingface \
  -e VLLM_USE_RUST_FRONTEND=1 \
  vllm/vllm-openai:qwen4 \
  "$MODEL" \
    --host 0.0.0.0 \
    --port 8000 \
    --served-model-name qwen4-35b-a3b \
    --revision "$REVISION" \
    --trust-remote-code \
    --tensor-parallel-size 1 \
    --pipeline-parallel-size 1 \
    --gpu-memory-utilization 0.9 \
    --max-model-len auto \
    --enable-prefix-caching \
    --enable-prompt-tokens-details \
    --disable-flashinfer-autotune \
    --kv-cache-dtype nvfp4 \
    --attention-config.indexer_kv_dtype fp8 \
    --enable-auto-tool-choice \
    --tool-call-parser qwen4 \
    --reasoning-parser qwen4 \
    --speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}'
