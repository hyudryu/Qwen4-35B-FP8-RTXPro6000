#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PATCH_DIR="${SCRIPT_DIR}/patch"
HF_HOME_HOST="${HF_HOME_HOST:-$HOME/.cache/huggingface}"
JIT_CACHE_HOST="${JIT_CACHE_HOST:-$HOME/.cache/vllm-qwen4-jit}"
GPU_IDS="${GPU_IDS:-0,1}"
PORT="${PORT:-8000}"
CONTAINER_NAME="${CONTAINER_NAME:-qwen4-35b-a3b-fp8-vllm-v2-tp2}"
MODEL="${MODEL:-Qwen/Qwen4-35B-A3B-FP8}"
REVISION="${REVISION:-7e689cc8aa1658cac9c3186dacd502852f312385}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-qwen4-35b}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.95}"
SO_HOST="${JIT_CACHE_HOST}/libqwen4_ar_hc.so"

mkdir -p "${JIT_CACHE_HOST}/flashinfer" "${JIT_CACHE_HOST}/triton" "${JIT_CACHE_HOST}/vllm"

if [ ! -f "$SO_HOST" ] || [ "${PATCH_DIR}/qwen4_ar_hc_combine_norm.cu" -nt "$SO_HOST" ]; then
  echo "Building SM120 fused TP2 AR+HC kernel -> $SO_HOST"
  docker run --rm --entrypoint /usr/local/cuda/bin/nvcc \
    -v "${PATCH_DIR}:/src:ro" \
    -v "${JIT_CACHE_HOST}:/out" \
    vllm/vllm-openai:qwen4 \
    --shared -Xcompiler -fPIC -O3 -gencode=arch=compute_120a,code=sm_120a \
    /src/qwen4_ar_hc_combine_norm.cu -o /out/libqwen4_ar_hc.so
fi

exec docker run --rm \
  --name "$CONTAINER_NAME" \
  --gpus "\"device=${GPU_IDS}\"" \
  --ipc=host \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  -p "${PORT}:8000" \
  -v "${HF_HOME_HOST}:/root/.cache/huggingface" \
  -v "${JIT_CACHE_HOST}/flashinfer:/root/.cache/flashinfer" \
  -v "${JIT_CACHE_HOST}/triton:/root/.triton" \
  -v "${JIT_CACHE_HOST}/vllm:/root/.cache/vllm" \
  -v "${SO_HOST}:/opt/qwen4_v2/libqwen4_ar_hc.so:ro" \
  -v "${PATCH_DIR}/hyperconnection.py:/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/hyperconnection.py:ro" \
  -v "${PATCH_DIR}/low_latency_gemm.py:/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/low_latency_gemm.py:ro" \
  -v "${PATCH_DIR}/deep_gemm_moe.py:/usr/local/lib/python3.14/dist-packages/vllm/model_executor/layers/fused_moe/experts/deep_gemm_moe.py:ro" \
  -v "${PATCH_DIR}/model.py:/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/model.py:ro" \
  -v "${PATCH_DIR}/ar_hc_combine_norm.py:/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ar_hc_combine_norm.py:ro" \
  -e CUDA_DEVICE_ORDER=PCI_BUS_ID \
  -e HF_HOME=/root/.cache/huggingface \
  -e VLLM_USE_RUST_FRONTEND=1 \
  -e VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1 \
  -e VLLM_QWEN4_AR_HC=1 \
  vllm/vllm-openai:qwen4 \
  "$MODEL" \
    --host 0.0.0.0 \
    --port 8000 \
    --served-model-name "$SERVED_MODEL_NAME" \
    --revision "$REVISION" \
    --trust-remote-code \
    --tensor-parallel-size 2 \
    --pipeline-parallel-size 1 \
    --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
    --max-model-len auto \
    --moe-backend humming \
    --enable-prefix-caching \
    --enable-prompt-tokens-details \
    --kv-cache-dtype nvfp4 \
    --mamba-ssm-cache-dtype bfloat16 \
    --attention-config.indexer_kv_dtype fp8 \
    --enable-auto-tool-choice \
    --tool-call-parser qwen4 \
    --reasoning-parser qwen4 \
    --speculative-config '{"method":"mtp","num_speculative_tokens":2,"index_share_for_mtp_iteration":true,"draft_lm_head_quantization":"nvfp4"}'
