#!/usr/bin/env bash
# H3-Image 服务入口（compose 前台托管：日志走 docker compose logs，重启 = docker compose restart）
set -euo pipefail

MODEL="${MODEL_ROOT:-/data1/models}/MiniMax-H3-Image"
export ASCEND_RT_VISIBLE_DEVICES="${H3IMAGE_ASCEND_DEVICES:-0}"
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

if [[ ! -d "${MODEL}" ]]; then
    echo "Model weights not found: ${MODEL}（检查 .env 的 MODEL_ROOT）" >&2
    exit 2
fi

exec vllm serve "${MODEL}" --omni \
  --host 0.0.0.0 \
  --port "${H3IMAGE_PORT:-18089}" \
  --served-model-name "${H3IMAGE_MODEL_NAME:-MiniMaxAI/MiniMax-H3-Image}" \
  --enforce-eager \
  --num-gpus "${H3IMAGE_NUM_GPUS:-1}" \
  --diffusion-offload-config '{"mode":"layer","components":["dit","text_encoder"]}'
