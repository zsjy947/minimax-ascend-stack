#!/usr/bin/env bash
# H3-Image 服务入口（compose 前台托管：日志走 docker compose logs，重启 = docker compose restart）
set -euo pipefail

MODEL="${MODEL_ROOT:-/data1/models}/MiniMax-H3-Image"
NUM_GPUS="${H3IMAGE_NUM_GPUS:-1}"
export ASCEND_RT_VISIBLE_DEVICES="${H3IMAGE_ASCEND_DEVICES:-0}"
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

if [[ ! -d "${MODEL}" ]]; then
    echo "Model weights not found: ${MODEL}（检查 .env 的 MODEL_ROOT）" >&2
    exit 2
fi

# 服务拓扑随卡数分支（部署文档 1.3 单卡 / 1.4 双卡实测配置，写死在此、不设 env 开关）：
# 单卡：DiT + 文本编码器装不进 64GB HBM，两者都分层卸载到主机内存；
# 双卡：DiT 常驻 TP2（每卡 ~31 GiB），只卸载 text_encoder。不带 TP 参数时 --num-gpus 2
# 会被引擎解释成两份数据并行完整流水（DP0/DP1），DiT 卸载计划在第二个副本解析失败
# （No text encoder modules found），服务起不来。
if [[ "${NUM_GPUS}" -ge 2 ]]; then
    TOPOLOGY_ARGS=(--tensor-parallel-size "${NUM_GPUS}" --text-encoder-tp-size "${NUM_GPUS}")
    OFFLOAD_CONFIG='{"mode":"layer","components":["text_encoder"]}'
else
    TOPOLOGY_ARGS=()
    OFFLOAD_CONFIG='{"mode":"layer","components":["dit","text_encoder"]}'
fi

exec vllm serve "${MODEL}" --omni \
  --host 0.0.0.0 \
  --port "${H3IMAGE_PORT:-18089}" \
  --served-model-name "${H3IMAGE_MODEL_NAME:-MiniMaxAI/MiniMax-H3-Image}" \
  --enforce-eager \
  --num-gpus "${NUM_GPUS}" \
  "${TOPOLOGY_ARGS[@]}" \
  --diffusion-offload-config "${OFFLOAD_CONFIG}"
