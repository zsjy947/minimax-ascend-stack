#!/usr/bin/env bash
# MiniMax-H3 vLLM-Omni 后端入口（compose 前台托管：日志走 docker compose logs）
set -euo pipefail

MODEL="${MODEL_ROOT:-/data1/models}/${H3_VLLM_MODEL_SUBDIR:-MiniMax/MiniMax-H3}"

if [[ "${H3_ASCEND_RUNTIME:-}" == "true" ]]; then
    IFS=',' read -ra _DEVS <<< "${ASCEND_VISIBLE_DEVICES:-4,5,6,7}"
    NUM_GPUS="${#_DEVS[@]}"
    export ASCEND_RT_VISIBLE_DEVICES="$(seq -s, 0 $((NUM_GPUS - 1)))"
else
    NUM_GPUS="${H3_VLLM_NUM_GPUS:-4}"
    export ASCEND_RT_VISIBLE_DEVICES="${H3_VLLM_ASCEND_DEVICES:-0,1,2,3}"
fi

export VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export CANN_KNOWLEDGE_BANK_PROCESS_NUM=0
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export MINDIE_SD_FA_TYPE="${MINDIE_SD_FA_TYPE:-ascend_laser_attention}"
# 15s 长视频（尤其视频参考或高步数）在 DLO 下单次执行可能超过默认 600s，调高 DLO 集体通信超时避免误杀 worker
export VLLM_OMNI_DLO_DP_WAVE_TIMEOUT="${VLLM_OMNI_DLO_DP_WAVE_TIMEOUT:-3600}"
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS="${VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS:-3600}"

if [[ ! -d "${MODEL}" ]]; then
    echo "Model weights not found: ${MODEL}（检查 .env 的 MODEL_ROOT / H3_VLLM_MODEL_SUBDIR）" >&2
    exit 2
fi

EXTRA_ARGS=()
if [[ -n "${H3_VLLM_TASK_TYPE:-}" && "${H3_VLLM_TASK_TYPE}" != "auto" && "${H3_VLLM_TASK_TYPE}" != "all" && "${H3_VLLM_TASK_TYPE}" != "both" ]]; then
    EXTRA_ARGS+=(--task-type "${H3_VLLM_TASK_TYPE}")
fi
if [[ "${H3_VLLM_ENABLE_DLO:-true}" == "true" ]]; then
    EXTRA_ARGS+=(--enable-distributed-layerwise-offload)
fi

exec vllm serve "${MODEL}" \
  --trust-remote-code \
  --host 0.0.0.0 \
  --port "${H3_VLLM_PORT:-8190}" \
  --omni \
  --num-gpus "${NUM_GPUS}" \
  --usp "${NUM_GPUS}" \
  --ring 1 \
  --text-encoder-tp-size "${NUM_GPUS}" \
  --vae-parallel-mode tile \
  --vae-use-tiling \
  --vae-patch-parallel-size "${NUM_GPUS}" \
  --diffusion-attention-backend FLASH_ATTN \
  --load-format mmap \
  "${EXTRA_ARGS[@]}"
