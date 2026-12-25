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

# 注意力后端：默认无损 FLASH_ATTN（配合 Laser Attention）；开启 RainFusion 时切换块稀疏注意力
if [[ "${H3_VLLM_RAINFUSION:-false}" == "true" ]]; then
    RAINFUSION_JSON="${H3_VLLM_ATTENTION_CONFIG:-{\"default\":{\"backend\":\"RAINFUSION_ATTN\",\"block_sparse\":{\"sparsity\":${H3_VLLM_RAINFUSION_SPARSITY:-0.8},\"start_step\":${H3_VLLM_RAINFUSION_START_STEP:-5}}}}}"
    EXTRA_ARGS+=(--diffusion-attention-config "${RAINFUSION_JSON}")
else
    EXTRA_ARGS+=(--diffusion-attention-backend FLASH_ATTN)
fi

# 在线 INT8 量化（与 DLO + AllGather 兼容；Ref2VA/T2VA 实测提速，开启后注意复核画质）
if [[ "${H3_VLLM_QUANT_INT8:-false}" == "true" ]]; then
    EXTRA_ARGS+=(--diffusion-quantization-config '{"transformer":{"method":"int8"}}')
fi

# Cache-DiT + TaylorSeer 步间缓存加速（默认按 20 步收敛参数配置，可用 H3_VLLM_CACHE_CONFIG 覆盖）
if [[ "${H3_VLLM_CACHE_DIT:-false}" == "true" ]]; then
    CACHE_JSON="${H3_VLLM_CACHE_CONFIG:-{\"Fn_compute_blocks\":2,\"Bn_compute_blocks\":1,\"max_warmup_steps\":3,\"residual_diff_threshold\":0.35,\"max_continuous_cached_steps\":2,\"enable_taylorseer\":true,\"taylorseer_order\":2}}"
    EXTRA_ARGS+=(--cache-backend cache_dit --enable-cache-dit-summary --cache-config "${CACHE_JSON}")
fi

# 分阶段耗时统计（打印 DiT/Ref/VAE 各阶段耗时，便于加速对比）
if [[ "${H3_VLLM_PROFILER:-false}" == "true" ]]; then
    EXTRA_ARGS+=(--enable-diffusion-pipeline-profiler)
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
  --load-format mmap \
  "${EXTRA_ARGS[@]}"
