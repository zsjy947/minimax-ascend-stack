#!/usr/bin/env bash
# 最新官方 ComfyUI + ComfyUI-vLLM-Omni 入口（compose 前台托管）
set -euo pipefail

COMFY_HOME="/workspace/ComfyUI"
NODE_DIR="${COMFY_HOME}/custom_nodes/ComfyUI-vLLM-Omni"
BUILTIN_NODE="/vllm-workspace/vllm-omni/apps/ComfyUI-vLLM-Omni"
PYTHON_BIN="$(ls /usr/local/python3.12.13/bin/python3 2>/dev/null || which python3)"

# 1. 首次启动拉取最新官方 ComfyUI（不锁版本、不打核心补丁）
if [[ ! -f "${COMFY_HOME}/main.py" ]]; then
    echo "[comfyui] Cloning latest ComfyUI into ${COMFY_HOME}..."
    # 若旧运行时目录已存在（如空的 input/output/user），先克隆到临时目录再合并
    TMP_CLONE="/workspace/.comfyui_clone_tmp"
    rm -rf "${TMP_CLONE}"
    git clone --depth 1 "${COMFY_REPO_URL:-https://github.com/Comfy-Org/ComfyUI.git}" "${TMP_CLONE}"
    mkdir -p "${COMFY_HOME}"
    cp -an "${TMP_CLONE}/." "${COMFY_HOME}/"
    rm -rf "${TMP_CLONE}"
fi

# 2. 安装 ComfyUI-vLLM-Omni 节点（优先直接复用镜像内置源码，零外网依赖）
if [[ ! -d "${NODE_DIR}" ]]; then
    mkdir -p "${COMFY_HOME}/custom_nodes"
    if [[ -d "${BUILTIN_NODE}" ]]; then
        echo "[comfyui] Copying ComfyUI-vLLM-Omni from image (${BUILTIN_NODE})..."
        cp -a "${BUILTIN_NODE}" "${NODE_DIR}"
    else
        echo "[comfyui] Built-in node not found; sparse-cloning ComfyUI-vLLM-Omni from git..."
        TMP_VLLM="/workspace/.vllm_omni_node_tmp"
        rm -rf "${TMP_VLLM}"
        git clone --depth 1 --filter=blob:none --sparse \
            "${COMFY_VLLM_OMNI_REPO_URL:-https://github.com/vllm-project/vllm-omni.git}" "${TMP_VLLM}"
        git -C "${TMP_VLLM}" sparse-checkout set apps/ComfyUI-vLLM-Omni
        cp -a "${TMP_VLLM}/apps/ComfyUI-vLLM-Omni" "${NODE_DIR}"
        rm -rf "${TMP_VLLM}"
    fi
fi

# 3. 安装 ComfyUI 依赖（已装时 pip 秒过；支持 .env 配置 PIP_INDEX_URL 加速）
PIP_ARGS=(-r "${COMFY_HOME}/requirements.txt")
if [[ -n "${PIP_INDEX_URL:-}" ]]; then
    PIP_ARGS=(-i "${PIP_INDEX_URL}" "${PIP_ARGS[@]}")
fi
"${PYTHON_BIN}" -m pip install "${PIP_ARGS[@]}"

# 4. 前台启动 ComfyUI（默认 --cpu 零 NPU 显存占用，纯调 vLLM-Omni 后端）
DEVICE_ARGS=()
if [[ "${COMFY_DEVICE_MODE:-cpu}" == "cpu" ]]; then
    DEVICE_ARGS+=(--cpu)
fi

cd "${COMFY_HOME}"
exec "${PYTHON_BIN}" main.py \
  --listen 0.0.0.0 \
  --port "${COMFYUI_PORT:-8189}" \
  --disable-auto-launch \
  "${DEVICE_ARGS[@]}"
