#!/usr/bin/env bash
# 最新官方 ComfyUI + ComfyUI-vLLM-Omni 入口（compose 前台托管）
# 虚拟环境持久化在 /workspace/.comfyui-venv（宿主机目录），重建容器无需重复安装依赖。
set -euo pipefail

COMFY_HOME="/workspace/ComfyUI"
VENV_DIR="/workspace/.comfyui-venv"
REQ_STAMP="${VENV_DIR}/.reqs.sha256"
NODE_DIR="${COMFY_HOME}/custom_nodes/ComfyUI-vLLM-Omni"
BUILTIN_NODE="/vllm-workspace/vllm-omni/apps/ComfyUI-vLLM-Omni"
BASE_PYTHON="$(ls /usr/local/python3.12.13/bin/python3 2>/dev/null || which python3)"

# 1. 首次启动拉取最新官方 ComfyUI（不锁版本、不打核心补丁）
if [[ ! -f "${COMFY_HOME}/main.py" ]]; then
    echo "[comfyui] Cloning latest ComfyUI into ${COMFY_HOME}..."
    TMP_CLONE="/workspace/.comfyui_clone_tmp"
    rm -rf "${TMP_CLONE}"
    git -c http.version=HTTP/1.1 clone --depth 1 "${COMFY_REPO_URL:-https://github.com/Comfy-Org/ComfyUI.git}" "${TMP_CLONE}"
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
        git -c http.version=HTTP/1.1 clone --depth 1 --filter=blob:none --sparse \
            "${COMFY_VLLM_OMNI_REPO_URL:-https://github.com/vllm-project/vllm-omni.git}" "${TMP_VLLM}"
        git -C "${TMP_VLLM}" sparse-checkout set apps/ComfyUI-vLLM-Omni
        cp -a "${TMP_VLLM}/apps/ComfyUI-vLLM-Omni" "${NODE_DIR}"
        rm -rf "${TMP_VLLM}"
    fi
fi

# 3. 持久化虚拟环境（/workspace/.comfyui-venv，继承镜像内 PyTorch 等大包）
if [[ ! -x "${VENV_DIR}/bin/python3" ]]; then
    echo "[comfyui] Creating persistent venv at ${VENV_DIR}..."
    "${BASE_PYTHON}" -m venv --system-site-packages "${VENV_DIR}"
fi
PYTHON_BIN="${VENV_DIR}/bin/python3"

# 4. 仅在 requirements.txt 变化时安装依赖（平时重启或 down/up 零耗时跳过）
CUR_HASH="$(sha256sum "${COMFY_HOME}/requirements.txt" | awk '{print $1}')"
OLD_HASH="$(cat "${REQ_STAMP}" 2>/dev/null || true)"
if [[ "${CUR_HASH}" != "${OLD_HASH}" ]]; then
    echo "[comfyui] Installing ComfyUI requirements into ${VENV_DIR}..."
    PIP_ARGS=(-r "${COMFY_HOME}/requirements.txt")
    if [[ -n "${PIP_INDEX_URL:-}" ]]; then
        PIP_ARGS=(-i "${PIP_INDEX_URL}" --extra-index-url https://pypi.org/simple "${PIP_ARGS[@]}")
    fi
    "${PYTHON_BIN}" -m pip install "${PIP_ARGS[@]}"
    echo "${CUR_HASH}" > "${REQ_STAMP}"
else
    echo "[comfyui] Persistent venv dependencies up to date; skipping pip install."
fi

# 5. 通过 extra_model_paths.yaml 挂载独立的 ComfyUI 模型目录（零软链，与 vLLM-Omni 权重完全隔离）
MODEL_ROOT="${MODEL_ROOT:-/data1/models}"
COMFY_MODEL_DIR="${COMFY_MODEL_DIR:-${MODEL_ROOT}/ComfyUI/models}"
EXTRA_PATHS_FILE="/tmp/comfyui_extra_model_paths.yaml"
EXTRA_PATHS_ARGS=()
if [[ -d "${COMFY_MODEL_DIR}" ]]; then
    cat > "${EXTRA_PATHS_FILE}" <<EOF
comfyui_external:
    base_path: ${COMFY_MODEL_DIR}
    is_default: true
    audio: audio
    audio_encoders: audio_encoders
    checkpoints: checkpoints
    clap: clap
    clip: clip
    clip_vision: clip_vision
    configs: configs
    controlnet: controlnet
    diffusion_models: |
        diffusion_models
        unet
    embeddings: embeddings
    foley: foley
    latent_upscale_models: latent_upscale_models
    loras: loras
    style_models: style_models
    text_encoders: text_encoders
    TTS: TTS
    upscale_models: upscale_models
    vae: vae
    voices: voices
EOF
    EXTRA_PATHS_ARGS+=(--extra-model-paths-config "${EXTRA_PATHS_FILE}")
fi

# 6. 前台启动 ComfyUI（cpu=零 NPU 显存纯调 vLLM-Omni；npu=单卡 910B 原生推理+整活）
DEVICE_ARGS=()
ENTRY_SCRIPT="main.py"
if [[ "${COMFY_DEVICE_MODE:-cpu}" == "cpu" ]]; then
    export TORCH_DEVICE_BACKEND_AUTOLOAD=0
    DEVICE_ARGS+=(--cpu)
else
    export ASCEND_RT_VISIBLE_DEVICES="${COMFY_ASCEND_RT_VISIBLE_DEVICES:-0}"
    # 单卡 ComfyUI 多模型高频切换时，expandable_segments VMM 映射易与第三方节点/comfy-aimdo 冲突
    # 诱发 GatherV2 0x31 / 507057；改为静态段限幅（可通过 COMFY_NPU_ALLOC_CONF 覆盖）
    export PYTORCH_NPU_ALLOC_CONF="${COMFY_NPU_ALLOC_CONF:-max_split_size_mb:256}"
    export CANN_KNOWLEDGE_BANK_PROCESS_NUM=0
    ENTRY_SCRIPT="/workspace/comfyui-service/launch_npu.py"
fi

cd "${COMFY_HOME}"
exec "${PYTHON_BIN}" "${ENTRY_SCRIPT}" \
  --listen 0.0.0.0 \
  --port "${COMFYUI_PORT:-8189}" \
  --disable-auto-launch \
  "${EXTRA_PATHS_ARGS[@]}" \
  "${DEVICE_ARGS[@]}"
