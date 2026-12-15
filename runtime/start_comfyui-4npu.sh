#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COMFYUI_ROOT="${COMFY_HOME:-$(cd "${SCRIPT_DIR}/../ComfyUI" 2>/dev/null && pwd || true)}"
RUNTIME_ROOT="${COMFYUI_RUNTIME_ROOT:-${SCRIPT_DIR}}"
PYTHON_BIN="${PYTHON_BIN:-/usr/local/python3.12.13/bin/python3.12}"
COMFYUI_PORT="${COMFYUI_PORT:-8189}"
NPU_DEVICES="${NPU_DEVICES:-0,1,2,3}"
INSTANCE="${COMFYUI_INSTANCE:-comfyui-4npu-${COMFYUI_PORT}}"
PID_FILE="${RUNTIME_ROOT}/${INSTANCE}.pid"
LOG_FILE="${RUNTIME_ROOT}/${INSTANCE}.log"
ASCEND_HOME_PATH="${ASCEND_HOME_PATH:-/usr/local/Ascend/cann-9.0.1}"

if [[ -z "${COMFYUI_ROOT}" || ! -f "${COMFYUI_ROOT}/main.py" ]]; then
    echo "COMFY_HOME is not a valid ComfyUI root: ${COMFYUI_ROOT}" >&2
    exit 2
fi
if [[ -s "${PID_FILE}" ]]; then
    old_pid="$(cat "${PID_FILE}")"
    if kill -0 "${old_pid}" 2>/dev/null; then
        echo "ComfyUI is already running as PID ${old_pid}" >&2
        exit 1
    fi
    rm -f "${PID_FILE}"
fi
if [[ ! -f "${ASCEND_HOME_PATH}/set_env.sh" ]]; then
    echo "CANN set_env.sh is missing: ${ASCEND_HOME_PATH}/set_env.sh" >&2
    exit 2
fi

mkdir -p "${RUNTIME_ROOT}"
set +u
source "${ASCEND_HOME_PATH}/set_env.sh"
set -u

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
export ASCEND_RT_VISIBLE_DEVICES="${NPU_DEVICES}"
export HCCL_OP_EXPANSION_MODE="${HCCL_OP_EXPANSION_MODE:-AIV}"
# Prefer HCCL, but fall back to peer copies when a shared host already owns the
# per-device HCCL listen port. Setting this explicitly to "hccl" keeps strict mode.
export COMFYUI_MULTI_DEVICE_BACKEND="${COMFYUI_MULTI_DEVICE_BACKEND:-auto}"
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_DISABLE_TELEMETRY=1

echo "$$" > "${PID_FILE}"
cd "${COMFYUI_ROOT}"
exec "${PYTHON_BIN}" main.py \
    --listen 0.0.0.0 \
    --port "${COMFYUI_PORT}" \
    --disable-auto-launch \
    --cache-classic \
    >> "${LOG_FILE}" 2>&1
