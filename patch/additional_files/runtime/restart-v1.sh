#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export COMFYUI_RUNTIME_ROOT="${COMFYUI_RUNTIME_ROOT:-${SCRIPT_DIR}}"
export COMFY_HOME="${COMFY_HOME:-$(cd "${SCRIPT_DIR}/../ComfyUI" 2>/dev/null && pwd || true)}"
export PYTHON_BIN="${PYTHON_BIN:-python3}"
export NPU_DEVICES="${NPU_DEVICES:-0,1,2,3}"
export COMFYUI_PORT="${COMFYUI_PORT:-8189}"
export COMFYUI_INSTANCE="${COMFYUI_INSTANCE:-comfyui-4npu-${COMFYUI_PORT}}"

START_SCRIPT="${COMFYUI_RUNTIME_ROOT}/start_comfyui-4npu.sh"
STOP_SCRIPT="${COMFYUI_RUNTIME_ROOT}/stop_comfyui-4npu.sh"
PID_FILE="${COMFYUI_RUNTIME_ROOT}/${COMFYUI_INSTANCE}.pid"

if [[ ! -x "${START_SCRIPT}" || ! -x "${STOP_SCRIPT}" ]]; then
    echo "Missing start/stop scripts for port ${COMFYUI_PORT} under ${COMFYUI_RUNTIME_ROOT}" >&2
    exit 2
fi

if [[ -s "${PID_FILE}" ]]; then
    pid="$(cat "${PID_FILE}")"
    if kill -0 "${pid}" 2>/dev/null; then
        bash "${STOP_SCRIPT}"
    else
        rm -f "${PID_FILE}"
    fi
fi

port_ready=0
for _ in {1..30}; do
    if "${PYTHON_BIN}" - "${COMFYUI_PORT}" <<'PY'
import socket
import sys

sock = socket.socket()
try:
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        sock.bind(("0.0.0.0", int(sys.argv[1])))
    except OSError:
        raise SystemExit(1)
finally:
    sock.close()
PY
    then
        port_ready=1
        break
    fi
    sleep 1
done

if [[ "${port_ready}" -ne 1 ]]; then
    echo "Port ${COMFYUI_PORT} is still occupied after stopping ComfyUI" >&2
    exit 1
fi

setsid bash "${START_SCRIPT}" </dev/null >/dev/null 2>&1 &

for _ in {1..90}; do
    if curl --noproxy '*' --silent --fail --max-time 2 \
        "http://127.0.0.1:${COMFYUI_PORT}/system_stats" >/dev/null; then
        echo "ComfyUI is ready on NPU ${NPU_DEVICES}, port ${COMFYUI_PORT}"
        exit 0
    fi
    if [[ -s "${PID_FILE}" ]]; then
        pid="$(cat "${PID_FILE}")"
        if ! kill -0 "${pid}" 2>/dev/null; then
            echo "ComfyUI exited during startup; inspect ${COMFYUI_RUNTIME_ROOT}/${COMFYUI_INSTANCE}.log" >&2
            exit 1
        fi
    fi
    sleep 1
done

echo "ComfyUI did not become ready within 90 seconds" >&2
exit 1
