#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNTIME_ROOT="${COMFYUI_RUNTIME_ROOT:-${SCRIPT_DIR}}"
COMFYUI_PORT="${COMFYUI_PORT:-8189}"
INSTANCE="${COMFYUI_INSTANCE:-comfyui-4npu-${COMFYUI_PORT}}"
PID_FILE="${RUNTIME_ROOT}/${INSTANCE}.pid"

if [[ ! -s "${PID_FILE}" ]]; then
    echo "ComfyUI PID file is missing"
    exit 0
fi

pid="$(cat "${PID_FILE}")"
if ! kill -0 "${pid}" 2>/dev/null; then
    echo "ComfyUI is not running (stale PID ${pid})"
    exit 0
fi

cmdline="$(tr '\0' ' ' < "/proc/${pid}/cmdline")"
if [[ "${cmdline}" != *"main.py --listen 0.0.0.0 --port ${COMFYUI_PORT}"* ]]; then
    echo "Refusing to stop unexpected process ${pid}: ${cmdline}" >&2
    exit 1
fi

kill -TERM "${pid}"
for _ in {1..30}; do
    if ! kill -0 "${pid}" 2>/dev/null; then
        rm -f "${PID_FILE}"
        echo "Stopped ComfyUI PID ${pid}"
        exit 0
    fi
    sleep 1
done

echo "ComfyUI PID ${pid} did not stop after 30 seconds" >&2
exit 1
