#!/usr/bin/env bash
set -euo pipefail

PACKAGE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"

is_comfyui_root() {
    [[ -n "${1:-}" && -f "${1}/main.py" && -d "${1}/comfy" ]]
}

if is_comfyui_root "${COMFY_HOME:-}"; then
    COMFYUI_ROOT="$(cd "${COMFY_HOME}" && pwd)"
elif is_comfyui_root "$(pwd)"; then
    COMFYUI_ROOT="$(pwd)"
else
    echo "无法定位 ComfyUI 根目录，请设置 COMFY_HOME。" >&2
    exit 2
fi

"${PYTHON_BIN}" - <<'PY'
import importlib.metadata as metadata
import sys

expected = {
    "torch": "2.10.0+cpu",
    "torch-npu": "2.10.0.post2",
    "comfy-kitchen": "0.2.30",
}
errors = []
for package, wanted in expected.items():
    try:
        actual = metadata.version(package)
    except metadata.PackageNotFoundError:
        errors.append(f"缺少 {package}，要求版本 {wanted}")
        continue
    if actual != wanted:
        errors.append(f"{package} 版本为 {actual}，已验证版本为 {wanted}")
if errors:
    print("\n".join(errors), file=sys.stderr)
    raise SystemExit(2)
PY

ADDITIONAL_DIR="${PACKAGE_DIR}/additional_files"
if [[ ! -d "${ADDITIONAL_DIR}" ]]; then
    echo "缺少展开归档目录：${ADDITIONAL_DIR}" >&2
    exit 2
fi

mkdir -p \
    "${COMFYUI_ROOT}/custom_nodes" \
    "${COMFYUI_ROOT}/user/default/workflows/minimax-h3"

cp -a "${ADDITIONAL_DIR}/custom_nodes/ComfyUI-MiniMax-H3-Turbo" \
    "${COMFYUI_ROOT}/custom_nodes/"
cp -a "${ADDITIONAL_DIR}/workflows/minimax-h3/." \
    "${COMFYUI_ROOT}/user/default/workflows/minimax-h3/"

if [[ ! -e "${COMFYUI_ROOT}/extra_model_paths.yaml" ]]; then
    cp "${ADDITIONAL_DIR}/extra_model_paths.yaml" \
        "${COMFYUI_ROOT}/extra_model_paths.yaml"
else
    echo "保留已有 ${COMFYUI_ROOT}/extra_model_paths.yaml；请手工合并 minimax_h3_official 配置块。"
fi

RUNTIME_ROOT="${COMFYUI_RUNTIME_ROOT:-$(dirname "${COMFYUI_ROOT}")/runtime}"
mkdir -p "${RUNTIME_ROOT}"
cp -a "${ADDITIONAL_DIR}/runtime/." "${RUNTIME_ROOT}/"
chmod +x "${RUNTIME_ROOT}"/*.sh

echo "MiniMax-H3 附加文件安装完成。"
echo "下一步：git -C \"${COMFYUI_ROOT}\" apply --check \"${PACKAGE_DIR}/comfy-ui-changes.patch\""
echo "然后：git -C \"${COMFYUI_ROOT}\" apply \"${PACKAGE_DIR}/comfy-ui-changes.patch\""
