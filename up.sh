#!/usr/bin/env bash
set -e

export COMFY_HOME=/workspace/ComfyUI
export COMFYUI_RUNTIME_ROOT=/workspace/runtime
export PYTHON_BIN=$(ls /usr/local/python3.12.13/bin/python3 2>/dev/null || which python3)
# 逻辑卡推导：默认按 runtime 挂载卡数取 0..N-1（ASCEND_VISIBLE_DEVICES 吃宿主机物理卡号，
# 语义同 image-service/run.sh）；H3_NPU_DEVICES 显式设置时优先（多挂少用的场景）。
if [[ -n "${H3_NPU_DEVICES:-}" ]]; then
    export NPU_DEVICES="${H3_NPU_DEVICES}"
elif [[ "${H3_ASCEND_RUNTIME:-}" == "true" ]]; then
    IFS=',' read -ra _DEVS <<< "${ASCEND_VISIBLE_DEVICES:-4,5,6,7}"
    export NPU_DEVICES="$(seq -s, 0 $(( ${#_DEVS[@]} - 1 )))"
else
    export NPU_DEVICES="0,1,2,3"
fi
export COMFYUI_PORT="${H3_PORT:-8189}"
export ASCEND_HOME_PATH=/usr/local/Ascend/cann-9.1.0
export COMFYUI_MULTI_DEVICE_BACKEND=peer      # 必须
export CANN_KNOWLEDGE_BANK_PROCESS_NUM=0      # 必须
export PIP_CACHE_DIR=/workspace/.pip_cache    # 缓存放挂载卷，重建后重装快

# 容器层被删后必装；依赖已在时 pip 秒过，幂等
"${PYTHON_BIN}" -m pip install -r "${COMFY_HOME}/requirements.txt"

bash /workspace/runtime/restart-v1.sh

# 服务是 setsid 后台化的，主进程不能退，否则容器停
tail -f /dev/null
