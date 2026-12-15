# H3 服务镜像：在官方 vLLM-Omni NPU 基础镜像上预烘焙 Python 依赖。
# 容器层重建后无需重新 pip install（up.sh 内的安装保留为幂等兜底）。
FROM quay.io/ascend/vllm-omni:v0.32.0

COPY ComfyUI/requirements.txt /tmp/h3-requirements.txt
RUN PYTHON_BIN=$(ls /usr/local/python3.12.13/bin/python3 2>/dev/null || which python3) && \
    "$PYTHON_BIN" -m pip install -r /tmp/h3-requirements.txt && \
    rm -f /tmp/h3-requirements.txt
