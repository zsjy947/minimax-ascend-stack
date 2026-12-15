# H3 服务镜像：在官方 vLLM-Omni NPU 基础镜像上预烘焙 Python 依赖。
# 容器层重建后无需重新 pip install（up.sh 内的安装保留为幂等兜底）。
# 国内网络构建传 --build-arg PIP_INDEX_URL=<PyPI 镜像源> 加速（compose 经 .env 的
# PIP_INDEX_URL 透传，见 .env.template）；不传则沿用基础镜像默认 pip 配置。
FROM quay.io/ascend/vllm-omni:v0.32.0

ARG PIP_INDEX_URL=""

COPY ComfyUI/requirements.txt /tmp/h3-requirements.txt
RUN PYTHON_BIN=$(ls /usr/local/python3.12.13/bin/python3 2>/dev/null || which python3) && \
    "$PYTHON_BIN" -m pip install ${PIP_INDEX_URL:+--index-url "$PIP_INDEX_URL"} \
    -r /tmp/h3-requirements.txt && \
    rm -f /tmp/h3-requirements.txt
