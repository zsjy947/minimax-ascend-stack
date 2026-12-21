# minimax-ascend-stack

MiniMax H3 系列模型在昇腾 Atlas 910B 上的部署与运行栈，包含两个独立服务：

| 服务 | 模型 | 框架 | 端口 | compose |
|---|---|---|---|---|
| H3 视频 | MiniMax-H3（视频 + 原生立体声） | ComfyUI 多卡 NPU | 8189 | `compose.h3.yml`（runtime 驱动） |
| H3 图像 | MiniMax-H3-Image（文生图 / 编辑） | vLLM-Omni | 18089 | `compose.h3-image.yml`（runtime 默认）；多机分发 `compose.h3-image-profiles.yml` |

## 基线锁定（重要）

| 组件 | 锁定版本 | 说明 |
|---|---|---|
| ComfyUI | 上游 commit `bd34f338ac505ea79e43968753968a464060e609`（v0.32.0） | **vendored 整树入库，禁止 pull / 切版本** |
| NPU 适配补丁 | `patch/comfy-ui-changes.patch` | 已应用到 vendored 树；`patch/` 保留原始交付包可追溯 |
| H3 镜像 | `quay.io/ascend/vllm-omni:v0.32.0` | CANN 9.1.0 + torch-npu 2.10.0.post4 |
| H3-Image 镜像 | `quay.io/ascend/vllm-omni:minimax-h3-image` | 内置 vLLM-Omni 0.33 |

ComfyUI 基线重建方法（如需从零复现）：

```bash
git clone https://github.com/Comfy-Org/ComfyUI.git ComfyUI
git -C ComfyUI checkout --detach bd34f338ac505ea79e43968753968a464060e609
COMFY_HOME="$(pwd)/ComfyUI" PATCH_SOURCE="$(pwd)/patch" bash patch/install_deps_minimax_h3.sh
cd ComfyUI && git apply ../patch/comfy-ui-changes.patch
```

本仓库 vendored 树 = 上述基线 + `custom_nodes/zcode_h3_latent_tools.py`（AV latent 拆合节点）+ `custom_nodes/Comfyui_Minimax_h3_latent_Upscaler`（latent 3D 超分节点，含 NPU device 支持）+ `custom_nodes/ComfyUI-Open-H3-Regenerate`（Open-H3-Regenerate-2K 节点，含昇腾适配，权重用 `scripts/h3_regen_weights.sh` 下载）+ `extra_model_paths.yaml` 权重挂接。

## 快速开始

```bash
cp .env.template .env          # 按需修改

# H3 视频（ComfyUI；runtime 驱动：H3_DAVINCIES 物理卡号列表默认 4-7，
# 逻辑卡按挂载卡数自动推导，H3_NPU_DEVICES 可显式覆盖）
docker compose -f compose.h3.yml up -d --build
curl -s http://127.0.0.1:8189/system_stats | head -c 200

# H3-Image 默认（runtime 驱动；卡号列表 H3IMAGE_DAVINCIES=3 单卡 / 3,4 双卡，命令一致；
# 需宿主机 ascend-docker-runtime。物理卡号语义实测见 compose.h3-image.yml 文件头）
docker compose -f compose.h3-image.yml up -d
curl -s http://127.0.0.1:18089/v1/models | head -c 200

# H3-Image profiles 变体（多机分发，不依赖 ascend-docker-runtime；两个 profile 都门控，
# 不设 COMPOSE_PROFILES 则 up -d 不起任何服务）
COMPOSE_PROFILES=2npu docker compose -f compose.h3-image-profiles.yml up -d

# 切换卡型/变体：容器名固定 h3-image，先按名删再 up
docker rm -f h3-image
```

## 服务管理

```bash
# 进入 H3 容器（启停脚本在容器内 /workspace/runtime）
docker exec -it comfyui-npu /bin/bash
bash /workspace/runtime/restart-v1.sh    # 重启服务（幂等，兼容无旧进程）
bash /workspace/runtime/stop_comfyui-4npu.sh

# 日志 / 进程
tail -f /workspace/runtime/comfyui-4npu-8189.log

# H3-Image：日志走 docker logs，重启即
docker compose -f compose.h3-image.yml restart
```

## 目录结构

```
├── compose.h3.yml                 # H3 视频服务（build: docker/h3.Dockerfile）
├── compose.h3-image.yml           # H3 图像服务默认（ascend-docker-runtime 驱动 + run.sh 前台托管）
├── compose.h3-image-profiles.yml  # H3 图像 profiles 变体（多机分发，显式挂载不依赖 runtime）
├── docker/h3.Dockerfile         # 预烘焙 Python 依赖的 H3 镜像
├── image-service/run.sh         # H3-Image 服务入口（compose 前台进程）
├── ComfyUI/                     # vendored ComfyUI 整树（基线见上表）
│   ├── custom_nodes/            # 含 MiniMax-H3-Turbo、latent Upscaler、Open-H3-Regenerate、zcode_h3_latent_tools
│   └── extra_model_paths.yaml   # 权重挂接（容器内 /data1 路径）
├── patch/                       # NPU 适配交付包（补丁 / 安装脚本 / 官方工作流）
├── runtime/                     # ComfyUI 容器内启停脚本
├── scripts/                     # H3-Image 客户端工具（t2i / edit × single / batch，配置走 .env）
└── docs/                        # 部署 / 使用 / 接口文档（去隐私化公开版）
```

## 配置

可变配置统一走 `.env`（模板见 `.env.template`）：权重根目录、服务端口、客户端脚本的服务地址等。
镜像 tag、容器内 CANN 路径等固定值写死在 compose 与脚本内，不入 env。

**H3 必设环境变量**（已在容器入口 `up.sh` 固化，缺一不可，详见 `docs/MiniMax-H3-部署文档.md` 第六节）：
`COMFYUI_MULTI_DEVICE_BACKEND=peer`、`CANN_KNOWLEDGE_BANK_PROCESS_NUM=0`、`ASCEND_HOME_PATH` 指向镜像内实际 CANN 目录。

## 文档

- `docs/MiniMax-H3-部署文档.md` —— H3 视频服务部署（容器 / 补丁 / 强制环境变量 / 验收）
- `docs/MiniMax-H3-使用文档.md` —— H3 工作流与请求方式
- `docs/MiniMax-H3-接口文档.json` —— API 定义
- `docs/MiniMax-H3-Image-部署文档.md` —— H3-Image 服务部署
- `docs/MiniMax-H3-Image-使用文档.md` —— 文生图 / 编辑用法与参数
- `docs/MiniMax-H3-Image-接口文档.json` —— API 定义

> 文档中的 `${HOST_IP}` / `${HOME}` 为占位符，部署时替换为本机实际值。
