# minimax-ascend-stack（vLLM-Omni + 最新官方 ComfyUI）

MiniMax H3 系列模型在昇腾 Atlas 910B2 上的部署与运行栈，采用**前后端解耦、不锁 ComfyUI 版本、单 compose 一键启停**架构：

| 服务 | 模型 / 角色 | 框架 | 端口 | compose（独立 project） |
|---|---|---|---|---|
| H3 视频后端 (`vllm-omni-h3`) | MiniMax-H3（全量 BF16，视频 + 原生立体声） | vLLM-Omni 4 卡 NPU（USP=4 + DLO + Laser Attention） | 8190 | `compose.h3.yml`（`minimax-h3`） |
| ComfyUI 前端 (`comfyui`) | 可视化工作流编排（不锁版本、不打核心补丁） | 最新官方 ComfyUI + `ComfyUI-vLLM-Omni`（默认 CPU 零显存；可切 `COMFY_DEVICE_MODE=npu` 单卡原生跑 SeedVR2/LoRA，`.comfyui-venv/` 持久化） | 8189 | `compose.h3.yml`（`minimax-h3`） |
| H3 图像 (`h3-image`) | MiniMax-H3-Image（文生图 / 编辑） | vLLM-Omni 单/双卡 NPU | 18089 | `compose.h3-image.yml`（`minimax-h3-image`） |

> 旧版锁死 ComfyUI `v0.32.0` + `Ascend-SACT` 补丁的部署栈已完整归档在 `comfyui-v0.32-npu` 分支。

## 性能基线（4×910B2 实测，全量 BF16 20 步 Ref2VA）

| 规格 | 端到端耗时 | 单卡峰值 HBM |
|---|---|---|
| 5s 768P（1344×768，124 帧 + 32kHz 音频） | ~198s（~3 分 18 秒） | ~20.3 GB / 64 GB |
| 15s 768P（1344×768，362 帧 + 32kHz 音频） | ~547s（~9 分 07 秒） | ~21.2 GB / 64 GB |

## 快速开始

```bash
cp .env.template .env          # 按需修改（国内网络建议放开 PIP_INDEX_URL）

# 1) 一键启动 H3 视频全栈（4×910B2 vLLM-Omni 后端 8190 + 最新 ComfyUI 前端 8189）
# 首次启动自动拉取最新 ComfyUI、拷镜像内置 ComfyUI-vLLM-Omni 并在 .comfyui-venv/ 持久化依赖
docker compose -f compose.h3.yml up -d
curl -s http://127.0.0.1:8190/health
curl -s http://127.0.0.1:8189/system_stats | head -c 200

# 2) H3-Image 图像服务（默认物理卡 3，端口 18089；独立 project，不会与 H3 互相提示孤儿容器）
docker compose -f compose.h3-image.yml up -d
curl -s http://127.0.0.1:18089/v1/models | head -c 200
```

## 在 ComfyUI 中连接 vLLM-Omni 后端

1. 浏览器打开 `http://${HOST_IP}:8189`；
2. 在左侧 **Node Library → `vLLM-Omni`** 拖出 `VLLMOmniGenerateVideo`、`VLLMOmniMiniMaxH3Params`、`VLLMOmniVideoReferences`、`VLLMOmniDiffusionSampling`；
3. 将 `VLLMOmniGenerateVideo` 的 **`url`** 设为 `http://127.0.0.1:8190/v1`，**`model`** 设为 `/data1/models/MiniMax/MiniMax-H3`，即可直接提交 T2VA / FL2VA / Ref2VA 生成任务。

## 服务管理

```bash
# 查看日志（全部为 compose 前台托管）
docker compose -f compose.h3.yml logs -f
docker compose -f compose.h3.yml logs -f comfyui
docker compose -f compose.h3.yml logs -f vllm-omni-h3

# 单独重启前端 / 后端（.comfyui-venv 持久化，哪怕 down && up 也跳过 pip 秒起）
docker compose -f compose.h3.yml restart comfyui
docker compose -f compose.h3.yml restart vllm-omni-h3

# 切换 H3 任务模式（默认留空=双开 FL2VA+Ref2VA；也可在 .env 填 ref2va 或 fl2va 锁定单 DiT）：
docker compose -f compose.h3.yml up -d --force-recreate vllm-omni-h3

# 升级 ComfyUI 到最新上游（随时可升级，requirements.txt 变化时自动增量更新 .comfyui-venv）
git -C ComfyUI pull && docker compose -f compose.h3.yml restart comfyui
```

## 目录结构

```
├── compose.h3.yml                 # H3 视频全栈（vllm-omni-h3 + comfyui 单文件一键启停）
├── h3-vllm-service/run.sh         # H3 vLLM-Omni 前台启动脚本
├── comfyui-service/run.sh         # 最新官方 ComfyUI + ComfyUI-vLLM-Omni + .comfyui-venv + extra_model_paths 入口
├── comfyui-service/launch_npu.py  # 单卡 NPU 模式外置兼容启动器（规避 torch_npu cast_weight 冲突，零核心补丁）
├── compose.h3-image.yml           # H3 图像服务（runtime 默认）
├── compose.h3-image-profiles.yml  # H3 图像 profiles 变体（多机分发）
├── image-service/run.sh           # H3-Image 前台启动脚本
├── scripts/                       # 客户端工具（配置走 .env）
└── docs/                          # 部署 / 使用 / 接口文档（去隐私化公开版）
```

> 文档中的 `${HOST_IP}` / `${HOME}` 为占位符，部署时替换为本机实际值。
