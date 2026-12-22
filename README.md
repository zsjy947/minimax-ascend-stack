# minimax-ascend-stack（dev：vLLM-Omni + 最新官方 ComfyUI）

MiniMax H3 系列模型在昇腾 Atlas 910B2 上的部署与运行栈，采用**前后端解耦、不锁 ComfyUI 版本**架构：

| 服务 | 模型 / 角色 | 框架 | 端口 | compose |
|---|---|---|---|---|
| H3 视频后端 | MiniMax-H3（全量 BF16，视频 + 原生立体声） | vLLM-Omni 4 卡 NPU（USP=4 + DLO + Laser Attention） | 8190 | `compose.h3-vllm.yml` |
| ComfyUI 前端 | 可视化工作流编排（不锁版本、不打核心补丁） | 最新官方 ComfyUI + `ComfyUI-vLLM-Omni`（默认 CPU 零显存） | 8189 | `compose.comfyui.yml` |
| H3 图像 | MiniMax-H3-Image（文生图 / 编辑） | vLLM-Omni 单/双卡 NPU | 18089 | `compose.h3-image.yml`（默认）；多机 `compose.h3-image-profiles.yml` |

> 旧版锁死 ComfyUI `v0.32.0` + `Ascend-SACT` 补丁的部署栈已完整归档在 `comfyui-v0.32-npu` 分支（及 `main`）。

## 性能基线（4×910B2 实测，全量 BF16 20 步 Ref2VA）

| 规格 | 端到端耗时 | 单卡峰值 HBM |
|---|---|---|
| 5s 768P（1344×768，124 帧 + 32kHz 音频） | ~198s（~3 分 18 秒） | ~20.3 GB / 64 GB |
| 15s 768P（1344×768，362 帧 + 32kHz 音频） | ~547s（~9 分 07 秒） | ~21.2 GB / 64 GB |

## 快速开始

```bash
cp .env.template .env          # 按需修改（国内网络建议放开 PIP_INDEX_URL）

# 1) 启动 H3 视频后端（4×910B2，默认物理卡 4-7，端口 8190）
docker compose -f compose.h3-vllm.yml up -d
curl -s http://127.0.0.1:8190/health

# 2) 启动最新官方 ComfyUI + ComfyUI-vLLM-Omni 前端（端口 8189，默认 CPU 模式占 0 MB NPU 显存）
# 首次启动自动拉取最新 ComfyUI 并复用镜像内置的 ComfyUI-vLLM-Omni 节点
docker compose -f compose.comfyui.yml up -d
curl -s http://127.0.0.1:8189/system_stats | head -c 200

# 也可前后端一键联启：
docker compose -f compose.h3-vllm.yml -f compose.comfyui.yml up -d

# 3) H3-Image 图像服务（默认物理卡 3，端口 18089）
docker compose -f compose.h3-image.yml up -d
curl -s http://127.0.0.1:18089/v1/models | head -c 200
```

## 在 ComfyUI 中连接 vLLM-Omni 后端

1. 浏览器打开 `http://${HOST_IP}:8189`；
2. 在左侧 **Node Library → `vLLM-Omni`**（或侧边栏 Templates）中拖出 MiniMax-H3 视频生成模板；
3. 将节点内的 **`server_url`** 设为 `http://127.0.0.1:8190`（前后端同机 `network_mode: host`）或 `http://${HOST_IP}:8190`，即可直接提交 T2VA / FL2VA / Ref2VA 生成任务。

## 服务管理

```bash
# 查看日志（全部为 compose 前台托管）
docker compose -f compose.h3-vllm.yml logs -f
docker compose -f compose.comfyui.yml logs -f
docker compose -f compose.h3-image.yml logs -f

# 切换 H3 任务模式（ref2va ↔ fl2va）：改 .env 的 H3_VLLM_TASK_TYPE 后重启
docker compose -f compose.h3-vllm.yml up -d --force-recreate

# 升级 ComfyUI 到最新上游（随时可升级，无版本锁定）
git -C ComfyUI pull && docker compose -f compose.comfyui.yml restart
```

## 目录结构

```
├── compose.h3-vllm.yml            # H3 视频后端（vLLM-Omni 4×910B2，全量 BF16）
├── h3-vllm-service/run.sh         # H3 vLLM-Omni 前台启动脚本
├── compose.comfyui.yml            # 最新官方 ComfyUI + ComfyUI-vLLM-Omni 前端
├── comfyui-service/run.sh         # 自动拉最新 ComfyUI + 安装 ComfyUI-vLLM-Omni 入口
├── compose.h3-image.yml           # H3 图像服务（runtime 默认）
├── compose.h3-image-profiles.yml  # H3 图像 profiles 变体（多机分发）
├── image-service/run.sh           # H3-Image 前台启动脚本
├── scripts/                       # 客户端工具（配置走 .env）
└── docs/                          # 部署 / 使用 / 接口文档（去隐私化公开版）
```

> 文档中的 `${HOST_IP}` / `${HOME}` 为占位符，部署时替换为本机实际值。
