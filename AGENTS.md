# AGENTS.md — minimax-ascend-stack 项目约束（dev 分支）

本仓库是 MiniMax H3 系列模型在昇腾 Atlas 910B 上的部署运行栈（独立项目，可公开分发），
在 `dev` 分支采用**前后端解耦、不锁 ComfyUI 版本**的新架构，包含三个服务：
- **H3 视频后端**：vLLM-Omni 4 卡 NPU（全量 BF16，端口 `8190`，`compose.h3-vllm.yml`）
- **ComfyUI 前端**：最新官方 ComfyUI + `ComfyUI-vLLM-Omni`（默认 CPU 零显存，端口 `8189`，`compose.comfyui.yml`）
- **H3-Image 图像服务**：vLLM-Omni 单/双卡 NPU（端口 `18089`，`compose.h3-image.yml`）

> 旧版锁死 ComfyUI v0.32.0 + `Ascend-SACT` 补丁的部署栈已归档在 `comfyui-v0.32-npu` 分支（及 `main`）。

## 目录职责

| 目录 | 内容 | 规则 |
|---|---|---|
| `h3-vllm-service/` | H3 视频 vLLM-Omni 后端入口脚本 | 前台进程托管，日志走 `docker compose logs` |
| `comfyui-service/` | 最新官方 ComfyUI + `ComfyUI-vLLM-Omni` 入口脚本 | 不锁 ComfyUI 版本、不打核心补丁，`ComfyUI/` 整树 gitignore 不入库 |
| `image-service/` | H3-Image compose 入口脚本 | 前台进程托管，日志走 `docker logs` |
| `scripts/` | 客户端工具 | 通用工具：服务地址/模型/输出目录走 env；业务提示词不入库 |
| `docs/` | 部署/使用/接口文档 | 见下方隐私红线 |

## 隐私红线（仓库公开可分发）

- **禁止**出现真实主机内网 IP —— 用 `${HOST_IP}` 占位；
- **禁止**出现个人用户名路径（如 `/home/<user>/...`）—— 用 `${HOME}` 占位；
- **禁止**提交业务提示词、生成产物、上传素材；
- 文档为去隐私化公开版；涉及真实环境值的内容只允许存在于不入库的 `.env`。

## 配置规范

- 可变配置统一走 `.env`（模板 `.env.template` 入库；`.env` 已 gitignore）；
- 不可变参数（镜像 tag、容器内挂载点）写死在 compose / 脚本，不入 env；
- compose 服务名 / 容器名保持与文档一致（`vllm-omni-h3` / `comfyui-vllm-omni` / `h3-image`）。

## 常用操作

```bash
cp .env.template .env                                              # 首次
docker compose -f compose.h3-vllm.yml up -d                        # H3 视频后端（4×910B2）
docker compose -f compose.comfyui.yml up -d                        # 最新官方 ComfyUI + ComfyUI-vLLM-Omni
docker compose -f compose.h3-vllm.yml -f compose.comfyui.yml up -d # 前后端一键联启
docker compose -f compose.h3-image.yml up -d                       # H3 图像服务
```
