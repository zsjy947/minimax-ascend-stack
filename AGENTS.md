# AGENTS.md — minimax-ascend-stack 项目约束

本仓库是 MiniMax H3 系列模型在昇腾 Atlas 910B 上的部署运行栈（独立项目，可公开分发），
包含两个服务：H3 视频（ComfyUI 多卡 NPU，端口 8189）与 H3-Image（vLLM-Omni，端口 18089）。

## 基线锁定

- `ComfyUI/` 为 **vendored 整树**：上游 commit `bd34f338ac505ea79e43968753968a464060e609`（v0.32.0）
  + `patch/comfy-ui-changes.patch` + 本项目 custom_nodes。**禁止 pull / 切版本**。
- 对 ComfyUI 核心源码的改动应当最小化并保持可追溯：优先通过 `custom_nodes/` 承载新功能；
  确需改核心时，改动直接落在 vendored 树并提交到本仓库 git（历史即补丁记录）。
- `patch/` 是上游 NPU 适配交付包（原样保留），不要手改其中的补丁与安装脚本。

## 目录职责

| 目录 | 内容 | 规则 |
|---|---|---|
| `ComfyUI/` | vendored 运行树（容器挂载为 /workspace/ComfyUI） | 运行时数据（input/output/user/temp/models/kernel_meta/日志）不入库 |
| `patch/` | NPU 适配交付包 | 原样保留，不手改 |
| `runtime/` | ComfyUI 容器内启停脚本 | 相对路径定位，不写绝对宿主机路径 |
| `image-service/` | H3-Image compose 入口脚本 | 前台进程托管，日志走 docker logs |
| `scripts/` | H3-Image 客户端工具 | 通用工具：服务地址/模型/输出目录走 env；业务提示词不入库 |
| `docs/` | 部署/使用/接口文档 | 见下方隐私红线 |

## 隐私红线（仓库公开可分发）

- **禁止**出现真实主机内网 IP —— 用 `${HOST_IP}` 占位；
- **禁止**出现个人用户名路径（如 `/home/<user>/...`）—— 用 `${HOME}` 占位；
- **禁止**提交业务提示词、生成产物、上传素材；
- 文档为去隐私化公开版；涉及真实环境值的内容只允许存在于不入库的 `.env`。

## 配置规范

- 可变配置统一走 `.env`（模板 `.env.template` 入库；`.env` 已 gitignore）；
- 不可变参数（镜像 tag、容器内 CANN 路径、权重在容器内的挂载点）写死在 compose / 脚本，不入 env；
- compose 服务名 / 容器名保持与文档一致（`comfyui-npu` / `h3-image`）。

## 常用操作

```bash
cp .env.template .env                               # 首次
docker compose -f compose.h3.yml up -d --build      # H3 视频
docker compose -f compose.h3-image.yml up -d        # H3 图像（runtime 驱动，卡号 H3IMAGE_DAVINCIES）
docker exec -it comfyui-npu /bin/bash               # 进 H3 容器
```
