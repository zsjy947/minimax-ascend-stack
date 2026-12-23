# MiniMax-H3 视频生成 使用指南

> 架构：**vLLM-Omni 4×910B2 全量 BF16 双 DiT 后端（端口 `8190`）+ 最新官方 ComfyUI + `ComfyUI-vLLM-Omni` 前端（端口 `8189`，支持纯 CPU 零显存或单卡 910B2 原生 NPU 模式）**。
> 旧版锁死 ComfyUI v0.32.0 方案已归档至 `comfyui-v0.32-npu` 分支。

---

## 0. 一句话总览

- **可视化画布（推荐）**：浏览器打开 `http://${HOST_IP}:8189`，用 `vLLM-Omni` 节点直连后端 `http://127.0.0.1:8190/v1`，**同实例同时支持 T2VA / FL2VA / Ref2VA**，无需重启切换。
- **直连 REST API（批量/脚本）**：直接向 `http://${HOST_IP}:8190/v1/videos` 发 `multipart/form-data` 请求，轮询状态后下载带 32kHz 原生立体声的 MP4。
- **单文件一键启停**（宿主机 `${HOME}/minimax-ascend-stack`）：`docker compose -f compose.h3.yml up -d`。

---

## 1. 方式一：ComfyUI 可视化画布（`http://${HOST_IP}:8189`）

### 1.1 最小 6 节点工作流（Ref2VA 示例）

在左侧 **Node Library → `vLLM-Omni`** 拖出以下节点并连接：

1. **`LoadImage`**：上传参考图（多图/参考视频/参考音频均可接入 `VLLMOmniVideoReferences`）；
2. **`VLLMOmniVideoReferences`**：将图片接入 `image_1`（最多支持 `image_1..9`、`video_1..3`、`audio_1..3`）；
3. **`VLLMOmniMiniMaxH3Params`**：`flow_shift = 12.0`，`audio_flow_shift = 3.0`；
4. **`VLLMOmniDiffusionSampling`**：
   - `num_inference_steps`：日常出片推荐 **20**（精修可用 35–50，快速预览可用 4–8）；
   - `guidance_scale = 1.0`，`true_cfg_scale = 1.0`，`vae_use_tiling = true`，`seed` 自定义或 `-1` 随机；
5. **`VLLMOmniGenerateVideo`**（核心节点）：
   - `url`：`http://127.0.0.1:8190/v1`（前后端同机 `network_mode: host`）；
   - `model`：`/data1/models/MiniMax/MiniMax-H3`；
   - `width = 1344`，`height = 768`（横屏 16:9；竖屏 9:16 用 `768 × 1344`）；
   - `fps = 24`，`duration = 5.0 ~ 15.0`；
   - 连接 `references`、`sampling_params`、`model_params`；
6. **`SaveVideo`**：`video` 接 `VLLMOmniGenerateVideo` 输出，`format = auto`，`codec = auto`。

### 1.2 三种任务模式切换（同一画布、无需重启后端）

| 模式 | 连接方式 | 说明 |
|---|---|---|
| **Ref2VA（参考图/视频/音频）** | 连接 `references`（`VLLMOmniVideoReferences`） | 提示词用 `<Picture 1>` / `<Video 1>` / `<Audio 1>` 引用 |
| **FL2VA（首尾帧生视频）** | 不连 `references`，连接 `first_frame` / `last_frame` | 适合多段 15s 抽尾帧续写 |
| **T2VA（纯文生视频）** | 不连 `references` 与首尾帧 | 纯文本描述，走 FL2VA DiT |

### 1.3 ComfyUI 常用 API（脚本提交/查看）

```bash
# 上传素材（图片/视频）
curl -s -F "image=@ref.png" -F "overwrite=true" -F "type=input" http://${HOST_IP}:8189/upload/image

# 提交 API 格式 workflow（需包 {"prompt": ..., "client_id": "..."}）
curl -s -X POST http://${HOST_IP}:8189/prompt -H "Content-Type: application/json" --data-binary @wf.json

# 查进度与浏览器看片
curl -s http://${HOST_IP}:8189/history/<prompt_id>
# 浏览器打开：http://${HOST_IP}:8189/view?filename=<前缀>_00001_.mp4&subfolder=video&type=output
```

### 1.4 ComfyUI 单卡 NPU 模式与原生 SeedVR2 视频超分

在 `.env` 中设置 `COMFY_DEVICE_MODE=npu` 与 `COMFY_DAVINCIES=3`（与 H3 物理卡错开，启用时需先停同卡的 `h3-image`），ComfyUI 即可零补丁原生识别单张 64GB 910B2 NPU：

- **外置兼容启动器**：`comfyui-service/launch_npu.py` 自动规避 `torch_npu` 的 `nn.Module.to()` / `cast_weight()` 与 ComfyUI `comfy.ops.cast_weight()` 同名冲突，不修改 ComfyUI 核心源码；
- **独立模型目录（零软链）**：启动时自动生成 `--extra-model-paths-config`，直接挂载 `${MODEL_ROOT}/ComfyUI/models/`（下含 `diffusion_models/`、`vae/`、`loras/`、`upscale_models/` 等标准子目录），与 vLLM-Omni 权重目录完全隔离；
- **原生 SeedVR2 3B FP16 视频超分链路**（权重：`Comfy-Org/SeedVR2` 的 `diffusion_models/seedvr2_3b_fp16.safetensors` + `vae/ema_vae_fp16.safetensors`）：
  - `LoadVideo` → `GetVideoComponents` → `ImageScale`（目标分辨率如 `1152×2016` / `2016×1152`）→ `SeedVR2Preprocess` → `VAEEncodeTiled`（`tile_size=1024, overlap=64, temporal_size=32, temporal_overlap=8`）→ `SeedVR2TemporalChunk`（`manual`, `frames_per_chunk=13`, `temporal_overlap=1`）→ `SeedVR2Conditioning` → `KSampler`（`steps=1, cfg=1.0, euler, simple, denoise=1.0`）→ `SeedVR2TemporalMerge` → `VAEDecodeTiled` → `SeedVR2PostProcessing`（`color_correction_method=lab`）→ `CreateVideo`（接回原音轨与 fps）→ `SaveVideo`。

---

## 2. 方式二：直连 vLLM-Omni REST API（`http://${HOST_IP}:8190`）

无需 ComfyUI 节点图，直接走 OpenAI 兼容异步接口 `/v1/videos`：

### 2.1 Ref2VA（参考图/视频生成）

```bash
curl -sS -X POST "http://${HOST_IP}:8190/v1/videos" \
  -F "prompt=</path/to/prompt.txt" \
  -F "width=1344" \
  -F "height=768" \
  -F "fps=24" \
  -F "seconds=15" \
  -F "num_inference_steps=20" \
  -F "flow_shift=12" \
  -F "seed=20261222" \
  -F 'extra_params={"task":"ref2va","duration":15.0,"audio_flow_shift":3.0}' \
  -F "input_references=@/path/to/ref.png"
```

> 注：多张参考图重复写多个 `-F "input_references=@..."`；参考视频需先转为 24fps（`ffmpeg -i in.mp4 -r 24 -c:v libx264 -crf 18 -c:a aac ref_24fps.mp4`）。

### 2.2 T2VA（纯文生视频，**必须显式传 `aspect_ratio`**）

```bash
curl -sS -X POST "http://${HOST_IP}:8190/v1/videos" \
  -F "prompt=integrated_multimodal_description: [Shot 1] ... overall_soundscape: ... non_diegetic_music: ..." \
  -F "aspect_ratio=16:9" \
  -F "fps=24" \
  -F "seconds=5" \
  -F "num_inference_steps=20" \
  -F "flow_shift=12" \
  -F "seed=42" \
  -F 'extra_params={"task":"t2va","duration":5.0,"audio_flow_shift":3.0}'
```

### 2.3 轮询进度与下载成片

```bash
# 1) 查状态（queued -> in_progress -> completed；返回含 inference_time_s 与 peak_memory_mb）
curl -s "http://${HOST_IP}:8190/v1/videos/<VIDEO_ID>"

# 2) 下载带 32kHz 立体声的 MP4
curl -L "http://${HOST_IP}:8190/v1/videos/<VIDEO_ID>/content" -o output.mp4
```

> 提示：`fl2va` 模式必须传入首/尾帧图片条件（纯文本须用 `task="t2va"`）。

---

## 3. 性能基线（4×910B2 实测，全量 BF16，双 DiT 联合模式）

| 规格 | 步数 | 端到端耗时 | 单卡峰值 HBM | 说明 |
|---|---|---|---|---|
| 5s 768P（1344×768，124 帧） | 4 步（热态冒烟） | ~30s | ~20.4 GB / 64 GB | T2VA 实测 |
| 5s 768P（1344×768，124 帧） | 20 步 | ~198s（~3 分 18 秒） | ~20.3 GB / 64 GB | Ref2VA 实测 |
| 15s 768P（1344×768，362 帧） | 20 步 | ~547s（~9 分 07 秒） | ~21.2 GB / 64 GB | Ref2VA 15s 实测，全程稳定 |

- 空闲时单卡仅占 ~3.3 GB HBM（DLO 分层卸载将 135GB+ 权重常驻宿主机内存，推理时按层流式进显存），属正常现象。
- 768P（~1MP，如 1344×768 / 768×1344）为开源权重原生最佳分辨率上限。

---

## 4. 服务管理（宿主机 `${HOME}/minimax-ascend-stack`）

```bash
# 一键启动 / 停止 H3 全栈（vllm-omni-h3 + comfyui-vllm-omni）
docker compose -f compose.h3.yml up -d
docker compose -f compose.h3.yml down

# 单独看日志 / 单独重启前端或后端
docker compose -f compose.h3.yml logs -f vllm-omni-h3
docker compose -f compose.h3.yml logs -f comfyui
docker compose -f compose.h3.yml restart comfyui
docker compose -f compose.h3.yml restart vllm-omni-h3

# 升级 ComfyUI 到最新上游（虚拟环境持久化在 .comfyui-venv/，不重复构建）
git -C ComfyUI pull && docker compose -f compose.h3.yml restart comfyui
```

- `compose.h3.yml`（project `minimax-h3`）与 `compose.h3-image.yml`（project `minimax-h3-image`）已隔离 project name，互不报孤儿容器。
- 默认 `.env` 中 `H3_VLLM_TASK_TYPE` 留空即双开（FL2VA + Ref2VA）；如内存紧张可在 `.env` 中设为 `ref2va` 或 `fl2va` 后重建后端。
