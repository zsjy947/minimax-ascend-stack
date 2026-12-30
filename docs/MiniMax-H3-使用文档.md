# MiniMax-H3 视频生成 使用指南

> 架构：**vLLM-Omni 4×910B2 全量 BF16 双 DiT 后端（端口 `8190`）+ 最新官方 ComfyUI + `ComfyUI-vLLM-Omni` 前端（端口 `8189`，支持纯 CPU 零显存或单卡 910B2 原生 NPU 模式）**。
> 旧版锁死 ComfyUI v0.32.0 方案已归档至 `comfyui-v0.32-npu` 分支。

---

## 0. 一句话总览

- **可视化画布（推荐）**：浏览器打开 `http://${HOST_IP}:8189`，用 `vLLM-Omni` 节点直连后端 `http://127.0.0.1:8190/v1`，**同实例同时支持 T2VA / FL2VA / Ref2VA**，无需重启切换；完整 ComfyUI 节点搭建（含单卡原生生图、25s 续写、2K 超分与三轨口型配音）见独立手册 [ComfyUI-工作流操作说明.md](ComfyUI-工作流操作说明.md)。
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

### 1.4 ComfyUI 单卡 NPU 模式与扩展生态（生图 / 2K 超分 / 三轨音频）

在 `.env` 中设置 `COMFY_DEVICE_MODE=npu` 与 `COMFY_DAVINCIES=3`（与 H3 物理卡错开，启用时需先停同卡的 `h3-image`），ComfyUI 即可零补丁原生识别单张 64GB 910B2 NPU，并按需自动加载/卸载各类社区模型：

- **外置兼容启动器**：`comfyui-service/launch_npu.py` 自动兼容 `torch_npu` 与 ComfyUI 核心及自定义节点（含 `cast_weight` 隔离、MHA fastpath 关闭、`.cuda()` / `device="cuda"` 自动转 NPU、强制 `non_blocking=False` 避免 `507057` 报错），不修改 ComfyUI 核心源码；
- **独立模型目录（零软链）**：启动时自动生成 `--extra-model-paths-config`，直接挂载 `${MODEL_ROOT}/ComfyUI/models/`（含 `diffusion_models/`、`text_encoders/`、`vae/`、`checkpoints/`、`loras/`、`upscale_models/`、`foley/`、`TTS/`、`voices/`），与 vLLM-Omni 权重目录完全隔离；HF 离线缓存持久化在 `${MODEL_ROOT}/ComfyUI/hf_cache/`（`HF_HUB_OFFLINE=1`）；
- **核心能力速览**（完整节点连线与参数见 [ComfyUI-工作流操作说明.md](ComfyUI-工作流操作说明.md)）：
  - **原生生图 & 编辑**：`MiniMax-H3-Image`（`int8_convrot`，8MP 暖机 **16.5s**）+ `Qwen-Image-2.1`（全 BF16 + 8 步 Turbo LoRA，支持 RGBA 透明层，`1280×1920` 暖机 **37.1s**）；
  - **双画风 2K 超分**：写实/真人用 **`RelayVSR 2×`**（15s 真 2K 约 5.1 分钟），2D 二次元用 **`2x_APISR`**（15s 真 2K 约 4.2 分钟），极端重绘备选 `SeedVR2 3B (none)`；
  - **48kHz 三轨专业音频 + 口型同步**：`IndexTTS-2`（`TTS-Audio-Suite` SRT 干声驱动 Ref2VA 嘴型）+ `HunyuanVideo-Foley`（看图配环境音/拟音）+ `ACE-Step 1.5 Turbo`（8 步 48kHz BGM），原生 `AudioMerge` 三轨混音直出。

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

## 3. 性能基线与推理加速（4×910B2 实测）

### 3.1 实测性能对照

| 规格 | 后端配置 | 端到端耗时 | 单卡峰值 HBM | 说明 |
|---|---|---|---|---|
| 5s 768P（1344×768，124 帧） | 无损 BF16（4 步热态冒烟） | ~30s | ~20.4 GB / 64 GB | T2VA 实测 |
| 5s 768P（1344×768，124 帧） | 无损 BF16（20 步） | ~198s（~3 分 18 秒） | ~20.3 GB / 64 GB | Ref2VA 实测 |
| 15s 768P（1344×768，362 帧） | 无损 BF16（20 步） | ~547s（~9 分 07 秒） | ~21.2 GB / 64 GB | Ref2VA 15s 实测，全程稳定 |
| 25s 两段拼接（15s+13s，20 步） | 无损 BF16 + FLASH_ATTN | **18 分 18 秒**（~1098s） | ~21.2 GB / 64 GB | Ref2VA 音频口型同步基线 |
| **25s 两段拼接（15s+13s，20 步）** | **`INT8 + RainFusion + Cache-DiT`** | **8 分 06 秒**（486.5s） | ~20 GB / 64 GB | **提速 2.26×，同帧画质肉眼几乎无损（推荐日常主力）** |
| 25s 完整 2K + 三轨口型全链路 | 无损 BF16 / 加速全开 | 28.5–31 分钟 / **~18–19 分钟** | 4 卡 H3 + 单卡 ComfyUI | 含 IndexTTS-2 + H3 + Foley + ACE-Step + RelayVSR 2K |

### 3.2 `.env` 推理加速开关（默认全 `false` 保持无损 BF16）

在宿主机 `.env` 中开启以下开关并重建 `vllm-omni-h3`（`docker compose -f compose.h3.yml up -d --force-recreate vllm-omni-h3`），实测提速 **2.26×** 且画质几乎无损：

```env
H3_VLLM_QUANT_INT8=true              # 在线 INT8 量化（与 DLO 兼容）
H3_VLLM_RAINFUSION=true              # RainFusion 块稀疏注意力（替代 FLASH_ATTN，T2VA/Ref2VA 已验证）
H3_VLLM_RAINFUSION_SPARSITY=0.8      # 稀疏度（默认 0.8）
H3_VLLM_RAINFUSION_START_STEP=5      # 前 N 步走稠密护结构（20 步推荐 5；50 步推荐 12）
H3_VLLM_CACHE_DIT=true               # Cache-DiT + TaylorSeer 步间缓存加速
H3_VLLM_PROFILER=true                # 可选：打印 DiT/Ref/VAE 分阶段耗时统计
```

> 注：重启后端后首条请求包含 NPU 区域编译（约 1–2 分钟），之后进入稳态；空闲时单卡仅占 ~3.3 GB HBM（DLO 分层卸载将权重常驻宿主机内存，推理时流式进显存），属正常现象；768P（如 1344×768 / 768×1344）为开源权重原生最佳分辨率上限。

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
